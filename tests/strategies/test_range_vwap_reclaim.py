"""Causal session-VWAP reclaim, cash risk and guarded live-pilot tests.

These fixtures assert *logic*, not executable historical NIFTY profitability.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.config.strategy_taxonomy import canonical_strategy_role
from nifty_scalper_bot.core.strategy_vote_policy import verified_range_vwap_reversal
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.strategies.elite_strategies import (
    range_vwap_reclaim as range_module,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    RangeVWAPReclaimStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.range_vwap_reclaim import (
    RangeVWAPReclaimStrategy,
    _restore_authenticated_session_bars,
    assess_option_cost_risk,
    assess_range_vwap_reclaim,
    has_ist_session_anchor,
)

IST = ZoneInfo("Asia/Kolkata")
FUTURE = "NFO:NIFTY26NOVFUT"
OPTION = "NFO:NIFTY26NOV25250CE"


def bars(*, base: float = 25250.0) -> list[dict]:
    """Complete IST day from 09:15 with an exterior candle + interior reclaim."""
    start = datetime(2026, 11, 18, 9, 15, tzinfo=IST)
    result = []
    for i in range(46):
        close = base + 7.0 * math.sin(i * math.pi * 2 / 13.0)
        result.append(
            {
                "timestamp": (start + timedelta(minutes=i)).isoformat(),
                "open": close - 0.5,
                "high": close + 2.0,
                "low": close - 2.0,
                "close": close,
                "volume": 1000.0,
                "is_complete": True,
            }
        )
    result[-2].update(
        open=base - 11.8,
        high=base - 10.2,
        low=base - 14.5,
        close=base - 11.5,
    )
    result[-1].update(
        open=base - 8.0,
        high=base - 4.0,
        low=base - 12.5,
        close=base - 4.7,
    )
    return result


def decision_at() -> datetime:
    return datetime(2026, 11, 18, 10, 1, 5, tzinfo=IST)


class History:
    def __init__(self, history: list[dict]) -> None:
        self.history = history
        self.calls = 0

    def get_history(self, symbol: str, *, count: int, field: str) -> list[dict]:
        assert symbol == FUTURE
        assert field == "bars"
        assert count >= 375
        self.calls += 1
        return self.history[-count:]


def indicators(**overrides: object) -> dict:
    result = {
        "regime": "RANGING",
        # Deliberately opposite: futures structure determines research side.
        "underlying_direction_bias": "PE",
        "underlying_direction_state": "BEARISH",
        "direction_transition": False,
        "is_selected_option": True,
        "tradable_quote": True,
        "stale_data_used": False,
        "context_age_seconds": 0.03,
        "data_age_seconds": 0.03,
        "active_futures_symbol": FUTURE,
        "decision_at": decision_at().isoformat(),
        "futures_ltp": 25245.3,
        "futures_vwap": 25250.23,
        "futures_vwap_source": "active_future_quote_vwap",
        "bid": 99.80,
        "ask": 100.0,
        "atr": 6.0,
        "lot_size": 65,
        "days_to_expiry": 8,
        "delta": 0.55,
        # Synthetic known theta; a missing-theta haircut would correctly
        # reject this narrow 5-point futures-to-VWAP opportunity.
        "theta": -1.0,
        "theta_period": "trading_day",
        "delta_underlying": "NIFTY_SPOT",
        "vega_per_iv_point": 0.01,
        "vega_convention": "per_iv_percentage_point",
        "range_spot_ltp": 25230.0,
        "quote_update_version": 123,
        "ofi_ready": True,
        "ofi_3s_complete": True,
        "ofi_update_count_3s": 4,
        "ofi_3s_span_seconds": 1.8,
        "ofi_3s_normalized": 0.30,
        "ofi_1s_normalized": 0.20,
    }
    result.update(overrides)
    result.setdefault(
        "range_orderflow_confirmation",
        {
            "candidate_symbol": OPTION,
            "quote_update_version": result.get("quote_update_version"),
            "quote_update_version_source": "quote_update_version",
            "vote_timestamp": decision_at().timestamp(),
            "quote_readiness_allowed": True,
            "ofi_reversal_holdoff_evaluated": True,
            "ofi_reversal_holdoff_active": False,
            "range_research_holdoff_active": False,
            **{
                key: result.get(key)
                for key in (
                    "ofi_ready",
                    "ofi_3s_complete",
                    "ofi_update_count_3s",
                    "ofi_3s_span_seconds",
                    "ofi_3s_normalized",
                    "ofi_1s_normalized",
                    "depth_imbalance",
                )
            },
        },
    )
    return result


def test_true_session_anchor_and_rolling_secondary_agree() -> None:
    report = assess_range_vwap_reclaim(
        bars(),
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert report["qualified"] is True, report
    assert report["side"] == "CE"
    assert report["source"] == "contiguous_session_futures_1m"
    assert report["primary_vwap_source"].startswith("session_0915")
    assert report["rolling_20m_secondary_center"] != 0
    assert report["lower_band_before_confirmation"] < 25245.3
    assert report["session_vwap_before_confirmation"] > 25245.3


@pytest.mark.parametrize("label", ["synthetic", "provisional"])
def test_range_vwap_never_uses_non_observed_futures_volume(label: str) -> None:
    data = bars()
    data[10][label] = True
    report = assess_range_vwap_reclaim(
        data, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    assert report["qualified"] is False
    assert report["reason"] == "futures_history_gap"


def shifted_failed_breakout() -> list[dict]:
    """Synthetic shift with 1.0-1.25 ATR center gap and true reclaim."""
    data = bars()
    for candle in data[:15]:
        for field in ("open", "high", "low", "close"):
            candle[field] -= 20.0
    data[-2].update(
        open=25236.4,
        high=25238.0,
        low=25233.0,
        close=25236.0,
    )
    data[-1].update(
        open=25239.0,
        high=25244.0,
        low=25237.0,
        close=25242.0,
    )
    return data


def test_conditional_center_admission_requires_strong_completed_failure() -> None:
    data = shifted_failed_breakout()
    baseline = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(
            enable_conditional_center_tolerance=False
        ),
    )
    assert baseline["reason"] == "session_rolling_center_disagree"
    assert 1.0 < baseline["secondary_divergence_atr"] < 1.25
    pilot = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert pilot["qualified"] is True, pilot
    assert pilot["side"] == "CE"
    assert pilot["conditional_center_exception_used"] is True
    assert pilot["failed_breakout_quality"]["qualified_for_center_exception"]
    assert pilot["failed_breakout_quality"]["exterior_close_distance_atr"] > 0
    assert pilot["failed_breakout_quality"]["completed_reentry_depth_atr"] > 0.15
    weak = shifted_failed_breakout()
    weak[-1].update(open=25241.5)
    rejected = assess_range_vwap_reclaim(
        weak,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert rejected["reason"] == "session_rolling_center_disagree"
    assert (
        rejected["failed_breakout_quality"]["qualified_for_center_exception"] is False
    )


def test_conditional_center_does_not_override_range_width_or_strict_policy() -> None:
    data = shifted_failed_breakout()
    narrow = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(max_range_width_atr=2.0),
    )
    assert narrow["reason"] == "range_width_unproven"
    strictly_disabled = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(max_secondary_center_deviation_atr=0.1),
    )
    assert strictly_disabled["reason"] == "session_rolling_center_disagree"
    assert strictly_disabled["conditional_center_exception_used"] is False
    tightened = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(
            max_conditional_center_deviation_atr=1.05
        ),
    )
    assert tightened["reason"] == "session_rolling_center_disagree"


def test_conditional_center_requires_stronger_same_quote_ofi(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    data = shifted_failed_breakout()
    engine = History(data)
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), engine)
    strategy._regime_bar_confirmed(FUTURE, data[-2]["timestamp"])
    strategy._evaluate_signal(
        OPTION,
        indicators(
            futures_ltp=25242.2,
            futures_vwap=25243.6,
            ofi_3s_normalized=0.15,
        ),
        100.0,
    )
    assert strategy.last_no_vote_reason == "range_conditional_option_flow_insufficient"


def test_conditional_center_requires_stronger_net_payoff_and_records_first_barrier(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    observed = {}
    outcome = {"rr": 1.65}

    def option_model(_quote, **kwargs):
        observed.update(kwargs)
        return {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "target_net_reward_after_costs": outcome["rr"] * 650.0,
            "net_reward_risk": outcome["rr"],
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
        }

    monkeypatch.setattr(range_module, "assess_option_cost_risk", option_model)
    data = shifted_failed_breakout()
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), History(data))
    strategy._regime_bar_confirmed(FUTURE, data[-2]["timestamp"])
    quote = indicators(futures_ltp=25242.2, futures_vwap=25243.6)
    assert strategy._evaluate_signal(OPTION, quote, 100.0) is None
    assert (
        strategy.last_no_vote_reason == "range_conditional_payoff_buffer_insufficient"
    )
    outcome["rr"] = 1.85
    signal = strategy._evaluate_signal(OPTION, quote, 100.0)
    assert signal is not None, strategy.last_no_vote_reason
    assert signal.metadata["range_conditional_center_exception"] is True
    economics = signal.metadata["option_cost_risk"]
    assert economics["conditional_center_exception"] is True
    assert economics["modeled_futures_reward_points"] <= (
        economics["first_local_center_barrier_points"]
    )
    assert observed["futures_target_distance"] <= (
        economics["first_local_center_barrier_points"]
    )
    assert economics["net_cash_surplus_above_1_5r"] > 0
    assert signal.metadata["range_economic_surplus_rupees"] > 0


def test_volatility_pressure_uses_only_preconfirmation_futures_history() -> None:
    baseline = assess_range_vwap_reclaim(
        bars(), decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    other = bars()
    other[-1]["open"] += 0.1
    other[-1]["high"] += 0.1
    other[-1]["low"] += 0.1
    other[-1]["close"] += 0.1
    changed = assess_range_vwap_reclaim(
        other, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    for key in (
        "prior_5m_to_14m_true_range_ratio",
        "prior_5m_directional_efficiency",
    ):
        assert baseline[key] == changed[key]
        assert math.isfinite(baseline[key])
    assert baseline["prior_5m_to_14m_true_range_ratio"] > 0.0
    assert 0 <= baseline["prior_5m_directional_efficiency"] <= 1


def test_live_quote_rebreak_of_frozen_futures_band_is_not_traded(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    proof = assess_range_vwap_reclaim(
        bars(), decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    strategy._evaluate_signal(
        OPTION,
        indicators(futures_ltp=proof["lower_band_before_confirmation"] - 0.01),
        100.0,
    )
    assert strategy.last_no_vote_reason == "range_futures_rebroke_outer_band"


def test_normal_center_is_forward_payoff_barrier_even_without_exception(
    monkeypatch,
) -> None:
    """The normal <=1 ATR route must not assume uninterrupted session-VWAP travel."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    data = bars()
    # Lift early session prices only: session VWAP moves above the rolling
    # center without affecting the causal late-session reclaim structure.
    for candle in data[:15]:
        for field in ("open", "high", "low", "close"):
            candle[field] += 1.0
    cfg = RangeVWAPReclaimStrategyConfig()
    proof = assess_range_vwap_reclaim(data, decision_at=decision_at(), config=cfg)
    assert proof["qualified"] is True, proof
    assert proof["conditional_center_exception_used"] is False
    future_quote = 25247.0
    local = proof["rolling_20m_secondary_center"]
    session = proof["session_vwap_before_confirmation"]
    assert future_quote < local < session
    observed = {}

    def option_model(_quote, **kwargs):
        observed.update(kwargs)
        return {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "target_net_reward_after_costs": 1040.0,
            "net_reward_risk": 1.6,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
        }

    monkeypatch.setattr(range_module, "assess_option_cost_risk", option_model)
    strategy = RangeVWAPReclaimStrategy(cfg, History(data))
    strategy._regime_bar_confirmed(FUTURE, data[-2]["timestamp"])
    signal = strategy._evaluate_signal(
        OPTION,
        indicators(futures_ltp=future_quote, futures_vwap=session),
        100.0,
    )
    assert signal is not None, strategy.last_no_vote_reason
    budget = signal.metadata["option_cost_risk"]
    assert budget["conditional_center_exception"] is False
    assert budget["local_center_binds_modeled_payoff"] is True
    assert math.isclose(
        observed["futures_target_distance"],
        local - future_quote,
        abs_tol=0.0001,
    )
    assert observed["futures_target_distance"] < session - future_quote
    # Session VWAP remains the original thesis reference, not a synthetic VWAP.
    assert math.isclose(
        signal.metadata["range_futures_target"], session, abs_tol=0.0001
    )


def test_option_reward_repriced_to_current_futures_not_completed_candle(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    observed = {}

    def option_model(_quote, **kwargs):
        observed.update(kwargs)
        return {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.6,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
        }

    monkeypatch.setattr(range_module, "assess_option_cost_risk", option_model)
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    current_future = 25247.0
    signal = strategy._evaluate_signal(
        OPTION, indicators(futures_ltp=current_future), 100.0
    )
    assert signal is not None, strategy.last_no_vote_reason
    vwap = signal.metadata["exchange_session_vwap_at_decision"]
    completed_close = signal.metadata["range_structure"]["underlying_entry_close"]
    assert observed["futures_target_distance"] == min(
        abs(vwap - completed_close), abs(vwap - current_future)
    )
    assert observed["futures_stop_distance"] == max(
        abs(completed_close - signal.metadata["range_futures_invalidation"]),
        abs(current_future - signal.metadata["range_futures_invalidation"]),
    )
    assert (
        signal.metadata["option_cost_risk"]["target_points_removed_due_to_quote_drift"]
        > 0
    )


def test_excursion_research_records_original_regime_rejection_only_once() -> None:
    cfg = RangeVWAPReclaimStrategyConfig(max_secondary_center_deviation_atr=0.001)
    structural = assess_range_vwap_reclaim(
        bars(), decision_at=decision_at(), config=cfg
    )
    assert structural["qualified"] is False
    assert structural["reason"] == "session_rolling_center_disagree"
    assert structural["excursion_side"] == "CE"
    assert structural["excursion_first_bar_timestamp"] == bars()[-2]["timestamp"]
    strategy = RangeVWAPReclaimStrategy(cfg, History(bars()))
    context = indicators(regime="TREND", is_selected_option=True)
    strategy.observe_research_excursion(
        OPTION, context, blocked_reason="strategy_regime_or_direction_ineligible"
    )
    first = strategy.get_research_snapshot()["opportunities"]
    assert len(first) == 1
    assert first[0]["dominant_rejection"] == "strategy_regime_or_direction_ineligible"
    assert first[0]["center_gap_atr"] > 0
    assert first[0]["volatility_ratio"] > 0
    assert first[0]["quote"]["ask"] == 100.0
    assert first[0]["status"] == "rejected"
    strategy.observe_research_excursion(
        OPTION, context, blocked_reason="strategy_regime_or_direction_ineligible"
    )
    assert len(strategy.get_research_snapshot()["opportunities"]) == 1
    assert first[0]["observed_decisions"] == 1


def test_shadow_local_range_in_trend_uses_selected_contract() -> None:
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    context = indicators(regime="TREND", regime_raw="trend", regime_gate_allowed=True)
    reason = "strategy_regime_ineligible"
    strategy.observe_research_excursion(
        "NFO:NIFTY26NOV25300CE",
        dict(context, is_selected_option=False, selected_ce=OPTION),
        blocked_reason=reason,
    )
    strategy.observe_research_excursion(OPTION, context, blocked_reason=reason)
    record = strategy.get_research_snapshot()["opportunities"][0]
    assert record["symbol"] == OPTION
    assert record["local_range_candidate"] is True
    assert record["local_range_session_vwap_setup"] is True
    assert record["status"] == "rejected"
    assert record["dominant_rejection"] == reason
    assert record["option_fills_verified"] is False

    for raw, allowed in (("unknown", True), ("trend", False)):
        blocked = RangeVWAPReclaimStrategy(
            RangeVWAPReclaimStrategyConfig(), History(bars())
        )
        blocked.observe_research_excursion(
            OPTION,
            dict(context, regime_raw=raw, regime_gate_allowed=allowed),
            blocked_reason=reason,
        )
        row = blocked.get_research_snapshot()["opportunities"][0]
        assert row["local_range_session_vwap_setup"] is False


def test_local_range_is_independent_of_session_center_gate() -> None:
    cfg = RangeVWAPReclaimStrategyConfig(max_secondary_center_deviation_atr=0.001)
    result = assess_range_vwap_reclaim(bars(), decision_at=decision_at(), config=cfg)
    assert result["qualified"] is False
    assert result["local_range_candidate"] is True
    assert result["local_range_persistent"] is True
    assert result["local_range_state"] == "RANGE"
    assert result["local_lower_boundary_rejections"] > 0
    assert result["local_upper_boundary_rejections"] > 0
    assert result["broader_60bar_directional_efficiency"] is None

    breakout = bars()
    breakout[-1].update(open=25275.0, high=25285.0, low=25270.0, close=25280.0)
    changed = assess_range_vwap_reclaim(breakout, decision_at=decision_at(), config=cfg)
    assert changed["local_range_state"] == "BREAKOUT"
    assert changed["local_range_confirmed"] is False
    assert changed["local_range_evidence_fraction"] == 0.0
    assert (
        changed["rolling_20m_secondary_center"]
        == result["rolling_20m_secondary_center"]
    )


def test_local_center_replay_uses_frozen_target_and_stronger_payoff(
    monkeypatch, tmp_path
) -> None:
    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "REPLAY_ISOLATED_PROCESS": "true",
        "ENABLE_RANGE_VWAP_REPLAY": "true",
        "RANGE_VWAP_LOCAL_REPLAY": "true",
        "BROKER_SIMULATION": "true",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
        "ENABLE_LIVE": "false",
        "ENABLE_LIVE_TRADING": "false",
        "ORDERS__ENABLE_LIVE": "false",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
    }.items():
        monkeypatch.setenv(key, value)
    cfg = RangeVWAPReclaimStrategyConfig(max_secondary_center_deviation_atr=0.001)
    structure = assess_range_vwap_reclaim(bars(), decision_at=decision_at(), config=cfg)
    assert structure["reason"] == "session_rolling_center_disagree"
    assert structure["qualified"] is False
    assert structure["local_replay_candidate"]["side"] == "CE"

    # This fixture tests the admission handoff, not historical profitability.
    calls = []

    def model(_quote, **kwargs):
        calls.append(kwargs)
        return {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.8,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
            "model_only": True,
        }

    monkeypatch.setattr(range_module, "assess_option_cost_risk", model)
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda now=None: "2026-11-18"),
    )
    strategy = RangeVWAPReclaimStrategy(cfg, History(bars()))
    strategy.attach_persistent_guard(PositionManager(str(tmp_path / "local.json")))
    stamp = datetime.fromisoformat(bars()[-1]["timestamp"]).timestamp()
    context = indicators(
        regime="RANGE",
        regime_raw="RANGE",
        regime_stable="RANGE",
        regime_gate_allowed=True,
        regime_transition_pending=False,
        regime_confirmed_completed_bars=2,
        _regime_adjustments={"completed_bar_timestamp": stamp},
    )
    signal = strategy._evaluate_signal(OPTION, context, 100.0)
    assert signal is not None, strategy.last_no_vote_reason
    assert signal.metadata["range_local_center_replay"] is True
    assert (
        signal.metadata["range_futures_target"]
        == structure["rolling_20m_secondary_center"]
    )
    assert signal.metadata["range_required_net_rr"] >= 1.75
    assert calls[0]["futures_target_distance"] == pytest.approx(
        min(structure["rolling_20m_secondary_center"], context["futures_vwap"])
        - context["futures_ltp"]
    )
    assert verified_range_vwap_reversal(
        signal.metadata, strategy=signal.strategy_name, side="CE"
    )
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    assert not verified_range_vwap_reversal(
        signal.metadata, strategy=signal.strategy_name, side="CE"
    )
    live = assess_range_vwap_reclaim(bars(), decision_at=decision_at(), config=cfg)
    assert "local_replay_candidate" not in live


def test_local_regime_is_logged_without_session_excursion(caplog) -> None:
    data = bars()
    data[-2] = dict(data[-3], timestamp=data[-2]["timestamp"])
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), History(data))
    context = indicators(regime="TREND", regime_raw="trend", regime_gate_allowed=True)
    from nifty_scalper_bot.core.market_regime import RegimeSnapshot
    from nifty_scalper_bot.core.market_regime_manager import RegimeDecision
    from nifty_scalper_bot.core.strategy_manager import StrategyManager

    raw = RegimeSnapshot(
        "NSE:NIFTY",
        "trend",
        0.8,
        "futures_adx_momentum_alignment",
        decision_at().timestamp(),
        {"completed_bar_timestamp": 123.0, "volatility_risk_confidence": 0.0},
    )
    gate = RegimeDecision(
        True,
        (),
        False,
        decision_at().timestamp(),
        raw_snapshot=raw,
        stable_snapshot=raw,
    )
    context.update(StrategyManager._regime_shadow_context(raw, gate))
    with caplog.at_level("INFO"):
        strategy.observe_research_excursion(
            OPTION, context, blocked_reason="strategy_regime_ineligible"
        )
        strategy.observe_research_excursion(
            OPTION, context, blocked_reason="strategy_regime_ineligible"
        )
    records = [r for r in caplog.records if "RANGE_VWAP_LOCAL_REGIME " in r.message]
    assert len(records) == 1
    record = json.loads(records[0].message.split("RANGE_VWAP_LOCAL_REGIME ", 1)[1])
    proof = assess_range_vwap_reclaim(
        data, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    assert proof["qualified"] is False
    assert record["session_vwap_setup_qualified"] is False
    assert record["session_vwap_setup_reason"] == proof["reason"]
    assert record["regime_research_proof"] == context["regime_research_proof"]


def test_qualified_excursion_reuses_first_futures_identity_not_option_bar() -> None:
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    context = indicators()
    strategy._evaluate_signal(OPTION, context, 100.0)
    records = strategy.get_research_snapshot()["opportunities"]
    assert len(records) == 1
    record = records[0]
    assert record["excursion_first_bar"] == bars()[-2]["timestamp"]
    assert record["identity"].startswith(FUTURE + ":CE:")
    assert record["symbol"] == OPTION
    assert record["option_fills_verified"] is False


def test_partial_intraday_history_cannot_impersonate_session_vwap() -> None:
    data = bars()[5:]
    proof = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(min_history_bars=40),
    )
    assert proof["reason"] == "session_open_anchor_missing"


def test_reclaim_must_close_inside_band_precomputed_before_confirmation() -> None:
    data = bars()
    weak = data[-1]
    weak.update(open=25238.0, close=25243.0, high=25244.0, low=25237.5)
    proof = assess_range_vwap_reclaim(
        data,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert proof["qualified"] is False
    assert proof["reason"] == "no_completed_band_reentry"
    assert proof["lower_band_before_confirmation"] > weak["close"]


def test_confirmation_candle_cannot_move_its_own_outer_band() -> None:
    original = assess_range_vwap_reclaim(
        bars(),
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    modified = bars()
    modified[-1]["volume"] = 100000.0
    modified[-1]["high"] += 1.0
    other = assess_range_vwap_reclaim(
        modified,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    for key in (
        "session_vwap_before_confirmation",
        "rolling_20m_secondary_center",
        "lower_band_before_confirmation",
        "upper_band_before_confirmation",
    ):
        assert original[key] == other[key]


def test_missing_provisional_gaps_conflicts_and_stale_fail_closed() -> None:
    cfg = RangeVWAPReclaimStrategyConfig()
    missing = bars()
    missing[-1]["is_complete"] = False
    assert not assess_range_vwap_reclaim(
        missing, decision_at=decision_at(), config=cfg
    )["qualified"]
    gap = bars()
    gap.pop(-10)
    assert (
        assess_range_vwap_reclaim(gap, decision_at=decision_at(), config=cfg)["reason"]
        == "futures_history_gap"
    )
    noncanonical = bars()
    noncanonical[15]["timestamp"] = (
        datetime(2026, 11, 18, 9, 30, 30, tzinfo=IST)
    ).isoformat()
    assert (
        assess_range_vwap_reclaim(noncanonical, decision_at=decision_at(), config=cfg)[
            "reason"
        ]
        == "noncanonical_minute_timestamp"
    )
    dup = bars()
    fake = dict(dup[-1])
    fake["close"] += 0.25
    dup.append(fake)
    assert (
        assess_range_vwap_reclaim(dup, decision_at=decision_at(), config=cfg)["reason"]
        == "conflicting_futures_bar"
    )
    stale = assess_range_vwap_reclaim(
        bars(), decision_at=decision_at() + timedelta(minutes=4), config=cfg
    )
    assert stale["reason"] == "futures_completed_bar_stale"


def test_drift_and_center_disagreement_exclude_trends() -> None:
    trend = bars()
    for i, row in enumerate(trend):
        close = 25200.0 + i * 15
        row.update(open=close - 2, high=close + 3, low=close - 3, close=close)
    assert not assess_range_vwap_reclaim(
        trend,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )["qualified"]
    assert not assess_range_vwap_reclaim(
        bars(),
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(max_secondary_center_deviation_atr=0.001),
    )["qualified"]


def test_reachable_option_reward_is_futures_delta_theta_and_cost_limited() -> None:
    cfg = RangeVWAPReclaimStrategyConfig()
    quote = {
        "bid": 99.8,
        "ask": 100.0,
        "atr": 6.0,
        "lot_size": 65,
        "delta": 0.55,
        "theta": -15.0,
        "theta_period": "trading_day",
        "delta_underlying": "NIFTY_SPOT",
        "spot_ltp": 25230.0,
        "futures_ltp": 25245.0,
        "futures_atr": 7.0,
    }
    a = assess_option_cost_risk(
        quote,
        config=cfg,
        side="CE",
        futures_target_distance=35,
        futures_stop_distance=3,
    )
    assert a["qualified"] is True, a
    # Bid-based stop activation and adverse liquidation are distinct prices.
    assert (
        0 < a["modeled_stressed_stop_fill_price"] < a["stop_price_model"] < quote["ask"]
    )
    assert a["worst_stop_loss_including_costs"] <= 773
    assert a["net_reward_risk"] >= 1.5
    assert a["projected_premium_gain_points"] < 0.55 * 35
    assert a["theta_cost_source"] == "observed_theta_trading_day_linear_stress"
    assert (
        a["pricing_scenarios"]["at_vwap_fixed_basis"]["net_rr"] >= a["net_reward_risk"]
    )
    b = assess_option_cost_risk(
        quote,
        config=RangeVWAPReclaimStrategyConfig(slippage_stress_bps=200),
        side="CE",
        futures_target_distance=35,
        futures_stop_distance=3,
    )
    assert b.get("net_reward_risk", 0) < a["net_reward_risk"]


def test_missing_delta_expiry_side_wide_spread_and_high_cash_risk_reject() -> None:
    cfg = RangeVWAPReclaimStrategyConfig(max_trade_cash_risk=773.0)
    quote = {
        "bid": 99.8,
        "ask": 100,
        "atr": 6,
        "lot_size": 65,
        "delta": 0.55,
        "delta_underlying": "NIFTY_SPOT",
        "spot_ltp": 25230,
        "futures_ltp": 25245,
        "futures_atr": 7,
    }

    def assess(updated: dict, side: str = "CE", gap: float = 3) -> str:
        return str(
            assess_option_cost_risk(
                updated,
                config=cfg,
                side=side,
                futures_target_distance=35,
                futures_stop_distance=gap,
            )["reason"]
        )

    assert assess({**quote, "delta": None}) == "option_delta_unverified"
    assert assess({**quote, "delta": -0.55}) == "option_delta_side_conflict"
    assert assess({**quote, "bid": 95}) == "option_spread_too_wide"
    assert assess(quote, gap=60) == "cash_risk_over_cap"
    assert assess_option_cost_risk(quote, config=cfg)["reason"] == (
        "option_contract_side_missing"
    )


def test_range_model_does_not_impose_retired_fixed_cash_ceiling() -> None:
    quote = {
        "bid": 99.8,
        "ask": 100.0,
        "atr": 6.0,
        "lot_size": 200,
        "delta": 0.55,
        "delta_underlying": "NIFTY_SPOT",
        "spot_ltp": 25230.0,
        "futures_ltp": 25245.0,
        "futures_atr": 7.0,
    }
    args = dict(side="CE", futures_target_distance=35, futures_stop_distance=3)
    model = assess_option_cost_risk(
        quote, config=RangeVWAPReclaimStrategyConfig(), **args
    )
    assert model["worst_stop_loss_including_costs"] > 773
    assert model["qualified"] is True, model
    explicit = assess_option_cost_risk(
        quote, config=RangeVWAPReclaimStrategyConfig(max_trade_cash_risk=773), **args
    )
    assert explicit["reason"] == "cash_risk_over_cap"


def test_context_only_taxonomy_blocks_broker_trigger() -> None:
    assert canonical_strategy_role("range_vwap") == "context"
    assert canonical_strategy_role("RangeVWAPReclaim") == "context"


def test_shadow_opposing_trend_bias_still_uses_structural_reversal(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    engine = History(bars()[:-1])
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0.0), engine
    )
    earlier = decision_at() - timedelta(minutes=1)
    assert (
        strategy._evaluate_signal(
            OPTION, indicators(decision_at=earlier.isoformat()), 100.0
        )
        is None
    )
    assert strategy._regime_bars[FUTURE][1] == 1
    # The *next* chronological finalized candle confirms sustained RANGE.
    engine.history = bars()
    signal = strategy._evaluate_signal(OPTION, indicators(), 100.0)
    assert signal is not None, strategy.last_no_vote_reason
    assert signal.metadata["role"] == "context"
    assert signal.metadata["can_trigger"] is False
    assert signal.metadata["research_only"] is True
    assert signal.metadata["prior_trend_bias"] == "PE"
    assert strategy._evaluate_signal(OPTION, indicators(), 100.0) is None
    assert engine.calls == 3


def test_live_mode_never_emits_entry_trigger(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    engine = History(bars()[:-1])
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0.0), engine
    )
    strategy._evaluate_signal(
        OPTION,
        indicators(decision_at=(decision_at() - timedelta(minutes=1)).isoformat()),
        100.0,
    )
    engine.history = bars()
    assert strategy._evaluate_signal(OPTION, indicators(), 100.0) is None


def test_stale_regime_transition_expiry_flow_and_option_selection_reject(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    for override in (
        {"data_age_seconds": 10},
        {"regime": "trend"},
        {"regime": "CHOPPY", "regime_transition_pending": True},
        {"direction_transition": True},
        {"underlying_direction_state": "TRANSITION"},
        {"tradable_quote": False},
        {"is_selected_option": False, "strike_distance_from_atm": 150},
        {"days_to_expiry": 0},
        {"days_to_expiry": None},
        {"ofi_ready": False},
        {"ofi_3s_normalized": -0.3},
        {"depth_imbalance": -0.30},
        {"active_futures_symbol": None},
        {"futures_ltp": 25285},
        {"futures_vwap": None},
        {"futures_vwap": 25300},
        {"futures_vwap_source": "derived_index_vwap"},
    ):
        strategy = RangeVWAPReclaimStrategy(
            RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0.0),
            History(bars()),
        )
        strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
        assert strategy._evaluate_signal(OPTION, indicators(**override), 100.0) is None


def test_bearish_pe_reclaim_mirrors_bullish_futures_without_old_bias(monkeypatch):
    """Both CE and PE require positive *option premium* OFI."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    midpoint = 25250.0
    bearish: list[dict] = []
    for item in bars():
        mirrored = dict(item)
        mirrored.update(
            open=2 * midpoint - item["open"],
            high=2 * midpoint - item["low"],
            low=2 * midpoint - item["high"],
            close=2 * midpoint - item["close"],
        )
        bearish.append(mirrored)
    proof = assess_range_vwap_reclaim(
        bearish,
        decision_at=decision_at(),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert proof["qualified"] is True, proof
    assert proof["side"] == "PE"
    engine = History(bearish[:-1])
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0.0), engine
    )
    early = decision_at() - timedelta(minutes=1)
    strategy._evaluate_signal(
        "NFO:NIFTY26NOV25250PE",
        indicators(decision_at=early.isoformat()),
        100.0,
    )
    engine.history = bearish
    result = strategy._evaluate_signal(
        "NFO:NIFTY26NOV25250PE",
        indicators(
            underlying_direction_bias="CE",
            futures_ltp=25254.7,
            delta=-0.55,
            range_orderflow_confirmation={
                **indicators()["range_orderflow_confirmation"],
                "candidate_symbol": "NFO:NIFTY26NOV25250PE",
            },
        ),
        100.0,
    )
    assert result is not None, strategy.last_no_vote_reason
    assert result.metadata["side"] == "PE"
    assert result.metadata["role"] == "context"
    assert result.metadata["can_trigger"] is False


def test_regime_confirmation_never_counts_duplicate_or_backward_bar():
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    t = bars()[-2]["timestamp"]
    newer = bars()[-1]["timestamp"]
    assert strategy._regime_bar_confirmed(FUTURE, t) is False
    assert strategy._regime_bar_confirmed(FUTURE, t) is False
    assert strategy._regime_bar_confirmed(FUTURE, newer) is True
    assert strategy._regime_bar_confirmed(FUTURE, t) is False
    assert strategy._regime_bars[FUTURE] == (newer, 2)
    assert strategy._regime_bar_confirmed(FUTURE, newer) is True


def test_same_excursion_requires_real_vwap_reset():
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    key = (FUTURE, "CE", "2026-11-18")
    strategy._consumed_excursions.add(key)
    strategy._maybe_reset_excursions(
        FUTURE,
        {
            "underlying_latest_close": 25230.0,
            "session_vwap_before_confirmation": 25250.0,
            "futures_atr": 6.0,
        },
    )
    assert key in strategy._consumed_excursions
    strategy._maybe_reset_excursions(
        FUTURE,
        {
            "underlying_latest_close": 25249.0,
            "session_vwap_before_confirmation": 25250.0,
            "futures_atr": 6.0,
        },
    )
    assert key not in strategy._consumed_excursions


def test_unresolved_broker_reservation_cannot_rearm_on_vwap_touch() -> None:
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    key = (FUTURE, "CE", "2026-11-18")
    setup_id = "range_session_vwap:unknown-order"
    strategy._seen.add(setup_id)
    strategy._consumed_excursions.add(key)
    strategy._pending_excursions[setup_id] = key
    strategy._maybe_reset_excursions(
        FUTURE,
        {
            "underlying_latest_close": 25249.0,
            "session_vwap_before_confirmation": 25250.0,
            "futures_atr": 6.0,
        },
    )
    assert key in strategy._consumed_excursions


def test_reclaim_does_not_require_redundant_remaining_gap() -> None:
    cfg = RangeVWAPReclaimStrategyConfig(min_remaining_center_gap_atr=999.0)
    proof = assess_range_vwap_reclaim(bars(), decision_at=decision_at(), config=cfg)
    assert proof["qualified"] is True, proof
    assert proof["remaining_vwap_distance_atr"] > 0
    assert proof["candidate_session_anchored_band_points"] > 0


def test_orderflow_absence_is_not_false_holdoff(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0), History(bars())
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    assert (
        strategy._evaluate_signal(
            OPTION, indicators(range_orderflow_confirmation=None), 100.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "range_orderflow_handoff_missing"
    report = strategy.get_research_snapshot()
    assert report["completed_band_reclaims"] == 1
    assert report["shadow_net_expectancy"] is None


def test_orderflow_mismatched_quote_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0), History(bars())
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    proof = {
        **indicators()["range_orderflow_confirmation"],
        "quote_update_version": 999,
    }
    assert (
        strategy._evaluate_signal(
            OPTION, indicators(range_orderflow_confirmation=proof), 100.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == (
        "range_orderflow_quote_or_holdoff_unverified"
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("context_age_seconds", False, "range_underlying_context_stale"),
        ("context_age_seconds", True, "range_underlying_context_stale"),
        ("data_age_seconds", False, "range_option_quote_stale"),
        ("data_age_seconds", True, "range_option_quote_stale"),
        ("ofi_3s_normalized", True, "range_independent_option_flow_unconfirmed"),
        ("ofi_1s_normalized", False, "range_independent_option_flow_unconfirmed"),
        ("depth_imbalance", True, "range_option_book_depth_unverified"),
        ("depth_imbalance", float("nan"), "range_option_book_depth_unverified"),
        ("depth_imbalance", "invalid", "range_option_book_depth_unverified"),
    ],
)
def test_malformed_numeric_evidence_fails_closed(monkeypatch, field, value, reason):
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(
        range_module,
        "assess_option_cost_risk",
        lambda *_a, **_k: {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.9,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
        },
    )
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    assert (
        strategy._evaluate_signal(OPTION, indicators(**{field: value}), 100.0) is None
    )
    assert strategy.last_no_vote_reason == reason


def test_spot_basis_and_delta_provenance_required() -> None:
    cfg = RangeVWAPReclaimStrategyConfig()
    quote = {
        "bid": 99.8,
        "ask": 100,
        "atr": 6,
        "lot_size": 65,
        "delta": 0.55,
        "futures_atr": 7,
    }
    inputs = {
        "config": cfg,
        "side": "CE",
        "futures_target_distance": 35,
        "futures_stop_distance": 3,
    }
    assert assess_option_cost_risk(quote, **inputs)["reason"] == (
        "spot_futures_basis_unverified"
    )
    quote.update(spot_ltp=25230, futures_ltp=25245)
    assert assess_option_cost_risk(quote, **inputs)["reason"] == (
        "option_delta_underlying_unverified"
    )
    quote["delta_underlying"] = "NIFTY_SPOT"
    result = assess_option_cost_risk(quote, **inputs)
    assert result["model_only"] is True
    assert result["observed_basis_points"] == 15
    stalled = result["pricing_scenarios"]["stalled_time_stop"]
    # ₹100 ask, two ₹1 fallback haircuts, 25 bps slippage and ₹0.20 spread.
    assert stalled["exit_bid"] == pytest.approx(97.555)
    assert stalled["net_reward"] < 0
    assert result["vwap_limited_target_price_model"] == pytest.approx(110.7719)
    assert result["stop_price_model"] == pytest.approx(95.3)


def test_authenticated_history_recovery_preserves_open_anchor() -> None:
    live = bars()[5:]
    recovered = []
    for row in bars()[:5]:
        bar = dict(row)
        start = datetime.fromisoformat(bar["timestamp"])
        bar.update(
            symbol=FUTURE,
            source="local_persisted_1m_futures",
            available_at=(start + timedelta(minutes=1)).isoformat(),
        )
        recovered.append(bar)
    merged, status = _restore_authenticated_session_bars(
        live, recovered, future=FUTURE, decision_at=decision_at()
    )
    assert status == "authenticated_local_session_recovery"
    assert assess_range_vwap_reclaim(
        merged, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )["qualified"]
    recovered[0]["source"] = "unverified_broker_snapshot"
    _, status = _restore_authenticated_session_bars(
        live, recovered, future=FUTURE, decision_at=decision_at()
    )
    assert status == "unverified_recovered_bar"


@pytest.mark.parametrize("mode", ["LIVE", "LIVE_SIMULATION"])
def test_range_pilot_emits_executable_stop_target_only_with_proof(
    monkeypatch,
    tmp_path,
    mode,
) -> None:
    for key, value in {
        "EXECUTION_MODE": mode,
        "ENABLE_LIVE": "true" if mode == "LIVE" else "false",
        "ENABLE_LIVE_TRADING": "false",
        "ORDERS__ENABLE_LIVE": "false",
        "ENABLE_RANGE_VWAP_LIVE": "true" if mode == "LIVE" else "false",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "REPLAY_ISOLATED_PROCESS": "true",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
        "BROKER_SIMULATION": "true",
        "ENABLE_RANGE_VWAP_REPLAY": "true",
    }.items():
        monkeypatch.setenv(key, value)
    # Isolate the approval plumbing from the separate option cost-model tests.
    monkeypatch.setattr(
        range_module,
        "assess_option_cost_risk",
        lambda *_args, **_kwargs: {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.6,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
            "model_only": True,
        },
    )
    engine = History(bars()[:-1])
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), engine)
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda now=None: "2026-11-18"),
    )
    strategy.attach_persistent_guard(PositionManager(str(tmp_path / "positions.json")))
    strategy._evaluate_signal(
        OPTION,
        indicators(decision_at=(decision_at() - timedelta(minutes=1)).isoformat()),
        100.0,
    )
    engine.history = bars()
    signal = strategy._evaluate_signal(OPTION, indicators(), 100.0)
    assert signal is not None, strategy.last_no_vote_reason
    assert signal.metadata["role"] == "trigger"
    assert signal.metadata["can_trigger"] is True
    assert signal.metadata["research_only"] is False
    assert signal.metadata["range_option_flow_verified"] is True
    assert signal.stop_loss == 94.0
    assert signal.target == 112.0
    assert verified_range_vwap_reversal(
        signal.metadata, strategy=signal.strategy_name, side="CE"
    )
    if mode == "LIVE_SIMULATION":
        from types import SimpleNamespace

        from nifty_scalper_bot.backtesting.runtime_research import ArchivedBroker
        from nifty_scalper_bot.execution.paper_fill_engine import PaperFillEngine

        monkeypatch.setenv("PAPER__SLIPPAGE_BPS", "0")
        broker = ArchivedBroker({})
        broker.paper = PaperFillEngine(
            SimpleNamespace(
                get_quote=lambda *a, **k: {
                    "ltp": 99.9,
                    "bid": 99.8,
                    "ask": 100.0,
                    "ask_quantity": 65,
                }
            ),
            SimpleNamespace(lot_size_for_symbol=lambda symbol: 65),
        )
        simulated_fill = broker.place_order(
            symbol=signal.symbol,
            transaction_type=signal.signal,
            order_type="LIMIT",
            quantity=65,
            price=signal.entry_price,
        )
        assert simulated_fill["filled_quantity"] == 65
        assert simulated_fill["average_price"] == 100.0
        assert simulated_fill["fees"] > 0

    # The first strategy evaluation can reuse the manager's two completed
    # RANGE observations, but only at the exact futures evidence timestamp.
    fresh = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), History(bars()))
    fresh.attach_persistent_guard(PositionManager(str(tmp_path / "fresh.json")))
    stamp = datetime.fromisoformat(bars()[-1]["timestamp"]).timestamp()
    context = indicators(
        regime="RANGE",
        regime_raw="RANGE",
        regime_stable="RANGE",
        regime_gate_allowed=True,
        regime_transition_pending=False,
        regime_confirmed_completed_bars=2,
        _regime_adjustments={"completed_bar_timestamp": stamp - 60},
    )
    assert fresh._evaluate_signal(OPTION, context, 100.0) is None
    assert fresh.last_no_vote_reason == "range_two_completed_regime_bars_required"
    context["_regime_adjustments"]["completed_bar_timestamp"] = stamp
    signal = fresh._evaluate_signal(OPTION, context, 100.0)
    assert signal is not None, fresh.last_no_vote_reason
    assert signal.metadata["range_option_flow_verified"] is True


def test_broader_direction_can_coexist_with_local_range() -> None:
    data = bars()
    start = datetime.fromisoformat(data[0]["timestamp"])
    prefix = []
    for i in range(30):
        close = 25250.0 + (30 - i) * 10
        prefix.append(
            {
                "timestamp": (start + timedelta(minutes=i)).isoformat(),
                "open": close + 2.0,
                "high": close + 2.5,
                "low": close - 2.0,
                "close": close,
                "volume": 1000.0,
                "is_complete": True,
            }
        )
    for row in data:
        row["timestamp"] = (
            datetime.fromisoformat(row["timestamp"]) + timedelta(minutes=30)
        ).isoformat()
    result = assess_range_vwap_reclaim(
        prefix + data,
        decision_at=decision_at() + timedelta(minutes=30),
        config=RangeVWAPReclaimStrategyConfig(),
    )
    assert result["broader_60bar_trend_side"] == "PE"
    assert result["local_range_confirmed"] is True


def test_local_breakout_and_opposing_broad_trend_veto_reversal(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    original = range_module.assess_range_vwap_reclaim
    overrides = {"local_range_breakout": True}

    def assessment(*args, **kwargs):
        return {**original(*args, **kwargs), **overrides}

    monkeypatch.setattr(range_module, "assess_range_vwap_reclaim", assessment)
    for expected, updates in (
        ("range_local_breakout_invalidated", {}),
        (
            "range_counter_broad_trend_local_reclaim_unconfirmed",
            {
                "local_range_breakout": False,
                "broader_60bar_trend_side": "PE",
                "local_range_confirmed": False,
            },
        ),
        (
            "range_counter_broad_trend_option_flow_insufficient",
            {"local_range_confirmed": True, "local_reclaim_side": "CE"},
        ),
    ):
        overrides.update(updates)
        strategy = RangeVWAPReclaimStrategy(
            RangeVWAPReclaimStrategyConfig(), History(bars())
        )
        strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
        assert (
            strategy._evaluate_signal(OPTION, indicators(ofi_3s_normalized=0.15), 100.0)
            is None
        )
        assert strategy.last_no_vote_reason == expected


def test_live_range_pilot_rejects_unpriced_or_overbudget_signal(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    for risk, stop, target in (
        (774.0, 94.0, 112.0),
        (650.0, 105.0, 112.0),
        (650.0, 94.0, 99.0),
    ):
        monkeypatch.setattr(
            range_module,
            "assess_option_cost_risk",
            lambda *_args, **_kwargs: {
                "qualified": True,
                "worst_stop_loss_including_costs": risk,
                "net_reward_risk": 1.6,
                "stop_price_model": stop,
                "vwap_limited_target_price_model": target,
                "model_only": True,
            },
        )
        strategy = RangeVWAPReclaimStrategy(
            RangeVWAPReclaimStrategyConfig(), History(bars())
        )
        strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
        assert strategy._evaluate_signal(OPTION, indicators(), 100.0) is None


@pytest.mark.parametrize(
    "reason", ["no_affordable_execution_candidate", "strategy_vote_not_forwarded"]
)
def test_range_setup_lifecycle_reuses_manager_broker_callbacks(reason) -> None:
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    setup_id = "range_session_vwap:NFO:NIFTY26NOVFUT:CE:2026-11-18T10:01:00+05:30"
    key = (FUTURE, "CE", "2026-11-18")
    opportunity = "one"
    strategy._seen.add(setup_id)
    strategy._consumed_excursions.add(key)
    strategy._pending_excursions[setup_id] = key
    strategy._opportunities[opportunity] = {
        "status": "cost_eligible",
        "modeled_cost_eligible": True,
        "setup_id": setup_id,
    }

    # Wrong side, ambiguous broker rejection and stale setup are never released.
    strategy.notify_entry_rejected(
        "PE", setup_id=setup_id, reason="no_affordable_execution_candidate"
    )
    strategy.notify_entry_rejected(
        "CE", setup_id="other", reason="no_affordable_execution_candidate"
    )
    strategy.notify_entry_rejected(
        "CE", setup_id=setup_id, reason="broker_submit_unknown"
    )
    assert setup_id in strategy._seen and key in strategy._consumed_excursions

    # Only deterministic pre-broker rejection can release the guard.
    strategy.notify_entry_rejected("CE", setup_id=setup_id, reason=reason)
    assert setup_id not in strategy._seen
    assert key not in strategy._consumed_excursions
    assert setup_id not in strategy._pending_excursions
    report = strategy.get_research_snapshot()
    assert report["cost_eligible_candidates"] == 1
    assert report["prebroker_capacity_rejections"] == int(
        reason == "no_affordable_execution_candidate"
    )
    assert report["prebroker_arbitration_rejections"] == int(
        reason == "strategy_vote_not_forwarded"
    )
    assert report["broker_orders_accepted"] == 0

    # Accepted order claims remain consumed even on subsequent rejection calls.
    strategy._seen.add(setup_id)
    strategy._consumed_excursions.add(key)
    strategy._pending_excursions[setup_id] = key
    strategy.notify_entry_accepted("CE", setup_id=setup_id)
    strategy.notify_entry_rejected(
        "CE", setup_id=setup_id, reason="no_affordable_execution_candidate"
    )
    assert setup_id in strategy._seen
    assert key in strategy._consumed_excursions
    assert report["option_fills_verified"] is False
    assert strategy.get_research_snapshot()["broker_orders_accepted"] == 1


def test_unarmed_range_pilot_does_not_consume_setup(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "false")
    engine = History(bars())
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(min_net_reward_risk=0.0), engine
    )
    strategy._regime_bar_confirmed(FUTURE, bars()[-2]["timestamp"])
    assert strategy._evaluate_signal(OPTION, indicators(), 100.0) is None
    assert not strategy._seen
    assert not strategy._consumed_excursions


def test_session_open_anchor_supports_utc_and_rejects_stale_or_naive() -> None:
    observed = [{"timestamp": "2026-11-19T03:45:00Z", "is_complete": True}]
    decision = datetime(2026, 11, 19, 10, 0, tzinfo=IST)
    assert has_ist_session_anchor(observed, decision_at=decision)
    assert has_ist_session_anchor(
        [{"timestamp": "2026-11-19T09:15:00+05:30"}],
        decision_at=decision,
    )
    assert not has_ist_session_anchor(
        [{"timestamp": "2026-11-18T03:45:00Z"}],
        decision_at=decision,
    )
    assert not has_ist_session_anchor(
        [{"timestamp": "2026-11-19T09:15:00"}],
        decision_at=decision,
    )
    assert not has_ist_session_anchor(
        [{"timestamp": "2026-11-19T03:46:00Z"}],
        decision_at=decision,
    )
    assert not has_ist_session_anchor([], decision_at=decision)
    assert not has_ist_session_anchor(observed, decision_at="bad_timestamp")


def test_live_range_durable_guard_survives_restart_and_preserves_unknown_order(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda now=None: "2026-11-18"),
    )
    file = tmp_path / "positions.json"
    owner = PositionManager(str(file))
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy.attach_persistent_guard(owner)
    assert strategy._load_persistent_guard(decision_at())
    setup_id = "range_session_vwap:NFO:NIFTY26NOVFUT:CE:2026-11-18T09:59:00+05:30"
    excursion = (FUTURE, "CE", "2026-11-18")
    strategy._seen.add(setup_id)
    strategy._consumed_excursions.add(excursion)
    strategy._pending_excursions[setup_id] = excursion
    assert strategy._persist_guard()

    # Reload the exact canonical position snapshot; no separate guard file.
    restored_owner = PositionManager(str(file))
    restored = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    restored.attach_persistent_guard(restored_owner)
    assert restored._load_persistent_guard(decision_at())
    assert setup_id in restored._seen
    assert excursion in restored._consumed_excursions
    restored.notify_entry_rejected(
        "CE", setup_id=setup_id, reason="broker_submit_unknown"
    )
    assert setup_id in restored._seen
    assert excursion in restored._consumed_excursions

    # Deterministic PRE-broker rejection may release, and release is durable.
    restored.notify_entry_rejected(
        "CE", setup_id=setup_id, reason="no_affordable_execution_candidate"
    )
    again = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), History(bars()))
    again.attach_persistent_guard(PositionManager(str(file)))
    assert again._load_persistent_guard(decision_at())
    assert setup_id not in again._seen
    assert excursion not in again._consumed_excursions


def test_range_guard_fails_closed_without_persisted_owner(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    assert not strategy._load_persistent_guard(decision_at())
    assert not strategy._persist_guard()


def test_range_guard_does_not_authorize_memory_only_write(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda now=None: "2026-11-18"),
    )
    owner = PositionManager(str(tmp_path / "positions.json"))
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy.attach_persistent_guard(owner)
    assert strategy._load_persistent_guard(decision_at())

    def no_disk_write(*_args, **_kwargs) -> None:
        raise OSError("test simulated disk failure")

    monkeypatch.setattr(owner, "save_state", no_disk_write)
    strategy._seen.add("range_session_vwap:NFO:NIFTY26NOVFUT:CE:test")
    strategy._consumed_excursions.add((FUTURE, "CE", "2026-11-18"))
    assert not strategy._persist_guard()


def test_nested_range_requires_aligned_canonical_spot_and_futures(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("REGIME_FUTURES_LED_ENABLED", "true")
    monkeypatch.setenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED", "false")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LOCAL_TREND_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    context = indicators(
        regime="TREND",
        regime_raw="TREND",
        regime_stable="TREND",
        regime_gate_allowed=True,
        regime_transition_pending=False,
    )
    strategy._evaluate_signal(OPTION, context, 100.0)
    assert strategy.last_no_vote_reason == "range_durable_setup_guard_unavailable"
    monkeypatch.setattr(strategy, "_load_persistent_guard", lambda _at: True)
    strategy._evaluate_signal(OPTION, context, 100.0)
    assert strategy.last_no_vote_reason == "range_local_spot_futures_bar_unaligned"

    # One late close must not wipe the previous verified observation.
    key = f"{FUTURE}:LOCAL_TREND"
    previous = bars()[-2]["timestamp"]
    current = bars()[-1]["timestamp"]
    strategy._regime_bar_confirmed(key, previous)
    context["_regime_adjustments"] = {
        "completed_bar_timestamp": datetime.fromisoformat(previous).timestamp(),
    }
    assert strategy._evaluate_signal(OPTION, context, 100.0) is None
    assert strategy.last_no_vote_reason == "range_local_spot_futures_bar_unaligned"
    assert strategy._regime_bars[key] == (previous, 1)

    # A matching observation without the required broad/local proof does reset.
    context["_regime_adjustments"]["completed_bar_timestamp"] = datetime.fromisoformat(
        current
    ).timestamp()
    assert strategy._evaluate_signal(OPTION, context, 100.0) is None
    assert strategy.last_no_vote_reason == "range_local_broad_direction_unconfirmed"
    assert key not in strategy._regime_bars

    # V3 removes the mandatory 60-bar trend, not the local two-bar proof.
    monkeypatch.delenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED")
    assert strategy._evaluate_signal(OPTION, context, 100.0) is None
    assert strategy.last_no_vote_reason == "range_two_completed_regime_bars_required"
    assert strategy._regime_bars[key] == (current, 1)
    assert strategy._evaluate_signal(OPTION, context, 100.0) is None
    assert strategy._regime_bars[key] == (current, 1)

    context["regime_raw"] = "RANGE"
    strategy._evaluate_signal(OPTION, context, 100.0)
    reason = "range_local_trend_canonical_evidence_unconfirmed"
    assert strategy.last_no_vote_reason == reason


def test_weekly_selected_option_reaches_existing_range_observer(caplog) -> None:
    weekly = "NFO:NIFTY26D0125700CE"
    history = History(bars())
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), history)
    context = indicators(
        selected_ce=weekly,
        is_selected_option=False,
        regime="TREND",
        regime_raw="trend",
        regime_gate_allowed=True,
    )
    with caplog.at_level("INFO"):
        strategy.observe_research_excursion(
            weekly, context, blocked_reason="strategy_regime_ineligible"
        )
    assert history.calls == 1
    assert any("RANGE_VWAP_LOCAL_REGIME " in r.message for r in caplog.records)
    records = strategy.get_research_snapshot()["opportunities"]
    assert len(records) == 1
    assert records[0]["symbol"] == weekly


def test_rolling_only_reclaim_does_not_reserve_live_opportunity(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(
        range_module.LOGGER,
        "info",
        lambda message, *args, **kwargs: captured.append((message, args)),
    )
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    structure = {
        "qualified": False,
        "reason": "session_rolling_center_disagree",
        "local_range_confirmed": True,
        "local_range_state": "RANGE",
        "local_reclaim_side": "CE",
        "local_reclaim_previous_bar_timestamp": bars()[-2]["timestamp"],
        "bar_timestamp": bars()[-1]["timestamp"],
        "rolling_20m_secondary_center": 25250.0,
    }
    context = indicators(regime="UNKNOWN", is_selected_option=True)
    for _ in range(2):
        strategy._observe_excursion(
            OPTION, context, structure, decision_at=decision_at()
        )
    records = [
        json.loads(args[0])
        for message, args in captured
        if message == "RANGE_VWAP_EXCURSION_OBSERVED %s"
    ]
    assert len(records) == 1
    assert records[0]["excursion_basis"] == "rolling_vwap"
    assert records[0]["quote"]["ask"] == 100.0
    assert strategy._active_opportunity is None
    assert not strategy.get_research_snapshot()["opportunities"]


def test_range_emit_rolls_back_reservation_when_persist_guard_fails(
    monkeypatch, tmp_path
) -> None:
    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "ENABLE_LIVE": "false",
        "ENABLE_LIVE_TRADING": "false",
        "ORDERS__ENABLE_LIVE": "false",
        "ENABLE_RANGE_VWAP_LIVE": "false",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "REPLAY_ISOLATED_PROCESS": "true",
        "ALLOW_REAL_BROKER": "false",
        "ALLOW_NETWORK": "false",
        "BROKER_SIMULATION": "true",
        "ENABLE_RANGE_VWAP_REPLAY": "true",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        range_module,
        "assess_option_cost_risk",
        lambda *_args, **_kwargs: {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.6,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
            "model_only": True,
        },
    )
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda now=None: "2026-11-18"),
    )
    owner = PositionManager(str(tmp_path / "positions.json"))
    engine = History(bars()[:-1])
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), engine)
    strategy.attach_persistent_guard(owner)
    assert strategy._load_persistent_guard(decision_at())
    strategy._evaluate_signal(
        OPTION,
        indicators(decision_at=(decision_at() - timedelta(minutes=1)).isoformat()),
        100.0,
    )
    engine.history = bars()

    real_save_state = owner.save_state

    def _fail_disk(*_args, **_kwargs) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(owner, "save_state", _fail_disk)
    failed_signal = strategy._evaluate_signal(OPTION, indicators(), 100.0)
    assert failed_signal is None
    assert strategy.last_no_vote_reason == "range_durable_setup_reservation_failed"
    assert strategy._seen == set()
    assert strategy._consumed_excursions == set()
    assert strategy._pending_excursions == {}

    monkeypatch.setattr(owner, "save_state", real_save_state)
    recovered_signal = strategy._evaluate_signal(OPTION, indicators(), 100.0)
    assert recovered_signal is not None, strategy.last_no_vote_reason


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_signed_local_breakout_preserves_range_veto_and_prior_boundary(side):
    data = bars()
    close = 25280.0 if side == "CE" else 25220.0
    data[-1].update(open=close, high=close + 2, low=close - 2, close=close)
    result = assess_range_vwap_reclaim(
        data, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    assert result["local_range_breakout"] is True
    assert result["local_range_confirmed"] is False
    assert result["local_range_state"] == "BREAKOUT"
    evidence = result["local_breakout_evidence"]
    assert evidence["side"] == side
    assert evidence["current_close"] == close
    assert evidence["prior_close"] == data[-2]["close"]
    prior = data[:-1][-30:]
    key = "prior_30_high" if side == "CE" else "prior_30_low"
    expected = (
        max(row["high"] for row in prior)
        if side == "CE"
        else min(row["low"] for row in prior)
    )
    assert evidence["boundaries"][key] == expected
    assert key in evidence["mechanisms"]
    assert evidence["atr"] > 0
    ordinary = assess_range_vwap_reclaim(
        bars(), decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    assert ordinary["local_breakout_evidence"] is None


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_signed_two_close_breakout_uses_existing_frozen_local_band(side):
    data = bars()
    delta = 1 if side == "CE" else -1
    prior = 25250.0 + 8 * delta
    close = prior + delta
    data[-2].update(open=prior, high=prior + 2, low=prior - 2, close=prior)
    data[-1].update(open=close, high=close + 2, low=close - 2, close=close)
    result = assess_range_vwap_reclaim(
        data, decision_at=decision_at(), config=RangeVWAPReclaimStrategyConfig()
    )
    evidence = result["local_breakout_evidence"]
    key = "two_closes_above_band" if side == "CE" else "two_closes_below_band"
    assert evidence["mechanisms"] == [key]
    assert evidence["side"] == side
    if side == "CE":
        assert evidence["boundaries"][key] < prior < close
    else:
        assert evidence["boundaries"][key] > prior > close
    assert result["local_range_confirmed"] is False


def test_breakout_watch_recovers_on_later_same_bar_confirmation_without_vote(
    monkeypatch, caplog
):
    from nifty_scalper_bot.core import research_observability as research

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(research, "canonical_max_spread_pct", lambda: 3.0)
    data = bars()
    data[-1].update(open=25279.0, high=25282.0, low=25278.0, close=25280.0)
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), History(data))
    stamp = datetime.fromisoformat(data[-1]["timestamp"])
    first = decision_at()
    later = first + timedelta(seconds=41)
    ctx = indicators(
        regime="range",
        regime_raw="range",
        regime_stable="range",
        regime_gate_allowed=True,
        regime_transition_pending=False,
        selected_ce=OPTION,
        direction_transition=True,
    )

    def evidence_at(at):
        return {
            "decision_at": at.isoformat(),
            "regime_research_proof": {
                "source": "atomic_gate_decision",
                "raw_regime": "range",
                "stable_regime": "range",
                "raw_symbol": "NSE:NIFTY",
                "raw_completed_bar_timestamp": stamp.timestamp(),
                "raw_updated_at": first.timestamp() - 0.5,
                "gate_decided_at": at.timestamp() - 0.1,
                "volatility_risk_confidence": 0.0,
            },
            "_research_direction_sources": {
                role: {
                    "snapshot": {
                        "symbol": contract,
                        "last_tick_ts_ms": (at.timestamp() - 0.3) * 1000,
                        "context_snapshot_version": 1,
                    },
                    "fresh": True,
                    "age_seconds": 0.3,
                    "observation_bias": "CE",
                }
                for role, contract in (
                    ("spot_context", "NSE:NIFTY"),
                    ("futures_context", FUTURE),
                )
            },
            "_research_range_quote": research.project_range_watch_quote(
                {
                    "symbol": OPTION,
                    "source": "ws",
                    "source_timestamp_valid": True,
                    "timestamp_ms": (at.timestamp() - 0.2) * 1000,
                    "instrument_token": 123,
                    "quote_update_version": 123,
                    "tradable_quote": True,
                    "bid": 99.8,
                    "ask": 100.0,
                    "depth": {
                        "buy": [{"price": 99.8, "quantity": 65}],
                        "sell": [{"price": 100.0, "quantity": 65}],
                    },
                },
                {
                    "tradingsymbol": OPTION.split(":")[-1],
                    "name": "NIFTY",
                    "instrument_type": "CE",
                    "instrument_token": 123,
                    "lot_size": 65,
                },
            ),
        }

    ctx.update(evidence_at(first))
    with caplog.at_level("INFO"):
        assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
        assert strategy.last_no_vote_reason == "range_local_breakout_invalidated"
        assert "RANGE_VWAP_BREAKOUT_WATCH " not in caplog.text
        ctx.update(
            evidence_at(later),
            direction_transition=False,
            direction_resolution_reason="spot_futures_agree",
            underlying_direction_bias="CE",
            underlying_direction_state="CONFIRMED_BULL",
            underlying_direction_confidence=0.85,
            context_fresh=True,
        )
        for _ in range(2):
            assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
            assert strategy.last_no_vote_reason == "range_local_breakout_invalidated"
    first_rows = [r for r in caplog.records if "RANGE_VWAP_LOCAL_REGIME " in r.message]
    watches = [r for r in caplog.records if "RANGE_VWAP_BREAKOUT_WATCH " in r.message]
    assert len(first_rows) == len(watches) == 1
    assert (
        json.loads(first_rows[0].message.split("RANGE_VWAP_LOCAL_REGIME ", 1)[1])[
            "local_breakout_evidence"
        ]["side"]
        == "CE"
    )
    recovered = json.loads(watches[0].message.split("RANGE_VWAP_BREAKOUT_WATCH ", 1)[1])
    assert recovered["decision_at"] == later.isoformat()
    assert recovered["risk_approved"] is False
    assert recovered["scope"] == "non_executable_watch"


def test_context_only_range_requires_real_local_structure(monkeypatch):
    for key, val in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
        "ENABLE_RANGE_VWAP_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "REGIME_FUTURES_LED_ENABLED": "true",
        "REGIME_FUTURES_STRUCTURE_V3_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, val)
    engine = History(bars())
    strategy = RangeVWAPReclaimStrategy(RangeVWAPReclaimStrategyConfig(), engine)
    monkeypatch.setattr(strategy, "_load_persistent_guard", lambda _at: True)
    stamp = datetime.fromisoformat(bars()[-1]["timestamp"]).timestamp()
    ctx = indicators(
        regime="UNKNOWN",
        regime_raw="UNKNOWN",
        regime_stable="TREND",
        regime_context_only=True,
        regime_gate_allowed=True,
        regime_transition_pending=True,
        _regime_adjustments={"completed_bar_timestamp": stamp},
    )
    assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
    assert strategy.last_no_vote_reason != "range_two_completed_regime_bars_required"
    key = f"{FUTURE}:LOCAL_CONTEXT"
    assert strategy._regime_bars[key][1] == 1
    assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
    assert strategy._regime_bars[key][1] == 1

    # Genuine breakout must never be rescued by an uncertain regime label.
    changed = bars()
    changed[-1].update(open=25275.0, high=25285.0, low=25270.0, close=25280.0)
    engine.history = changed
    assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
    assert strategy.last_no_vote_reason in {
        "range_local_structure_unconfirmed",
        "range_local_context_structure_invalidated",
    }
    assert key not in strategy._regime_bars


@pytest.mark.parametrize(
    ("hour", "minute", "inside"),
    [(9, 59, False), (10, 0, True), (14, 30, True), (14, 31, False)],
)
def test_range_entry_window_boundaries_are_unchanged(monkeypatch, hour, minute, inside):
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    monkeypatch.setattr(strategy, "_load_persistent_guard", lambda _at: False)
    at = datetime(2026, 11, 18, hour, minute, tzinfo=IST)
    strategy._evaluate_signal(OPTION, indicators(decision_at=at.isoformat()), 100.0)
    assert (strategy.last_no_vote_reason != "range_research_time_window") is inside


@pytest.mark.parametrize(
    ("offset", "spot_side", "future_side", "local_confirmed", "reason", "keep_prior"),
    [
        (-60, "CE", "CE", True, "range_local_spot_futures_bar_unaligned", True),
        (0, "CE", "PE", True, "range_local_broad_direction_conflict", False),
        (0, None, "CE", True, "range_local_broad_direction_unconfirmed", False),
        (0, "CE", "CE", False, "range_local_structure_unconfirmed", False),
    ],
)
def test_context_only_range_attributes_each_local_confirmation_failure(
    monkeypatch, offset, spot_side, future_side, local_confirmed, reason, keep_prior
):
    monkeypatch.setenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED", "true")
    history = bars()
    stamp = history[-1]["timestamp"]
    stamp_seconds = datetime.fromisoformat(stamp).timestamp()
    proof = {
        "bar_timestamp": stamp,
        "broader_60bar_trend_side": future_side,
        "local_range_confirmed": local_confirmed,
    }
    monkeypatch.setattr(
        range_module, "assess_range_vwap_reclaim", lambda *a, **k: proof
    )
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(history)
    )
    monkeypatch.setattr(strategy, "_load_persistent_guard", lambda _at: True)
    monkeypatch.setattr(strategy, "_observe_excursion", lambda *a, **k: None)
    key = f"{FUTURE}:LOCAL_CONTEXT"
    previous = history[-2]["timestamp"]
    strategy._regime_bar_confirmed(key, previous)
    spot_move = 5.0 if spot_side == "CE" else None
    context = indicators(
        regime_context_only=True,
        regime_gate_allowed=True,
        _regime_adjustments={
            "completed_bar_timestamp": stamp_seconds + offset,
            "broader_60bar_directional_efficiency": 0.9 if spot_side else None,
            "broader_60bar_displacement_bps": spot_move,
            "atr_bps": 1.0,
        },
    )
    assert strategy._evaluate_signal(OPTION, context, 100.0) is None
    assert strategy.last_no_vote_reason == reason
    assert (key in strategy._regime_bars) is keep_prior


@pytest.mark.parametrize("regime", ["UNKNOWN", "RANGE", "TREND", "LOW_ACTIVITY"])
def test_context_only_native_range_reentry_can_emit_without_range_label(
    monkeypatch, tmp_path, regime
):
    for key, val in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
        "ENABLE_RANGE_VWAP_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "REGIME_FUTURES_LED_ENABLED": "true",
        "REGIME_FUTURES_STRUCTURE_V3_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(
        range_module,
        "assess_option_cost_risk",
        lambda *_a, **_k: {
            "qualified": True,
            "worst_stop_loss_including_costs": 650.0,
            "net_reward_risk": 1.9,
            "stop_price_model": 94.0,
            "vwap_limited_target_price_model": 112.0,
            "model_only": True,
        },
    )
    monkeypatch.setattr(
        PositionManager,
        "_trading_date_ist",
        staticmethod(lambda _now=None: "2026-11-18"),
    )
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    strategy.attach_persistent_guard(PositionManager(str(tmp_path / "positions.json")))
    stamp = datetime.fromisoformat(bars()[-1]["timestamp"]).timestamp()
    ctx = indicators(
        regime=regime,
        regime_raw=regime,
        regime_stable=regime,
        ofi_3s_normalized=0.15,
        regime_context_only=True,
        regime_gate_allowed=True,
        regime_transition_pending=False,
        regime_confirmed_completed_bars=2,
        _regime_adjustments={"completed_bar_timestamp": stamp},
    )
    # The common floor still rejects insufficient or adverse option flow,
    # regardless of the background label.
    weak = {
        **ctx,
        "range_orderflow_confirmation": {
            **ctx["range_orderflow_confirmation"],
            "ofi_3s_normalized": 0.09,
        },
    }
    assert strategy._evaluate_signal(OPTION, weak, 100.0) is None
    assert strategy.last_no_vote_reason == "range_independent_option_flow_unconfirmed"
    signal = strategy._evaluate_signal(OPTION, ctx, 100.0)
    assert signal is not None, strategy.last_no_vote_reason
    assert signal.metadata["range_native_context_only"] is True
    assert verified_range_vwap_reversal(
        signal.metadata, strategy=signal.strategy_name, side="CE"
    )
    assert not verified_range_vwap_reversal(
        {
            **signal.metadata,
            "range_structure": {
                **signal.metadata["range_structure"],
                "local_range_breakout": True,
            },
        },
        strategy=signal.strategy_name,
        side="CE",
    )


@pytest.mark.parametrize("regime", ["UNKNOWN", "RANGE", "TREND", "LOW_ACTIVITY"])
def test_native_range_retains_stronger_flow_for_actual_countertrend(
    monkeypatch, regime
):
    for key, val in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ALLOW_REAL_BROKER": "true",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "BROKER_SIMULATION": "false",
        "REPLAY_ISOLATED_PROCESS": "false",
        "ENABLE_RANGE_VWAP_LIVE": "true",
        "REGIME_CONTEXT_ONLY_LIVE": "true",
        "REGIME_FUTURES_LED_ENABLED": "true",
        "REGIME_FUTURES_STRUCTURE_V3_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, val)
    original = range_module.assess_range_vwap_reclaim

    def opposing(*args, **kwargs):
        return {**original(*args, **kwargs), "broader_60bar_trend_side": "PE"}

    monkeypatch.setattr(range_module, "assess_range_vwap_reclaim", opposing)
    strategy = RangeVWAPReclaimStrategy(
        RangeVWAPReclaimStrategyConfig(), History(bars())
    )
    monkeypatch.setattr(strategy, "_load_persistent_guard", lambda _at: True)
    stamp = datetime.fromisoformat(bars()[-1]["timestamp"]).timestamp()
    ctx = indicators(
        regime=regime,
        regime_raw=regime,
        regime_stable=regime,
        regime_context_only=True,
        regime_gate_allowed=True,
        regime_transition_pending=False,
        regime_confirmed_completed_bars=2,
        ofi_3s_normalized=0.15,
        _regime_adjustments={
            "completed_bar_timestamp": stamp,
            "broader_60bar_directional_efficiency": 0.8,
            "broader_60bar_displacement_bps": -10.0,
            "atr_bps": 1.0,
        },
    )
    assert strategy._evaluate_signal(OPTION, ctx, 100.0) is None
    assert (
        strategy.last_no_vote_reason
        == "range_counter_broad_trend_option_flow_insufficient"
    )
