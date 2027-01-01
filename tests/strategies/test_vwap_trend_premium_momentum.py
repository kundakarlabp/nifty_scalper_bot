"""Check LIVE and isolated VWAP trend, completed volume and executable quote proof."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy


@pytest.fixture(autouse=True)
def _baseline_vwap_research_profile(monkeypatch):
    """Older momentum/retest fixtures stay isolated from the default-on gate."""
    from nifty_scalper_bot.config.entry_policy import resolve_entry_policy

    # Load the settings singleton before tests set mode flags. Its first
    # environment normalization must not overwrite the broker-isolation fixture.
    resolve_entry_policy()
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")
    monkeypatch.setenv("VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY", "false")
    monkeypatch.setenv("VWAP_LOCAL_ANCHOR_REPLAY", "false")


def _evaluate(
    monkeypatch,
    *,
    side="CE",
    enabled=True,
    retest=False,
    execution_mode="LIVE",
    cached_thesis_anchor=None,
    **updates,
):
    monkeypatch.setenv("EXECUTION_MODE", execution_mode)
    monkeypatch.setenv("VWAP_TREND_MOMENTUM_ENABLED", "true" if enabled else "false")
    monkeypatch.setenv("VWAP_TREND_MOMENTUM_OPTION_RVOL_MIN", "1.5")
    monkeypatch.setenv("VWAP_TREND_REQUIRE_RETEST", "true" if retest else "false")
    indicators = {
        "vwap": 100.0,
        "session_vwap": 100.0,
        "atr": 5.0,
        "open": 100.0,
        "high": 104.0,
        "low": 98.0,
        "close": 103.0,
        "volume": 1800.0,
        "avg_volume": 900.0,
        "spread_pct": 0.3,
        "bid": 102.95,
        "ask": 103.05,
        "data_age_seconds": 0.1,
        "direction_bias": side,
        "underlying_direction_bias": side,
        "underlying_direction_confidence": 0.95,
        "context_age_seconds": 1.0,
        "latest_bar_ts": "2026-09-10T10:00:00+05:30",
        "regime": "TREND",
        "futures_vwap_slope": 0.01 if side == "CE" else -0.01,
        "futures_volume_ratio": 1.2,
        "is_complete": True,
        "is_provisional": False,
    }
    indicators.update(updates)

    class _CompletedBarEngine:
        def get_history(self, _symbol, count=None, *, field="close"):
            assert field == "bars"
            assert count in (None, 1, 21)
            current_ts = datetime.fromisoformat(indicators["latest_bar_ts"])
            prior = [
                {
                    "timestamp": current_ts
                    - timedelta(
                        minutes=(
                            (2 if i == 3 and indicators.get("duplicate_minute") else i)
                            + indicators.get("prior_gap_minutes", 1)
                            - 1
                        )
                    ),
                    "open": indicators.get("prior_open", 100.0),
                    "high": indicators.get("prior_high", 103.0),
                    "low": indicators.get("prior_low", 98.0),
                    "close": indicators.get("prior_close", 101.0),
                    "volume": v,
                    "synthetic": indicators.get("prior_synthetic", False),
                    "is_complete": True,
                    "is_provisional": False,
                }
                for i, v in enumerate(
                    reversed(indicators.get("prior_volumes", [900.0] * 10)),
                    start=1,
                )
            ]
            if prior:
                prior[0].update(indicators.get("immediate_prior_overrides", {}))
            bars = list(reversed(prior)) + [
                {
                    "timestamp": indicators.get(
                        "history_timestamp", indicators["latest_bar_ts"]
                    ),
                    "open": indicators["open"],
                    "high": indicators.get("history_high", indicators["high"]),
                    "low": indicators.get("history_low", indicators["low"]),
                    "close": indicators["close"],
                    "volume": indicators.get("history_volume", indicators["volume"]),
                    "synthetic": indicators.get("history_synthetic", False),
                    "is_complete": indicators.get("is_complete", True),
                    "is_provisional": indicators.get("is_provisional", False),
                }
            ]
            return bars[-count:] if count is not None else bars

        def get_session_vwap_at(self, _symbol, timestamp):
            current = datetime.fromisoformat(indicators["latest_bar_ts"])
            minute_age = int((current - timestamp).total_seconds() / 60)
            if minute_age == 1:
                return indicators.get("prior_session_vwap", 100.0)
            return indicators.get("earlier_session_vwap", {}).get(minute_age)

    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _CompletedBarEngine())
    symbol = f"NFO:NIFTY2691523400{side}"
    if cached_thesis_anchor is not None:
        session = datetime.fromisoformat(indicators["latest_bar_ts"]).date().isoformat()
        strategy._thesis_anchor_by_scope[(symbol, session)] = cached_thesis_anchor
    signal = strategy._evaluate_signal(
        symbol,
        indicators,
        indicators.get("current_price", 103.0),
    )
    return strategy, signal


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_trending_underlying_and_confirmed_premium_generate_candidate(
    monkeypatch, side
):
    _, signal = _evaluate(monkeypatch, side=side)

    assert signal is not None
    assert signal.metadata["contract_side"] == side
    assert signal.metadata["trend_momentum_enabled"] is True
    assert signal.metadata["trend_momentum_regime"] == "TREND"
    assert signal.metadata["trend_momentum_premium_confirmed"] is True
    assert signal.metadata["option_volume_ratio"] == 2.0
    assert signal.metadata["trend_momentum_volume_baseline_bars"] == 10
    assert signal.metadata["vwap_reference_source"] == "session_vwap"
    assert signal.metadata["trend_momentum_completed_option_rvol"] == 2.0
    assert signal.metadata["trend_momentum_close_location"] > 0.8
    assert signal.metadata["trend_momentum_underlying_quality_confirmed"] is True
    assert signal.metadata["setup_pass"] is True


@pytest.mark.parametrize("regime", ["RANGE", "VOLATILE", "EVENT", "UNKNOWN", None])
def test_unfavourable_or_missing_regime_is_rejected(monkeypatch, regime):
    strategy, signal = _evaluate(monkeypatch, regime=regime)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_regime_not_trend"


def test_generic_direction_does_not_replace_underlying_confirmation(monkeypatch):
    strategy, signal = _evaluate(
        monkeypatch, underlying_direction_bias=None, direction_bias="CE"
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_underlying_not_confirmed"


def test_futures_volume_alone_cannot_confirm_option_premium(monkeypatch):
    strategy, signal = _evaluate(
        monkeypatch, volume=450.0, avg_volume=900.0, futures_volume_ratio=2.0
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_option_volume_not_confirmed"


def test_weak_option_candle_does_not_confirm_momentum(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, open=102.8, close=103.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_premium_not_confirmed"


@pytest.mark.parametrize(
    "updates",
    [
        {"is_complete": False},
        {"is_provisional": True},
    ],
)
def test_explicitly_unfinished_option_candle_is_rejected(monkeypatch, updates):
    strategy, signal = _evaluate(monkeypatch, **updates)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_bar_unconfirmed"


def test_research_mode_disabled_preserves_legacy_vwap_candidacy(monkeypatch):
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        regime="RANGE",
        volume=450.0,
        futures_volume_ratio=2.0,
        open=102.8,
        close=103.0,
    )

    assert signal is not None
    assert signal.metadata["trend_momentum_enabled"] is False


def test_stale_or_mismatched_premium_bar_cannot_confirm_entry(monkeypatch):
    strategy, signal = _evaluate(
        monkeypatch, history_timestamp="2026-09-10T09:59:00+05:30"
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_bar_unconfirmed"


@pytest.mark.parametrize(
    "updates",
    [
        {"underlying_direction_confidence": 0.4},
        {"context_age_seconds": 10.0},
    ],
)
def test_low_quality_underlying_context_rejected(monkeypatch, updates):
    strategy, signal = _evaluate(monkeypatch, **updates)

    assert signal is None
    assert (
        strategy.last_no_vote_reason == "trend_momentum_underlying_quality_unconfirmed"
    )


@pytest.mark.parametrize("confidence", [0.0, None, True, float("inf"), 1.1])
def test_invalid_canonical_confidence_cannot_inherit_component_confidence(
    monkeypatch, confidence
):
    strategy, signal = _evaluate(
        monkeypatch,
        underlying_direction_confidence=confidence,
        spot_context={"underlying_direction_confidence": 0.95},
        futures_context={"underlying_direction_confidence": 0.95},
    )

    assert signal is None
    assert (
        strategy.last_no_vote_reason == "trend_momentum_underlying_quality_unconfirmed"
    )


def test_upper_wick_reversal_not_mistaken_for_confirmed_entry(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, high=118.0, history_high=118.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_weak_close"


def test_completed_premium_volume_overrules_mismatched_snapshot(monkeypatch):
    from nifty_scalper_bot.strategies.elite_strategies import vwap_pro

    samples = []

    def capture(_logger, key, message, *args, **kwargs):
        if message.startswith("VWAP_OPTION_RVOL_REJECTED "):
            samples.append((key, message % args, kwargs["interval_sec"]))

    monkeypatch.setattr(vwap_pro, "log_throttled", capture)
    strategy, signal = _evaluate(
        monkeypatch, history_volume=400.0, avg_volume=200.0, prior_volumes=[800.0] * 10
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_option_volume_not_confirmed"
    assert len(samples) == 1
    key, message, interval = samples[0]
    assert key == "vwap_option_rvol_rejected:NFO:NIFTY2691523400CE"
    assert interval == 60.0
    assert "bar_ts=" in message
    assert "completed_volume=400.0 prior_mean=800.0 prior_bars=10" in message
    assert "completed_rvol=0.5 required_rvol=1.5" in message


def test_invalid_completed_bar_geometry_never_authorizes_entry(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, history_high=101.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_bar_unconfirmed"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    "changes",
    [
        {"history_high": 105.0},
        {"history_low": 97.0},
        {"history_volume": 0.0},
    ],
)
def test_momentum_requires_one_traded_completed_candle(monkeypatch, side, changes):
    strategy, signal = _evaluate(monkeypatch, side=side, **changes)
    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_bar_unconfirmed"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_strict_continuation_rejects_mixed_candle_low(monkeypatch, side):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        low=100.0,
        history_low=99.0,
        prior_high=102.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_finalized_bar_proof_rejects_zero_observed_volume(monkeypatch, side):
    monkeypatch.setenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "true")
    strategy, signal = _evaluate(
        monkeypatch, side=side, enabled=False, history_volume=0.0
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"


def test_opt_in_refuses_rolling_vwap_without_session_reference(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, session_vwap=None)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_session_vwap_unavailable"


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_invalid_session_reference_never_authorizes_candidate(monkeypatch, invalid):
    strategy, signal = _evaluate(monkeypatch, session_vwap=invalid)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_session_vwap_unavailable"


def test_legacy_mode_keeps_rolling_fallback(monkeypatch):
    _, signal = _evaluate(monkeypatch, enabled=False, session_vwap=None)

    assert signal is not None
    assert signal.metadata["vwap_reference_source"] == "rolling_vwap"


def test_volume_compared_with_prior_completed_bars_not_current_average(monkeypatch):
    _, signal = _evaluate(monkeypatch, avg_volume=3000.0)

    assert signal is not None
    assert signal.metadata["trend_momentum_completed_option_rvol"] == 2.0


def test_insufficient_independent_option_volume_history_is_rejected(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, prior_volumes=[900.0] * 3)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_volume_history_insufficient"


def test_retest_mode_requires_prior_reclaim_and_current_hold(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, low=100.0, retest=True)

    assert signal is not None
    assert signal.metadata["trend_momentum_retest_confirmed"] is True


@pytest.mark.parametrize("prior_volume", [0.0, -1.0, float("nan"), float("inf")])
def test_retest_rejects_untraded_prior_reclaim_without_losing_momentum(
    monkeypatch, prior_volume
):
    """Untraded or invalid prior-volume bars cannot establish a VWAP reclaim."""
    prior_volumes = [900.0] * 9 + [prior_volume]
    strategy, signal = _evaluate(
        monkeypatch,
        retest=True,
        low=100.0,
        prior_volumes=prior_volumes,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_prior_bar_no_trades"

    # Preserve the independent immediate-momentum research arm.
    _, immediate_signal = _evaluate(
        monkeypatch,
        retest=False,
        low=100.0,
        prior_volumes=prior_volumes,
    )
    assert immediate_signal is not None


def test_retest_mode_rejects_unheld_vwap(monkeypatch):
    strategy, signal = _evaluate(monkeypatch, low=98.0, retest=True)

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_retest_unconfirmed"


def test_retest_mode_rejects_stale_previous_candle(monkeypatch):
    strategy, signal = _evaluate(
        monkeypatch, low=100.0, prior_gap_minutes=2, retest=True
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_retest_unconfirmed"


def test_nonfinite_futures_slope_cannot_confirm_vwap_entry(monkeypatch) -> None:
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        regime="RANGE",
        volume=450.0,
        futures_volume_ratio=2.0,
        futures_vwap_slope=float("inf"),
        open=102.8,
        close=103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


def test_nonfinite_spread_cannot_masquerade_as_tradable_quote(monkeypatch) -> None:
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        regime="RANGE",
        volume=450.0,
        futures_volume_ratio=2.0,
        spread_pct=float("nan"),
        open=102.8,
        close=103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "invalid_option_market_data"


def test_nonfinite_futures_volume_cannot_confirm_thin_option(monkeypatch) -> None:
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        regime="RANGE",
        volume=450.0,
        futures_volume_ratio=float("inf"),
        open=102.8,
        close=103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "volume_confirmation_missing"


def test_finalized_signal_bar_gate_is_opt_in_and_preserves_default(monkeypatch):
    monkeypatch.delenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", raising=False)
    baseline_strategy, baseline = _evaluate(
        monkeypatch, enabled=False, is_complete=False
    )
    assert baseline is not None

    monkeypatch.setenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "true")
    gated_strategy, gated = _evaluate(monkeypatch, enabled=False, is_complete=False)
    assert gated is None
    assert gated_strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_finalized_signal_bar_gate_accepts_completed_premium_event(monkeypatch, side):
    monkeypatch.setenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "true")
    strategy, signal = _evaluate(monkeypatch, side=side, enabled=False)
    assert signal is not None
    assert signal.metadata["vwap_finalized_bar_required"] is True
    assert signal.metadata["vwap_finalized_bar_confirmed"] is True


def test_finalized_signal_bar_gate_rejects_mismatched_ohlc(monkeypatch):
    monkeypatch.setenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "true")
    strategy, signal = _evaluate(monkeypatch, enabled=False, history_high=99.0)
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"


def test_retest_compares_prior_candle_to_prior_asof_vwap(monkeypatch):
    """A prior candle below its own VWAP cannot be rescued by later VWAP drift."""
    strategy, signal = _evaluate(
        monkeypatch, retest=True, low=100.0, prior_session_vwap=102.0
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_retest_unconfirmed"


def test_retest_fails_closed_without_timestamp_aligned_prior_vwap(monkeypatch):
    strategy, signal = _evaluate(
        monkeypatch, retest=True, low=100.0, prior_session_vwap=None
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_prior_vwap_unavailable"


def test_retest_preserves_genuine_prior_reclaim_when_prior_vwap_available(
    monkeypatch,
):
    _, signal = _evaluate(monkeypatch, retest=True, low=100.0, prior_session_vwap=100.0)
    assert signal is not None
    assert signal.metadata["trend_momentum_retest_confirmed"] is True
    assert signal.metadata["trend_momentum_prior_session_vwap"] == 100.0


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_research_neutral_futures_slope_requires_explicit_shadow_opt_in(
    monkeypatch, side
):
    near_neutral_same_side = 0.0001 if side == "CE" else -0.0001
    _, baseline = _evaluate(
        monkeypatch,
        side=side,
        execution_mode="SHADOW",
        futures_vwap_slope=near_neutral_same_side,
    )
    assert baseline is None

    monkeypatch.setenv("VWAP_RESEARCH_NEUTRAL_FUTURES_SLOPE", "true")
    strategy, admitted = _evaluate(
        monkeypatch,
        side=side,
        execution_mode="SHADOW",
        futures_vwap_slope=near_neutral_same_side,
    )
    assert admitted is not None
    assert admitted.metadata["research_neutral_slope_admitted"] is True
    assert admitted.metadata["futures_slope_alignment"] is False
    assert admitted.metadata["trend_momentum_completed_option_rvol"] >= 1.5
    assert admitted.metadata["setup_pass"] is True

    # The original SHADOW flag must never override an explicit LIVE kill switch.
    monkeypatch.setenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", "false")
    live_strategy, live = _evaluate(
        monkeypatch,
        side=side,
        execution_mode="LIVE",
        futures_vwap_slope=near_neutral_same_side,
    )
    assert live is None
    assert live_strategy.last_no_vote_reason == "futures_slope_not_aligned"


@pytest.mark.parametrize(
    "side, updates, expected_reason",
    [
        ("CE", {"futures_vwap_slope": -0.0001}, "futures_slope_not_aligned"),
        ("PE", {"futures_vwap_slope": 0.0001}, "futures_slope_not_aligned"),
        ("CE", {"futures_vwap_slope": None}, "futures_slope_not_aligned"),
        ("CE", {"futures_vwap_slope": float("inf")}, "futures_slope_not_aligned"),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "futures_volume_ratio": 0.4},
            "futures_slope_not_aligned",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "underlying_direction_confidence": 0.4},
            "trend_momentum_underlying_quality_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "context_age_seconds": 10.0},
            "trend_momentum_underlying_quality_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "regime": "RANGE"},
            "trend_momentum_regime_not_trend",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "volume": 0.0},
            "option_candle_no_trades",
        ),
        (
            "CE",
            {
                "futures_vwap_slope": 0.0001,
                "history_timestamp": "2026-09-10T09:59:00+05:30",
            },
            "trend_momentum_bar_unconfirmed",
        ),
    ],
)
def test_research_neutral_slope_does_not_override_quality_guards(
    monkeypatch, side, updates, expected_reason
):
    monkeypatch.setenv("VWAP_RESEARCH_NEUTRAL_FUTURES_SLOPE", "true")
    strategy, admitted = _evaluate(
        monkeypatch, side=side, execution_mode="SHADOW", **updates
    )
    assert admitted is None
    assert strategy.last_no_vote_reason == expected_reason


def test_research_neutral_slope_needs_completed_option_momentum(monkeypatch):
    monkeypatch.setenv("VWAP_RESEARCH_NEUTRAL_FUTURES_SLOPE", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        execution_mode="SHADOW",
        enabled=False,
        futures_vwap_slope=0.0001,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


_ISOLATED_REPLAY_FLAGS = {
    "REPLAY_ISOLATED_PROCESS": "true",
    "BROKER_SIMULATION": "true",
    "ALLOW_NETWORK": "false",
    "ALLOW_REAL_BROKER": "false",
    "ENABLE_LIVE": "false",
    "ENABLE_LIVE_TRADING": "false",
    "ORDERS__ENABLE_LIVE": "false",
}


@pytest.fixture(params=["LIVE", "LIVE_SIMULATION"])
def live_entry_policy_mode(request, monkeypatch):
    if request.param == "LIVE_SIMULATION":
        for name, value in _ISOLATED_REPLAY_FLAGS.items():
            monkeypatch.setenv(name, value)
    return request.param


@pytest.mark.parametrize("missing_flag", _ISOLATED_REPLAY_FLAGS)
def test_unisolated_simulation_does_not_get_live_neutral_slope(
    monkeypatch, missing_flag
):
    for name, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(missing_flag)
    monkeypatch.delenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", raising=False)
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="LIVE_SIMULATION",
        futures_vwap_slope=0.0001,
        current_price=104.1,
        bid=104.0,
        ask=104.2,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


def test_live_entry_policy_rejects_stale_premium_in_replay(
    monkeypatch, live_entry_policy_mode
):
    strategy, signal = _evaluate(
        monkeypatch, execution_mode=live_entry_policy_mode, data_age_seconds=46.0
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "stale_or_invalid_data"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_neutral_slope_enables_quality_proven_entry_by_default(
    monkeypatch, side, live_entry_policy_mode
):
    monkeypatch.delenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", raising=False)
    near_neutral = 0.0001 if side == "CE" else -0.0001
    _, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        futures_vwap_slope=near_neutral,
        current_price=104.1,
        bid=104.0,
        ask=104.2,
    )
    assert signal is not None
    assert signal.metadata["live_neutral_slope_enabled"] is True
    assert signal.metadata["live_neutral_slope_admitted"] is True
    assert signal.metadata["research_neutral_slope_admitted"] is False
    assert signal.metadata["vwap_finalized_bar_confirmed"] is True
    assert signal.metadata["vwap_neutral_slope_premium_proof_required"] is True
    assert signal.metadata["trend_momentum_completed_option_rvol"] >= 1.5
    assert signal.metadata["futures_slope_alignment"] is False
    assert "live_neutral_futures_slope" in signal.metadata["setup_reasons"]
    assert signal.metadata["vwap_structural_invalidation"] is True
    assert signal.stop_loss == pytest.approx(97.95)
    assert signal.metadata["bracket_anchor_mode"] == "absolute_level"


def test_live_neutral_slope_rejects_unconfirmed_breakout_bid(
    monkeypatch, live_entry_policy_mode
):
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        futures_vwap_slope=0.0001,
        current_price=104.1,
        bid=103.9,
        ask=104.2,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "neutral_slope_breakout_bid_unconfirmed"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_neutral_slope_rolls_back_with_one_switch(
    monkeypatch, side, live_entry_policy_mode
):
    monkeypatch.setenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", "false")
    near_neutral = 0.0001 if side == "CE" else -0.0001
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        futures_vwap_slope=near_neutral,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


@pytest.mark.parametrize(
    "side, updates, reason",
    [
        ("CE", {"futures_vwap_slope": -0.0001}, "futures_slope_not_aligned"),
        ("PE", {"futures_vwap_slope": 0.0001}, "futures_slope_not_aligned"),
        ("CE", {"futures_vwap_slope": None}, "futures_slope_not_aligned"),
        ("CE", {"futures_vwap_slope": float("nan")}, "futures_slope_not_aligned"),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "regime": "RANGE"},
            "trend_momentum_regime_not_trend",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "underlying_direction_bias": "PE"},
            "underlying_direction_conflict",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "underlying_direction_confidence": 0.5},
            "trend_momentum_underlying_quality_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "context_age_seconds": 8.0},
            "trend_momentum_underlying_quality_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "history_volume": 300.0},
            "trend_momentum_option_volume_not_confirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "futures_volume_ratio": 0.5},
            "futures_slope_not_aligned",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "history_high": 101.0},
            "trend_momentum_bar_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "is_complete": False},
            "trend_momentum_bar_unconfirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "open": 102.8},
            "trend_momentum_premium_not_confirmed",
        ),
        (
            "CE",
            {"futures_vwap_slope": 0.0001, "session_vwap": None},
            "trend_momentum_session_vwap_unavailable",
        ),
    ],
)
def test_live_neutral_slope_preserves_structural_guards(
    monkeypatch, side, updates, reason, live_entry_policy_mode
):
    monkeypatch.delenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", raising=False)
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        **updates,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == reason


def test_live_strong_slope_baseline_is_not_tightened(monkeypatch):
    monkeypatch.delenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", raising=False)
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="LIVE",
        futures_vwap_slope=0.01,
        is_complete=False,
        regime="RANGE",
    )
    assert signal is not None
    assert signal.metadata["live_neutral_slope_admitted"] is False
    assert signal.metadata["vwap_neutral_slope_premium_proof_required"] is False


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_opt_in_trend_retest_extension_requires_completed_pullback_rebreak(
    monkeypatch, side
):
    inputs = dict(
        enabled=False,
        side=side,
        atr=1.2,
        open=102.0,
        high=105.0,
        low=101.0,
        close=104.0,
        current_price=104.0,
        bid=104.0,
        ask=104.1,
        prior_open=102.0,
        prior_close=101.0,
    )
    monkeypatch.setenv("VWAP_TREND_RETEST_EXTENSION_ENABLED", "false")
    baseline_strategy, baseline = _evaluate(monkeypatch, **inputs)
    assert baseline is None
    assert baseline_strategy.last_no_vote_reason == "distance_outside_band"

    monkeypatch.setenv("VWAP_TREND_RETEST_EXTENSION_ENABLED", "true")
    extension_strategy, extension = _evaluate(monkeypatch, **inputs)
    assert extension is not None
    assert extension.metadata["setup_type"] == "vwap_trend_pullback_retest"
    assert extension.metadata["vwap_trend_retest_extension_admitted"] is True
    assert extension.metadata["vwap_distance_atr"] > 3.0
    assert extension.metadata["requires_runner_execution_validation"] is True
    assert extension.metadata["trend_alignment"] is True


@pytest.mark.parametrize(
    "updates, expected",
    [
        (
            {"prior_open": 100.0, "prior_close": 101.0},
            "trend_retest_structure_unconfirmed",
        ),
        ({"prior_gap_minutes": 2}, "trend_retest_structure_unconfirmed"),
        ({"prior_volumes": [900.0] * 9 + [0.0]}, "trend_retest_structure_unconfirmed"),
        ({"low": 102.0}, "trend_momentum_weak_close"),
        ({"bid": None}, "trend_retest_breakout_bid_unconfirmed"),
        ({"bid": 102.9}, "trend_retest_breakout_bid_unconfirmed"),
        ({"ask": 104.0}, "trend_retest_breakout_bid_unconfirmed"),
        ({"ask": 104.3}, "trend_retest_ask_outside_band"),
        (
            {"prior_high": 102.6, "ask": 104.15},
            "trend_retest_ask_outside_band",
        ),
        ({"history_high": 101.0}, "trend_momentum_bar_unconfirmed"),
        ({"underlying_direction_bias": "PE"}, "underlying_direction_conflict"),
        ({"context_age_seconds": 10.0}, "distance_outside_band"),
        ({"regime": "RANGE"}, "trend_momentum_regime_not_trend"),
        ({"futures_vwap_slope": -0.01}, "futures_slope_not_aligned"),
    ],
)
def test_trend_retest_extension_fails_closed_on_missing_structural_quality(
    monkeypatch, updates, expected
):
    monkeypatch.setenv("VWAP_TREND_RETEST_EXTENSION_ENABLED", "true")
    inputs = dict(
        enabled=False,
        atr=1.2,
        open=102.0,
        high=105.0,
        low=101.0,
        close=104.0,
        current_price=104.0,
        bid=104.0,
        ask=104.1,
        prior_open=102.0,
        prior_close=101.0,
    )
    inputs.update(updates)
    strategy, signal = _evaluate(monkeypatch, **inputs)
    assert signal is None
    assert strategy.last_no_vote_reason == expected


@pytest.mark.parametrize(
    ("configured_floor", "admitted"),
    [("0.90", False), ("0.80", True)],
)
def test_vwap_confidence_floor_counterfactual_is_only_a_unit_fixture(
    monkeypatch, configured_floor, admitted
):
    """Compare one unchanged completed bar; do not claim economic replay."""
    monkeypatch.setenv("VWAP_EARLY_TREND_MIN_CONTEXT_CONF", configured_floor)
    strategy, signal = _evaluate(monkeypatch, underlying_direction_confidence=0.80)
    assert strategy._early_trend_min_context_conf == float(configured_floor)
    assert (signal is not None) is admitted
    if not admitted:
        assert (
            strategy.last_no_vote_reason
            == "trend_momentum_underlying_quality_unconfirmed"
        )
    else:
        assert signal.metadata["trend_momentum_underlying_quality_confirmed"]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"context_age_seconds": 3.0}, "trend_momentum_underlying_quality_unconfirmed"),
        ({"regime": "RANGE"}, "trend_momentum_regime_not_trend"),
        ({"is_complete": False}, "trend_momentum_bar_unconfirmed"),
    ],
)
def test_research_080_floor_still_requires_fresh_trend_and_final_bar(
    monkeypatch, changes, reason
):
    """An alternate confidence floor cannot replace independent proof."""
    monkeypatch.setenv("VWAP_EARLY_TREND_MIN_CONTEXT_CONF", "0.80")
    strategy, signal = _evaluate(
        monkeypatch, underlying_direction_confidence=0.80, **changes
    )
    assert signal is None
    assert strategy.last_no_vote_reason == reason


@pytest.mark.parametrize(
    ("confidence", "eligible"),
    [(0.79, False), (0.80, True), (0.85, True)],
)
def test_default_080_confidence_floor_accepts_080_but_not_weaker_context(
    monkeypatch, confidence, eligible
):
    """Exact live default boundary; do not replace independent quality checks."""
    monkeypatch.delenv("VWAP_EARLY_TREND_MIN_CONTEXT_CONF", raising=False)
    strategy, signal = _evaluate(
        monkeypatch, underlying_direction_confidence=confidence
    )
    assert strategy._early_trend_min_context_conf == 0.80
    assert (signal is not None) is eligible
    if not eligible:
        assert (
            strategy.last_no_vote_reason
            == "trend_momentum_underlying_quality_unconfirmed"
        )


def test_strict_continuation_retest_rebreak_is_eligible(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=102.0,
    )
    assert signal is not None
    assert signal.metadata["setup_type"] == "vwap_continuation"
    assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert signal.metadata["vwap_finalized_bar_required"] is True


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("mode", ["LIVE_SIMULATION", "LIVE"])
def test_directional_volatile_requires_executable_retest(monkeypatch, side, mode):
    for name, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(name, value)
    for name in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
        monkeypatch.setenv(name, "false")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    kwargs = {
        "side": side,
        "enabled": False,
        "execution_mode": "LIVE_SIMULATION",
        "regime": "VOLATILE",
        "regime_stable": "VOLATILE",
        "regime_raw": "VOLATILE",
        "regime_gate_allowed": True,
        "regime_transition_pending": False,
        "regime_evidence_status": "manager_allowed",
        "context_fresh": True,
        "direction_transition": False,
        "direction_resolution_reason": "spot_futures_agree",
        "underlying_direction_state": (
            "CONFIRMED_BULL" if side == "CE" else "CONFIRMED_BEAR"
        ),
        "low": 100.0,
        "prior_high": 102.0,
        "bid": 102.9,
        "ask": 103.1,
        "data_age_seconds": 0.1,
    }
    monkeypatch.setenv("VWAP_DIRECTIONAL_VOLATILE_REPLAY", "false")
    strategy, baseline = _evaluate(monkeypatch, **kwargs)
    assert baseline is None
    assert strategy.last_no_vote_reason == "vwap_quality_regime_not_trend"

    if mode == "LIVE":
        monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "false")
        monkeypatch.setenv("BROKER_SIMULATION", "false")
        monkeypatch.setenv("ENABLE_LIVE", "true")
        kwargs["execution_mode"] = mode
    else:
        monkeypatch.setenv("VWAP_DIRECTIONAL_VOLATILE_REPLAY", "true")
    _, candidate = _evaluate(monkeypatch, **kwargs)
    assert candidate is not None
    assert candidate.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert candidate.metadata["trend_momentum_regime"] == "VOLATILE"
    assert candidate.metadata["vwap_directional_volatile"] is True

    # 14 Dec 2026 13:01 IST. The regime was eligible but the futures
    # slope was only 0.0997 bps in the direction of the trade.
    weak = 0.0009967617235040471 * (1 if side == "CE" else -1)
    strategy, rejected = _evaluate(monkeypatch, **kwargs, futures_vwap_slope=weak)
    assert rejected is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"

    for changes in (
        {"bid": None},
        {"bid": 102.0, "ask": 102.1},
        {"bid": 103.1},
        {"bid": 110.0, "ask": 110.1},
        {"ask": float("nan")},
        {"data_age_seconds": None},
        {"data_age_seconds": 30.0},
        {"prior_synthetic": True},
        {"history_synthetic": True},
        {"duplicate_minute": True},
        {"tradable_quote": False},
        {"quote_depth_valid": False},
        {"history_volume": 400.0},
        {"prior_low": 100.5, "prior_open": 101.0},
        {"prior_gap_minutes": 2},
        {"prior_high": 105.0},
        {"is_complete": False},
        {"regime_stable": "UNKNOWN"},
        {"context_age_seconds": 3.0},
        {"underlying_direction_confidence": 0.79},
        {"direction_resolution_reason": "single_fresh_underlying_source"},
        {"futures_vwap_slope": 0.0},
        {"direction_transition": True},
        {"regime_gate_allowed": False},
        {"regime_raw": "UNKNOWN"},
        {"direction_resolution_reason": "fresh_spot_futures_disagreement"},
    ):
        _, rejected = _evaluate(monkeypatch, **{**kwargs, **changes})
        assert rejected is None

    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")
    _, rejected = _evaluate(monkeypatch, **kwargs)
    assert rejected is None


def test_strict_continuation_rejects_no_breakout(monkeypatch):
    import nifty_scalper_bot.strategies.elite_strategies.vwap_pro as vwap_module

    observed = []

    def capture(_logger, _key, message, *args, **kwargs):
        if kwargs.get("extra", {}).get("event") == "VWAP_CONTINUATION_PROOF_REJECTED":
            observed.append((message % args, kwargs["extra"]))

    monkeypatch.setattr(vwap_module, "log_throttled", capture)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=105.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_continuation_quality_unconfirmed"
    assert len(observed) == 1
    message, diagnostic = observed[0]
    assert diagnostic["close"] <= diagnostic["prior_high"]
    assert diagnostic["price_structure"] is False
    assert diagnostic["breakout_structure"] is False
    assert diagnostic["fresh_breakout"] is False
    assert "close=" in message and "prior_high=" in message
    assert diagnostic["first_failure"] == "prior_high_not_broken"
    assert "bid=" in message and "ask=" in message


def test_strict_continuation_rejects_range_regime(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        regime="RANGE",
        low=100.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_quality_regime_not_trend"


def test_strict_continuation_requires_finalized_candle(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        is_complete=False,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_signal_bar_unconfirmed"


@pytest.mark.parametrize(
    ("anchor", "prior_high", "expected"),
    [
        ("2026-09-10T09:57:00+05:30", 102.0, None),
        ("2026-09-10T09:56:00+05:30", 102.0, "vwap_continuation_thesis_expired"),
        ("2026-09-10T09:55:00+05:30", 102.0, "vwap_continuation_thesis_expired"),
        ("2026-09-10T09:55:00+05:30", 105.0, "vwap_continuation_quality_unconfirmed"),
        ("2026-09-10T10:01:00+05:30", 102.0, "vwap_thesis_observation_out_of_order"),
    ],
)
def test_strict_continuation_isolates_expired_thesis(
    monkeypatch, anchor, prior_high, expected
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: anchor,
    )
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=prior_high,
    )
    if expected is None:
        assert signal is not None
        assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == expected


def test_strict_continuation_rejects_untraded_prior_retest(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    prior_volumes = [900.0] * 9 + [0.0]
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=102.0,
        prior_volumes=prior_volumes,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_continuation_quality_unconfirmed"


def test_strict_continuation_is_default_on(monkeypatch):
    monkeypatch.delenv("VWAP_STRICT_CONTINUATION_ENABLED", raising=False)
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=105.0,
    )
    assert signal is None
    assert strategy._strict_continuation_enabled is True
    assert strategy.last_no_vote_reason == "vwap_continuation_quality_unconfirmed"


def test_strict_continuation_explicit_rollback_retains_legacy_candidate(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
        prior_high=105.0,
    )
    assert signal is not None
    assert signal.metadata["vwap_strict_continuation_enabled"] is False


def test_strict_continuation_does_not_restrict_vwap_reclaim(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        is_complete=False,
    )
    assert signal is not None
    assert signal.metadata["setup_type"] == "vwap_reclaim_momentum"
    assert signal.metadata["vwap_finalized_bar_required"] is False


@pytest.mark.parametrize("execution_mode", ["SHADOW", "LIVE_SIMULATION"])
def test_retest_rebreak_ablation_rejects_momentum_only(monkeypatch, execution_mode):
    """Only the existing confirmation branch changes, not signal economics."""
    if execution_mode == "LIVE_SIMULATION":
        for name, value in _ISOLATED_REPLAY_FLAGS.items():
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.delenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", raising=False)
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:59:00+05:30",
    )
    kwargs = {
        "enabled": False,
        "execution_mode": execution_mode,
        "low": 100.0,
        "prior_open": 101.5,
        "prior_low": 100.5,
        "prior_close": 101.0,
        "prior_high": 102.0,
    }
    _, baseline = _evaluate(monkeypatch, **kwargs)
    assert baseline is not None
    assert baseline.metadata["setup_type"] == "vwap_continuation"
    assert baseline.metadata["vwap_continuation_proof"] == "momentum_breakout"
    assert baseline.metadata["vwap_research_retest_rebreak_only"] is False

    monkeypatch.setenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", "true")
    strategy, filtered = _evaluate(monkeypatch, **kwargs)
    assert filtered is None
    assert strategy.last_no_vote_reason == "vwap_research_retest_rebreak_required"


@pytest.mark.parametrize("execution_mode", ["SHADOW", "LIVE_SIMULATION"])
def test_retest_rebreak_ablation_keeps_confirmed_retest(monkeypatch, execution_mode):
    if execution_mode == "LIVE_SIMULATION":
        for name, value in _ISOLATED_REPLAY_FLAGS.items():
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", "true")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode=execution_mode,
        low=100.0,
        prior_high=102.0,
    )
    assert signal is not None
    assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert signal.metadata["vwap_research_retest_rebreak_only"] is True


@pytest.mark.parametrize("execution_mode", ["LIVE", "PAPER", "LIVE_SIMULATION"])
def test_retest_rebreak_ablation_cannot_change_unisolated_execution(
    monkeypatch, execution_mode
):
    monkeypatch.delenv("REPLAY_ISOLATED_PROCESS", raising=False)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", "true")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:59:00+05:30",
    )
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode=execution_mode,
        low=100.0,
        prior_open=101.5,
        prior_low=100.5,
        prior_close=101.0,
        prior_high=102.0,
    )
    assert signal is not None
    assert signal.metadata["vwap_continuation_proof"] == "momentum_breakout"
    assert signal.metadata["vwap_research_retest_rebreak_only"] is False


def test_retest_rebreak_ablation_fails_closed_without_strict_proof(monkeypatch):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "false")
    monkeypatch.setenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        enabled=False,
        execution_mode="SHADOW",
        low=100.0,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_research_retest_rebreak_required"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_adaptive_continuation_distance_isolated_trial(monkeypatch, side):
    for name, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:59:00+05:30",
    )
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode="LIVE_SIMULATION",
        atr=1.2,
        open=101.0,
        high=103.2,
        low=100.5,
        prior_high=102.0,
        bid=103.2,
        ask=103.3,
    )
    strategy, baseline = _evaluate(monkeypatch, **inputs)
    assert baseline is None
    assert strategy.last_no_vote_reason == "vwap_continuation_quality_unconfirmed"
    monkeypatch.setenv("VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY", "true")
    _, candidate = _evaluate(monkeypatch, **inputs)
    assert candidate is not None
    assert candidate.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert candidate.metadata["vwap_adaptive_continuation_distance_replay"] is True
    for changes in (
        {"bid": 103.1},
        {"ask": 103.7},
        {"bid": None},
        {"prior_high": 103.5},
        {"context_age_seconds": 3.0},
        {"is_complete": False},
        {"execution_mode": "LIVE"},
        {"execution_mode": "PAPER"},
        {"execution_mode": "SHADOW"},
    ):
        _, rejected = _evaluate(monkeypatch, **{**inputs, **changes})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_adaptive_distance_v2_challenges_fraction_only_after_pullback(
    monkeypatch, side
):
    for name, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_MAX_OPTION_DISTANCE_FRACTION", "0.02")
    monkeypatch.setenv("VWAP_MAX_ATR_DISTANCE_MULT", "1.5")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:59:00+05:30",
    )
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode="LIVE_SIMULATION",
        atr=1.2,
        open=101.0,
        high=103.2,
        low=100.5,
        prior_open=102.0,
        prior_high=102.0,
        bid=103.2,
        ask=103.3,
    )
    strategy, baseline = _evaluate(monkeypatch, **inputs)
    assert baseline is None
    assert strategy.last_no_vote_reason == "distance_outside_band"
    monkeypatch.setenv("VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY", "true")
    _, candidate = _evaluate(monkeypatch, **inputs)
    assert candidate is not None
    assert candidate.metadata["vwap_fraction_extension_admitted"] is True
    assert candidate.metadata["allowed_distance_fraction"] == 0.02
    assert candidate.metadata["vwap_continuation_allowed_distance_fraction"] == (
        pytest.approx(0.036)
    )
    for changes in (
        {"prior_open": 100.0},
        {"prior_synthetic": True},
        {"prior_volumes": [2000.0] * 10},
        {"bid": 103.1},
        {"ask": 103.7},
        {"quote_depth_valid": False},
        {"context_age_seconds": 3.0},
        {"is_complete": False},
        {"execution_mode": "LIVE"},
        {"execution_mode": "PAPER"},
        {"execution_mode": "SHADOW"},
    ):
        _, rejected = _evaluate(monkeypatch, **{**inputs, **changes})
        assert rejected is None


def test_verified_completed_future_volume_replaces_zero_tick_counter(monkeypatch):
    future = "NFO:NIFTY26SEPFUT"
    provenance = {
        "source": "completed_futures_1m_bars",
        "ready": True,
        "reason": "verified",
        "baseline_count": 20,
        "ratio": 1.6,
        "bar_timestamp": "2026-09-10T09:59:00+05:30",
    }
    _, signal = _evaluate(
        monkeypatch,
        futures_volume_ratio=0.0,
        futures_completed_bar_volume_ready=True,
        futures_completed_bar_volume_provenance=provenance,
        futures_completed_bar_volume_symbol=future,
        active_futures_symbol=future,
    )
    assert signal is not None
    assert signal.metadata["futures_volume_ratio"] == 1.6
    assert (
        signal.metadata["futures_volume_ratio_source"]
        == "verified_completed_futures_1m"
    )
    assert signal.metadata["futures_quote_counter_ratio"] == 0.0
    assert signal.metadata["volume_confirmation_source"] == "option_and_futures"


@pytest.mark.parametrize(
    ("bar_timestamp", "future_symbol"),
    [
        ("2026-09-10T09:56:00+05:30", "NFO:NIFTY26SEPFUT"),
        ("2026-09-10T10:01:00+05:30", "NFO:NIFTY26SEPFUT"),
        ("2026-09-10T09:59:00+05:30", "NFO:NIFTY26OCTFUT"),
    ],
)
def test_stale_future_or_wrong_contract_cannot_confirm_vwap_volume(
    monkeypatch, bar_timestamp, future_symbol
):
    future = "NFO:NIFTY26SEPFUT"
    _, signal = _evaluate(
        monkeypatch,
        futures_volume_ratio=4.0,
        futures_completed_bar_volume_ready=True,
        futures_completed_bar_volume_provenance={
            "source": "completed_futures_1m_bars",
            "ready": True,
            "reason": "verified",
            "baseline_count": 20,
            "ratio": 2.1,
            "bar_timestamp": bar_timestamp,
        },
        futures_completed_bar_volume_symbol=future_symbol,
        active_futures_symbol=future,
    )
    assert signal is not None  # independent option volume remains sufficient
    assert signal.metadata["futures_volume_ratio"] is None
    assert signal.metadata["volume_confirmation_source"] == "option"


def test_vwap_distance_rejection_reports_causal_futures_volume(
    monkeypatch,
) -> None:
    """A distance veto must still expose completed futures volume provenance."""
    import nifty_scalper_bot.strategies.elite_strategies.vwap_pro as vwap_module

    observed = []

    def _capture_log(_logger, _key, message, *args, **_kwargs):
        observed.append(message % args)

    monkeypatch.setattr(vwap_module, "log_throttled", _capture_log)
    provenance = {
        "source": "completed_futures_1m_bars",
        "ready": True,
        "reason": "verified",
        "ratio": 1.8,
        "baseline_count": 20,
        "bar_timestamp": "2026-09-10T09:59:00+05:30",
    }
    _, signal = _evaluate(
        monkeypatch,
        current_price=135.0,
        open=131.0,
        high=138.0,
        low=130.0,
        close=135.0,
        futures_completed_bar_volume_ready=True,
        futures_completed_bar_volume_provenance=provenance,
        futures_completed_bar_volume_symbol="NFO:NIFTY26SEPFUT",
        active_futures_symbol="NFO:NIFTY26SEPFUT",
        futures_volume_ratio=0.0,
    )
    assert signal is None
    assert any(
        "VWAP_DISTANCE_REJECTED" in event
        and "futures_volume_source=verified_completed_futures_1m" in event
        and "completed_ratio=1.8000" in event
        and "extension_max_atr=" in event
        and "extension_atr_failed=" in event
        and "retest_extension_enabled=" in event
        for event in observed
    )


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_local_anchor_isolated_trial(monkeypatch, side):
    for name, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:40:00+05:30",
    )
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode="LIVE_SIMULATION",
        open=101.0,
        low=100.5,
        prior_open=102.0,
        prior_high=102.0,
        prior_low=100.2,
        prior_close=101.0,
        bid=103.0,
        ask=103.1,
        data_age_seconds=0.1,
    )
    strategy, baseline = _evaluate(monkeypatch, **inputs)
    assert baseline is None
    assert strategy.last_no_vote_reason == "vwap_continuation_thesis_expired"
    monkeypatch.setenv("VWAP_LOCAL_ANCHOR_REPLAY", "true")
    _, candidate = _evaluate(monkeypatch, **inputs)
    assert candidate is not None
    assert candidate.metadata["vwap_local_anchor_admitted"] is True
    assert candidate.metadata["setup_candle_timestamp"] == "2026-09-10 04:29:00+00:00"
    assert candidate.metadata["vwap_original_thesis_anchor"] != (
        candidate.metadata["setup_candle_timestamp"]
    )
    for changes in (
        {"bid": 102.0},
        {"ask": 112.0},
        {"data_age_seconds": 3.0},
        {"quote_depth_valid": False},
        {"tradable_quote": False},
        {"prior_synthetic": True},
        {"history_synthetic": True},
        {"history_volume": 400.0},
        {"prior_gap_minutes": 2},
        {"prior_low": 99.0},
        {"prior_open": 100.5},
        {"context_age_seconds": 3.0},
        {"execution_mode": "LIVE"},
        {"execution_mode": "PAPER"},
        {"execution_mode": "SHADOW"},
    ):
        _, rejected = _evaluate(monkeypatch, **{**inputs, **changes})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_confirmed_volume_is_consistent_through_breakout(
    monkeypatch, side, live_entry_policy_mode
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        futures_vwap_slope=0.0001 if side == "CE" else -0.0001,
        prior_high=102.0,
        low=100.0,
        current_price=104.1,
        bid=104.0,
        ask=104.2,
        data_age_seconds=0.1,
    )
    for average in (900.0, 3500.0):
        _, signal = _evaluate(monkeypatch, **inputs, avg_volume=average)
        assert signal is not None
        assert signal.metadata["option_volume_ratio"] == 2.0
        assert signal.metadata["trend_momentum_completed_option_rvol"] == 2.0
        assert signal.metadata["volume_confirmation_source"] == "option_and_futures"

    for changes in (
        {"history_synthetic": True},
        {"prior_synthetic": True},
        {"duplicate_minute": True},
        {"history_volume": 400.0, "avg_volume": 100.0},
        {"futures_volume_ratio": 0.2},
        {"bid": 103.5},
    ):
        _, rejected = _evaluate(monkeypatch, **{**inputs, **changes})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_strong_slope_breakout_requires_observed_retest(monkeypatch, side):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    inputs = dict(side=side, enabled=False, prior_high=102.0, low=100.0)
    _, valid = _evaluate(monkeypatch, **inputs)
    assert valid is not None
    for flag in ("prior_synthetic", "history_synthetic"):
        _, rejected = _evaluate(monkeypatch, **inputs, **{flag: True})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    ("snapshot", "completed", "eligible"),
    [(450.0, 900.0, True), (1800.0, 899.0, False), (1800.0, 900.0, True)],
)
def test_live_strict_trend_uses_completed_rvol(
    monkeypatch, side, snapshot, completed, eligible
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        bid=102.95,
        ask=103.05,
        data_age_seconds=0.1,
        volume=snapshot,
        history_volume=completed,
    )
    if eligible:
        assert signal is not None
        assert signal.metadata["option_volume_ratio"] == 1.0
        assert signal.metadata["trend_momentum_volume_baseline_bars"] == 10
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == "vwap_trend_rebreak_volume_below_mean"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"bid": 102.0, "ask": 102.1}, "vwap_trend_rebreak_bid_lost"),
        ({"ask": 103.05, "atr": 1.5}, "vwap_trend_rebreak_ask_outside_band"),
        ({"bid": None}, "vwap_trend_rebreak_quote_invalid"),
        ({"ask": float("nan")}, "vwap_trend_rebreak_quote_invalid"),
        ({"ask": 102.95}, "vwap_trend_rebreak_quote_invalid"),
        ({"bid": 102.1, "ask": 107.0}, "vwap_trend_rebreak_quote_invalid"),
        ({"data_age_seconds": 2.1}, "vwap_trend_rebreak_quote_invalid"),
        ({"tradable_quote": False}, "vwap_trend_rebreak_quote_invalid"),
        ({"quote_depth_valid": False}, "vwap_trend_rebreak_quote_invalid"),
        ({"duplicate_minute": True}, "trend_momentum_volume_history_invalid"),
        ({"prior_volumes": [900.0] * 4}, "trend_momentum_volume_history_insufficient"),
    ],
)
def test_live_strict_trend_rejects_invalid_evidence(monkeypatch, side, changes, reason):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_EARLY_TREND_MAX_CONTEXT_AGE", "2.0")
    book = dict(bid=102.95, ask=103.05, data_age_seconds=0.1)
    book.update(changes)
    strategy, signal = _evaluate(
        monkeypatch, side=side, enabled=False, low=100.0, prior_high=102.0, **book
    )
    assert signal is None
    assert strategy.last_no_vote_reason == reason


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_strict_trend_recovers_only_false_ltp_distance_veto(monkeypatch, side):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_MAX_OPTION_DISTANCE_FRACTION", "0.02")
    monkeypatch.setenv("VWAP_MAX_ATR_DISTANCE_MULT", "1.5")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0")
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode="LIVE",
        current_price=110.0,
        atr=2.2,
        open=101.0,
        high=103.2,
        low=100.5,
        prior_high=102.0,
        bid=103.0,
        ask=103.1,
        data_age_seconds=0.1,
    )
    from unittest.mock import patch

    from nifty_scalper_bot.strategies.elite_strategies import vwap_pro

    with patch.object(
        vwap_pro, "canonical_max_spread_pct", wraps=vwap_pro.canonical_max_spread_pct
    ) as spread_policy:
        _, signal = _evaluate(monkeypatch, **inputs)
        spread_policy.assert_called_once_with()
    assert signal is not None
    assert signal.entry_price == 103.1
    assert signal.metadata["vwap_executable_distance_recovered"] is True
    assert signal.metadata["vwap_observed_ltp"] == 110.0
    assert signal.metadata["allowed_distance_fraction"] == pytest.approx(0.033)
    for changes in (
        {"ask": 103.4},
        {"bid": 101.9},
        {"bid": None},
        {"quote_depth_valid": False},
        {"tradable_quote": False},
        {"data_age_seconds": 2.1},
        {"context_age_seconds": 3.0},
        {"prior_high": 103.5},
        {"history_synthetic": True},
        {"prior_volumes": [2000.0] * 10},
        {"execution_mode": "PAPER"},
        {"execution_mode": "SHADOW"},
    ):
        _, rejected = _evaluate(monkeypatch, **{**inputs, **changes})
        assert rejected is None


@pytest.mark.parametrize(
    ("oldest", "completed", "eligible"), [(100, 880, True), (1900, 920, False)]
)
def test_strict_trend_excludes_signal_from_twenty_bar_reference(
    monkeypatch, live_entry_policy_mode, oldest, completed, eligible
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    prior = [oldest] + [900] * 19
    # The indicator's trailing 20 include the signal and exclude the oldest bar.
    rolling_mean = (19 * 900 + completed) / 20
    strategy, signal = _evaluate(
        monkeypatch,
        execution_mode=live_entry_policy_mode,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        prior_volumes=prior,
        volume=completed,
        avg_volume=rolling_mean,
    )
    if eligible:
        assert signal is not None
        assert signal.metadata["option_volume_ratio"] == pytest.approx(
            completed / (sum(prior) / 20)
        )
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == "vwap_trend_rebreak_volume_below_mean"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("ask, eligible", [(153.05, True), (153.10, False)])
def test_live_trend_rebreak_distance_uses_executable_atr_floor(
    monkeypatch, side, ask, eligible
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_MAX_OPTION_DISTANCE_FRACTION", "0.001")
    monkeypatch.setenv("VWAP_MAX_ATR_DISTANCE_MULT", "2.0")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0")
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode="LIVE",
        vwap=150.0,
        session_vwap=150.0,
        prior_session_vwap=150.0,
        atr=1.0,
        open=150.5,
        high=152.7,
        low=150.0,
        close=152.5,
        prior_open=150.0,
        prior_low=149.0,
        prior_high=152.0,
        prior_close=151.0,
        current_price=151.5,
        bid=153.0,
        ask=ask,
        data_age_seconds=0.1,
    )
    # The 2 ATR cap is unchanged. 153.05 is within 2 * 1.5305
    # but outside 2 * 1.515 (the earlier last-traded-price floor).
    assert (signal is not None) is eligible
    if not eligible:
        assert strategy.last_no_vote_reason == "vwap_trend_rebreak_ask_outside_band"
    else:
        assert signal.metadata["vwap_executable_distance_recovered"] is False
        assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
        assert signal.entry_price == ask
        assert signal.metadata["vwap_distance_price"] == ask
        assert signal.metadata["vwap_distance_atr_reference"] == pytest.approx(
            ask * 0.01
        )
        assert signal.metadata["vwap_distance_atr"] == pytest.approx(
            round((ask - 150.0) / (ask * 0.01), 4)
        )
        assert signal.metadata["premium_stop_distance"] == pytest.approx(1.515)


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_distance_recovery_preserves_existing_atr_stop(monkeypatch, side):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_MAX_OPTION_DISTANCE_FRACTION", "0.001")
    monkeypatch.setenv("VWAP_MAX_ATR_DISTANCE_MULT", "2.0")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    _, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode="LIVE",
        vwap=150.0,
        session_vwap=150.0,
        prior_session_vwap=150.0,
        atr=1.0,
        open=150.5,
        high=152.7,
        low=150.5,
        close=152.5,
        prior_open=150.0,
        prior_low=149.0,
        prior_high=152.0,
        prior_close=151.0,
        current_price=165.0,
        bid=153.0,
        ask=153.05,
        data_age_seconds=0.1,
    )
    assert signal is not None
    assert signal.metadata["vwap_executable_distance_recovered"] is True
    assert signal.entry_price == 153.05
    assert signal.metadata["vwap_distance_atr_reference"] == pytest.approx(1.5305)
    assert signal.metadata["premium_stop_distance"] == pytest.approx(1.65)
    assert signal.metadata["setup_invalidation_premium"] == pytest.approx(153.05 - 1.65)


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("ltp", [101.5, 104.0])
def test_accepted_live_trend_emits_verified_ask_without_changing_stop_distance(
    monkeypatch, side, ltp, live_entry_policy_mode
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        current_price=ltp,
        low=100.0,
        prior_high=102.0,
        bid=102.95,
        ask=103.05,
    )
    assert signal is not None
    assert signal.entry_price == 103.05
    assert signal.metadata["vwap_entry_reference_source"] == "verified_ask"
    assert signal.metadata["vwap_executable_distance_recovered"] is False
    assert signal.metadata["vwap_observed_ltp"] == ltp
    assert signal.metadata["vwap_distance_price"] == 103.05
    assert signal.metadata["distance_pct"] == pytest.approx(0.0305)
    assert signal.metadata["vwap_distance_atr"] == pytest.approx(0.61)
    assert signal.metadata["premium_stop_distance"] == pytest.approx(5.0)
    assert signal.metadata["setup_invalidation_premium"] == pytest.approx(98.05)


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_verified_ask_preserves_neutral_slope_absolute_geometry(monkeypatch, side):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        current_price=104.1,
        bid=104.0,
        ask=104.2,
        futures_vwap_slope=0.0001 if side == "CE" else -0.0001,
    )
    assert signal is not None
    assert signal.entry_price == 104.2
    assert signal.stop_loss == pytest.approx(99.95)
    assert signal.target == pytest.approx(114.1)
    assert signal.metadata["premium_stop_distance"] == pytest.approx(4.25)
    assert signal.metadata["bracket_anchor_mode"] == "absolute_level"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"open": None},
        {"open": float("nan")},
        {"open": float("inf")},
        {"open": 97.0},
        {"open": 102.5},
        {"low": 0.0},
        {"close": 97.0},
    ],
)
def test_strict_breakout_rejects_impossible_prior_geometry(
    monkeypatch, side, overrides
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setattr(
        VWAPProStrategy,
        "_recover_thesis_anchor_from_history",
        lambda self, *args, **kwargs: "2026-09-10T09:59:00+05:30",
    )
    strategy, signal = _evaluate(
        monkeypatch,
        side=side,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        immediate_prior_overrides=overrides,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_continuation_prior_geometry_invalid"


@pytest.mark.parametrize("reference", [None, "invalid", float("nan"), -1.0])
def test_unavailable_prior_vwap_is_momentum_not_retest(monkeypatch, reference):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        prior_session_vwap=reference,
    )
    assert signal is not None
    assert signal.metadata["vwap_continuation_proof"] == "momentum_breakout"


@pytest.mark.parametrize("prior_open", [97.0, 104.0, None, float("inf")])
def test_optional_retest_requires_valid_prior_geometry(monkeypatch, prior_open):
    strategy, signal = _evaluate(
        monkeypatch,
        retest=True,
        low=100.0,
        immediate_prior_overrides={"open": prior_open},
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "trend_momentum_prior_geometry_invalid"


@pytest.mark.parametrize("prior_open", [99.0, 100.0, 101.5])
def test_observed_vwap_touch_can_retest_without_bearish_candle_requirement(
    monkeypatch, prior_open
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    _, signal = _evaluate(
        monkeypatch,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        prior_open=prior_open,
    )
    assert signal is not None
    assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    "old_anchor", ["2026-09-10 04:20:00+00:00", "2026-09-10 04:28:00+00:00"]
)
def test_missed_completed_session_vwap_touch_recovers_cached_anchor(
    monkeypatch, side, live_entry_policy_mode, old_anchor
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    new_anchor = "2026-09-10 04:29:00+00:00"
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        low=100.0,
        prior_high=102.0,
    )
    strategy, recovered = _evaluate(
        monkeypatch, **inputs, cached_thesis_anchor=old_anchor
    )
    assert recovered is not None
    scope = (f"NFO:NIFTY2691523400{side}", "2026-09-10")
    assert strategy._thesis_anchor_by_scope[scope] == new_anchor
    assert recovered.metadata["vwap_missed_touch_recovered"] is True
    assert recovered.metadata["vwap_original_thesis_anchor"] == old_anchor
    assert recovered.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert recovered.metadata["setup_candle_timestamp"] == new_anchor
    assert recovered.metadata["vwap_local_anchor_admitted"] is False

    # The same completed touch already observed by an uninterrupted evaluator
    # owns exactly the same structural identity and executable risk geometry.
    _, uninterrupted = _evaluate(monkeypatch, **inputs, cached_thesis_anchor=new_anchor)
    assert uninterrupted is not None
    assert uninterrupted.metadata["vwap_missed_touch_recovered"] is False
    assert recovered.metadata["setup_id"] == uninterrupted.metadata["setup_id"]
    assert recovered.entry_price == uninterrupted.entry_price
    assert recovered.stop_loss == uninterrupted.stop_loss
    assert recovered.target == uninterrupted.target
    assert (
        recovered.metadata["premium_stop_distance"]
        == uninterrupted.metadata["premium_stop_distance"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"prior_session_vwap": None},
        {"prior_session_vwap": "invalid"},
        {"prior_low": 100.0},
        {"prior_open": 101.5, "prior_low": 100.5},
        {"exchange_vwap": 100.0},
        {"session_vwap": None},
        {"prior_synthetic": True},
        {"prior_gap_minutes": 2},
        {"prior_volumes": [900.0] * 9 + [0.0]},
        {"immediate_prior_overrides": {"open": 200.0}},
        {"history_volume": 400.0},
    ],
)
def test_expired_cache_cannot_renew_without_actual_same_domain_touch(
    monkeypatch, changes
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    old_anchor = "2026-09-10 04:20:00+00:00"
    inputs = dict(
        enabled=False,
        low=100.0,
        prior_high=102.0,
        cached_thesis_anchor=old_anchor,
    )
    strategy, signal = _evaluate(monkeypatch, **{**inputs, **changes})
    assert signal is None
    scope = ("NFO:NIFTY2691523400CE", "2026-09-10")
    assert strategy._thesis_anchor_by_scope[scope] == old_anchor


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"bid": 102.0, "ask": 102.1}, "vwap_trend_rebreak_bid_lost"),
        ({"quote_depth_valid": False}, "vwap_trend_rebreak_quote_invalid"),
    ],
)
def test_recovered_touch_does_not_bypass_executable_rebreak(
    monkeypatch, changes, reason
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    inputs = dict(
        enabled=False,
        low=100.0,
        prior_high=102.0,
        cached_thesis_anchor="2026-09-10 04:20:00+00:00",
    )
    strategy, signal = _evaluate(monkeypatch, **{**inputs, **changes})
    assert signal is None
    assert strategy.last_no_vote_reason == reason
    scope = ("NFO:NIFTY2691523400CE", "2026-09-10")
    assert strategy._thesis_anchor_by_scope[scope] == "2026-09-10 04:29:00+00:00"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_guarded_unknown_vwap_only_accepts_executable_retest(monkeypatch, side):
    for key, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(key, value)
    for key in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    kwargs = {
        "side": side,
        "enabled": False,
        "execution_mode": "LIVE_SIMULATION",
        "regime": "UNKNOWN",
        "regime_gate_allowed": True,
        "regime_guarded_vwap_retest_only": True,
        "context_fresh": True,
        "direction_transition": False,
        "direction_resolution_reason": "spot_futures_agree",
        "tradable_quote": True,
        "quote_depth_valid": True,
        "low": 100.0,
        "prior_high": 102.0,
        "bid": 102.9,
        "ask": 103.1,
    }
    _, signal = _evaluate(monkeypatch, **kwargs)
    assert signal is not None
    assert signal.metadata["vwap_guarded_unknown_retest"] is True
    assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert signal.metadata["vwap_entry_reference_source"] == "verified_ask"

    for changes in (
        {"regime_guarded_vwap_retest_only": False},
        {"regime_gate_allowed": False},
        {"context_fresh": False},
        {"direction_transition": True},
        {"direction_resolution_reason": "fresh_spot_futures_disagreement"},
        {"prior_low": 100.5, "prior_open": 101.0},
        {"bid": 102.0, "ask": 102.1},
        {"data_age_seconds": 30.0},
        {"quote_depth_valid": False},
        {"tradable_quote": False},
        {"is_complete": False},
        {"execution_mode": "LIVE"},
    ):
        for key, value in _ISOLATED_REPLAY_FLAGS.items():
            monkeypatch.setenv(key, value)
        for key in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
            monkeypatch.setenv(key, "false")
        _, rejected = _evaluate(monkeypatch, **{**kwargs, **changes})
        assert rejected is None

    # Settings initialization may project mode flags in an isolated test run.
    # Re-pin the explicit replay authorization before the next independent fixture.
    for key, value in _ISOLATED_REPLAY_FLAGS.items():
        monkeypatch.setenv(key, value)
    for key in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
        monkeypatch.setenv(key, "false")
    # A 0.28 ATR bullish body still clears the completed prior high.
    small = {**kwargs, "enabled": True, "open": 101.6}
    _, held = _evaluate(monkeypatch, **small)
    assert held is not None
    assert held.metadata["momentum_continuation_confirmed"] is False
    assert held.metadata["vwap_continuation_proof"] == "retest_rebreak"
    for changes in (
        {"prior_low": 100.5, "prior_open": 101.0},
        {"bid": 102.0, "ask": 102.1},
        {"volume": 950.0},
        {"is_complete": False},
        {"regime": "TREND", "regime_guarded_vwap_retest_only": False},
    ):
        for key, value in _ISOLATED_REPLAY_FLAGS.items():
            monkeypatch.setenv(key, value)
        for key in ("PAPER__ENABLED", "PAPER_MODE", "SHADOW_MODE"):
            monkeypatch.setenv(key, "false")
        _, rejected = _evaluate(monkeypatch, **{**small, **changes})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("touch_age", [2, 3])
def test_missed_earlier_completed_vwap_touch_preserves_momentum_identity(
    monkeypatch, side, touch_age, live_entry_policy_mode
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    old_anchor = "2026-09-10 04:20:00+00:00"
    new_anchor = f"2026-09-10 04:{30-touch_age:02d}:00+00:00"
    inputs = dict(
        side=side,
        enabled=False,
        execution_mode=live_entry_policy_mode,
        low=100.0,
        prior_high=102.0,
        immediate_prior_overrides={"open": 101.0, "low": 100.5, "close": 101.5},
        earlier_session_vwap={2: 100.0, 3: 100.0},
        prior_low=98.0,
    )
    if touch_age == 3:
        # The newer minute is above its own as-of reference (no new touch).
        inputs["earlier_session_vwap"] = {2: 97.0, 3: 100.0}
    _, uninterrupted = _evaluate(monkeypatch, **inputs, cached_thesis_anchor=new_anchor)
    assert uninterrupted is not None
    assert uninterrupted.metadata["vwap_continuation_proof"] == "momentum_breakout"
    strategy, skipped = _evaluate(
        monkeypatch, **inputs, cached_thesis_anchor=old_anchor
    )
    assert skipped is not None
    assert skipped.metadata["setup_id"] == uninterrupted.metadata["setup_id"]
    assert skipped.metadata["setup_candle_timestamp"] == new_anchor
    assert skipped.metadata["vwap_missed_touch_recovered"] is True
    assert (skipped.entry_price, skipped.stop_loss, skipped.target) == (
        uninterrupted.entry_price,
        uninterrupted.stop_loss,
        uninterrupted.target,
    )
    scope = (f"NFO:NIFTY2691523400{side}", "2026-09-10")
    assert strategy._thesis_anchor_by_scope[scope] == new_anchor


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    "changes",
    [
        {"prior_session_vwap": None, "earlier_session_vwap": {2: 100.0}},
        {"earlier_session_vwap": {3: 100.0}},
        {"earlier_session_vwap": {2: 97.0, 3: 97.0, 4: 100.0}},
        {"earlier_session_vwap": {2: float("nan"), 3: 100.0}},
    ],
)
def test_older_missed_touch_requires_complete_asof_proof_in_existing_window(
    monkeypatch, side, changes
):
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    old_anchor = "2026-09-10 04:20:00+00:00"
    inputs = dict(
        side=side,
        enabled=False,
        low=100.0,
        prior_high=102.0,
        immediate_prior_overrides={"open": 101.0, "low": 100.5, "close": 101.5},
        prior_low=98.0,
        cached_thesis_anchor=old_anchor,
    )
    strategy, signal = _evaluate(monkeypatch, **{**inputs, **changes})
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_continuation_thesis_expired"
    scope = (f"NFO:NIFTY2691523400{side}", "2026-09-10")
    assert strategy._thesis_anchor_by_scope[scope] == old_anchor


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("regime", ["TREND", "UNKNOWN"])
def test_guarded_live_retest_requires_native_proof_and_caps_one_lot(
    monkeypatch, side, regime
):
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.delenv("ENABLE_GUARDED_VWAP_LIVE", raising=False)
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    kwargs = {
        "side": side,
        "enabled": False,
        "execution_mode": "LIVE",
        "regime": regime,
        "regime_raw": regime,
        "regime_stable": "RANGE",
        "regime_transition_pending": True,
        "regime_gate_allowed": True,
        "regime_guarded_vwap_retest_only": True,
        "regime_guarded_structural_context_retest": regime == "UNKNOWN",
        "context_fresh": True,
        "direction_transition": False,
        "direction_resolution_reason": "spot_futures_agree",
        "tradable_quote": True,
        "quote_depth_valid": True,
        "low": 100.0,
        "prior_high": 102.0,
        "bid": 102.9,
        "ask": 103.1,
    }
    _, signal = _evaluate(monkeypatch, **kwargs)
    assert signal is not None
    assert signal.quantity == 1
    assert signal.metadata["vwap_continuation_proof"] == "retest_rebreak"
    assert signal.metadata["vwap_guarded_live_symbol"] == signal.symbol
    assert signal.metadata["vwap_guarded_live_max_ask"] == 103.1
    assert signal.metadata["vwap_guarded_pending_trend_retest"] is (regime == "TREND")
    assert signal.metadata["vwap_guarded_unknown_retest"] is (regime == "UNKNOWN")
    assert signal.metadata["vwap_guarded_structural_context_retest"] is (
        regime == "UNKNOWN"
    )
    for change in (
        {"context_fresh": False},
        {"direction_transition": True},
        {"prior_low": 100.5, "prior_open": 101.0},
        {"bid": 102.0, "ask": 102.1},
        {"bid": 104.0, "ask": 104.1},
        {"quote_depth_valid": False},
    ):
        monkeypatch.setenv("ENABLE_LIVE", "true")
        monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
        for flag in (
            "PAPER__ENABLED",
            "PAPER_MODE",
            "SHADOW_MODE",
            "BROKER_SIMULATION",
            "REPLAY_ISOLATED_PROCESS",
        ):
            monkeypatch.setenv(flag, "false")
        _, rejected = _evaluate(monkeypatch, **{**kwargs, **change})
        assert rejected is None
    monkeypatch.setenv("ENABLE_GUARDED_VWAP_LIVE", "false")
    _, disabled = _evaluate(monkeypatch, **kwargs)
    assert disabled is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"underlying_direction_bias": "PE"}, "vwap_native_direction_conflict"),
        ({"underlying_direction_bias": None}, "vwap_native_direction_unconfirmed"),
        ({"direction_transition": True}, "vwap_native_direction_transition"),
        (
            {"direction_resolution_reason": "single_fresh_underlying_source"},
            "vwap_native_source_unconfirmed",
        ),
        (
            {"underlying_direction_confidence": 0.79},
            "vwap_native_direction_quality_unconfirmed",
        ),
        ({"tradable_quote": False}, "vwap_native_quote_unconfirmed"),
        ({"quote_depth_valid": False}, "vwap_native_quote_unconfirmed"),
        ({"bid": 103.1, "ask": 103.1}, "vwap_native_quote_unconfirmed"),
    ],
)
def test_context_native_vwap_reports_binding_evidence(monkeypatch, change, reason):
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    inputs = dict(
        side="CE",
        enabled=False,
        execution_mode="LIVE",
        regime="LOW_ACTIVITY",
        regime_context_only=True,
        regime_gate_allowed=True,
        context_fresh=True,
        direction_transition=False,
        direction_resolution_reason="spot_futures_agree",
        tradable_quote=True,
        quote_depth_valid=True,
        low=100.0,
        prior_high=102.0,
        bid=102.9,
        ask=103.1,
    )
    strategy, signal = _evaluate(monkeypatch, **{**inputs, **change})
    assert signal is None
    assert strategy.last_no_vote_reason == reason


@pytest.mark.parametrize("regime", ["TREND", "RANGE", "UNKNOWN", "LOW_ACTIVITY"])
def test_context_only_vwap_native_setup_independent_of_label(monkeypatch, regime):
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    kwargs = {
        "side": "CE",
        "enabled": False,
        "execution_mode": "LIVE",
        "regime": regime,
        "regime_raw": regime,
        "regime_stable": "RANGE",
        "regime_context_only": True,
        "regime_gate_allowed": True,
        "context_fresh": True,
        "direction_transition": False,
        "direction_resolution_reason": "spot_futures_agree",
        "tradable_quote": True,
        "quote_depth_valid": True,
        "low": 100.0,
        "prior_high": 102.0,
        "bid": 102.9,
        "ask": 103.1,
    }
    _, signal = _evaluate(monkeypatch, **kwargs)
    assert signal is not None
    assert signal.metadata["vwap_context_only_native"] is True
    assert signal.metadata["trend_momentum_regime"] == regime
    assert signal.quantity == 1
    assert signal.metadata["vwap_context_native_price_guard"] is True
    from nifty_scalper_bot.core.strategy_vote_policy import (
        verified_guarded_vwap_live_order,
    )

    meta = {**signal.metadata, "regime_context_only": True}
    args = dict(
        strategy="VWAPPro",
        final_symbol=signal.symbol,
        broker_quantity=65,
        broker_lot_size=65,
        entry_price=103.1,
        quote_bid=102.9,
        quote_ask=103.1,
    )
    assert verified_guarded_vwap_live_order(meta, **args)
    assert not verified_guarded_vwap_live_order(meta, **{**args, "quote_ask": 103.15})
    assert not verified_guarded_vwap_live_order(
        meta, **{**args, "broker_quantity": 130}
    )
    for change in (
        {"direction_resolution_reason": "fresh_spot_futures_disagreement"},
        {"context_fresh": False},
        {"quote_depth_valid": False},
        {"bid": 104.0, "ask": 104.1},
    ):
        _, rejected = _evaluate(monkeypatch, **{**kwargs, **change})
        assert rejected is None


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("reclaim", [True, False])
def test_context_only_native_reclaim_and_neutral_slope(monkeypatch, side, reclaim):
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "false")
    for flag in (
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
        "BROKER_SIMULATION",
        "REPLAY_ISOLATED_PROCESS",
    ):
        monkeypatch.setenv(flag, "false")
    kwargs = dict(
        side=side,
        enabled=False,
        execution_mode="LIVE",
        regime="UNKNOWN",
        regime_raw="UNKNOWN",
        regime_stable="RANGE",
        regime_context_only=True,
        regime_gate_allowed=True,
        context_fresh=True,
        direction_transition=False,
        direction_resolution_reason="spot_futures_agree",
        tradable_quote=True,
        quote_depth_valid=True,
    )
    if not reclaim:
        kwargs.update(
            futures_vwap_slope=0.0001 if side == "CE" else -0.0001,
            current_price=104.1,
            bid=104.0,
            ask=104.2,
        )
    _, signal = _evaluate(monkeypatch, **kwargs)
    assert signal is not None
    assert signal.metadata["vwap_finalized_bar_confirmed"] is True
    assert signal.metadata["vwap_finalized_bar_required"] is True
    assert signal.metadata["vwap_context_native_price_guard"] is True
    assert signal.metadata["vwap_entry_reference_source"] == "verified_ask"
    from nifty_scalper_bot.core.strategy_vote_policy import (
        verified_guarded_vwap_live_order,
    )

    bid, ask = (102.95, 103.05) if reclaim else (104.0, 104.2)
    args = dict(
        strategy="VWAPPro",
        final_symbol=signal.symbol,
        broker_quantity=65,
        broker_lot_size=65,
        entry_price=ask,
        quote_bid=bid,
        quote_ask=ask,
    )
    meta = {**signal.metadata, "regime_context_only": True}
    assert verified_guarded_vwap_live_order(meta, **args)
    assert not verified_guarded_vwap_live_order(
        meta, **{**args, "quote_ask": ask + 0.05}
    )
    if not reclaim:
        assert signal.metadata["live_neutral_slope_admitted"] is True
        assert not verified_guarded_vwap_live_order(
            meta, **{**args, "quote_bid": 103.95}
        )
        _, rejected = _evaluate(monkeypatch, **{**kwargs, "bid": 103.95})
        assert rejected is None
    else:
        assert signal.metadata["setup_type"] in {
            "vwap_reclaim",
            "vwap_reclaim_momentum",
        }
        _, rejected = _evaluate(monkeypatch, **{**kwargs, "is_complete": False})
        assert rejected is None


def test_context_native_proof_cannot_transfer_to_another_side(monkeypatch):
    from nifty_scalper_bot.strategies.elite_strategies import vwap_pro

    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setattr(
        vwap_pro, "resolve_signal_domain", lambda *_: ("PE", True, False)
    )
    strategy, signal = _evaluate(
        monkeypatch,
        side="CE",
        enabled=False,
        regime="UNKNOWN",
        regime_context_only=True,
        regime_gate_allowed=True,
        context_fresh=True,
        direction_transition=False,
        direction_resolution_reason="spot_futures_agree",
        tradable_quote=True,
        quote_depth_valid=True,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "vwap_native_contract_side_mismatch"
