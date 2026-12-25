"""VWAPPro must not re-veto reliable session-bias disagreement in LIVE by default."""

from __future__ import annotations

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy


def _evaluate(monkeypatch: pytest.MonkeyPatch, side: str, **updates):
    indicators = {
        "vwap": 100.0,
        "atr": 5.0,
        "open": 100.0,
        "high": 104.0,
        "low": 98.0,
        "close": 103.0,
        "volume": 1000.0,
        "avg_volume": 900.0,
        "spread_pct": 0.3,
        "direction_bias": side,
        "underlying_direction_bias": side,
        "underlying_direction_confidence": 0.95,
        "context_age_seconds": 1.0,
        "latest_bar_ts": "2026-09-10T10:00:00+05:30",
        "futures_vwap_slope": 0.01 if side == "CE" else -0.01,
        "futures_volume_ratio": 1.1,
        "session_bias": side,
        "current_structure": side,
        "horizon_disagreement": False,
        "horizon_data_reliable": True,
    }
    indicators.update(updates)

    class _CompletedBarEngine:
        def get_history(self, _symbol, count=None, field=None):
            assert field == "bars"
            return [
                {
                    **{
                        key: indicators[key]
                        for key in ("open", "high", "low", "close", "volume")
                    },
                    "timestamp": indicators["latest_bar_ts"],
                    "is_complete": True,
                }
            ]

    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _CompletedBarEngine())
    signal = strategy._evaluate_signal(f"NFO:NIFTY2691523400{side}", indicators, 103.0)
    return strategy, signal


def _enable_isolated_horizon_research(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true")
    monkeypatch.setenv("BROKER_SIMULATION", "true")
    for key in (
        "ALLOW_REAL_BROKER",
        "ALLOW_NETWORK",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
    ):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("STRATEGY_RESEARCH_HORIZON_DISAGREEMENT", "true")


@pytest.mark.parametrize("side,conflict_slope", [("CE", -0.01), ("PE", 0.01)])
def test_live_session_slope_conflict_still_vetoes_vwap_setup(
    monkeypatch: pytest.MonkeyPatch, side: str, conflict_slope: float
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_PRO_REQUIRE_UNDERLYING_ALIGNMENT_LIVE", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        side,
        futures_vwap_slope=conflict_slope,
        session_bias="PE" if side == "CE" else "CE",
        current_structure=side,
        horizon_disagreement=True,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_research_flag_does_not_relax_session_slope_veto(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("STRATEGY_RESEARCH_HORIZON_DISAGREEMENT", "true")
    strategy, signal = _evaluate(
        monkeypatch,
        side,
        futures_vwap_slope=-0.01 if side == "CE" else 0.01,
        session_bias="PE" if side == "CE" else "CE",
        current_structure=side,
        horizon_disagreement=True,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_research_candidate_does_not_revetoe_reliable_session_slope_lag(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    _enable_isolated_horizon_research(monkeypatch)
    strategy, signal = _evaluate(
        monkeypatch,
        side,
        futures_vwap_slope=-0.01 if side == "CE" else 0.01,
        session_bias="PE" if side == "CE" else "CE",
        current_structure=side,
        horizon_disagreement=True,
        horizon_data_reliable=True,
    )
    assert signal is not None
    assert strategy.last_no_vote_reason != "futures_slope_not_aligned"
    assert signal.metadata["horizon_disagreement_research_candidate"] is True
    assert signal.metadata["futures_slope_alignment"] is True


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_missing_session_slope_remains_hard_blocked_in_research(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    _enable_isolated_horizon_research(monkeypatch)
    strategy, signal = _evaluate(
        monkeypatch,
        side,
        futures_vwap_slope=None,
        session_bias=None,
        current_structure=side,
        horizon_disagreement=False,
        horizon_data_reliable=False,
    )
    assert signal is None
    assert strategy.last_no_vote_reason == "futures_slope_not_aligned"
