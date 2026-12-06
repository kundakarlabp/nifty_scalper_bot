"""Causal structure and hard isolation tests for the TCB research hypothesis."""

from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.config.strategy_taxonomy import (
    strategy_regime_eligible,
    trend_compression_replay_enabled,
)
from nifty_scalper_bot.strategies.elite_strategies.builder import (
    build_elite_strategies,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    EliteStrategiesSettings,
    TrendCompressionBreakoutStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.trend_compression_breakout import (
    TrendCompressionBreakoutStrategy,
    compression_breakout,
)


def _rows(side):
    start = datetime(2026, 12, 3, 4, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(20):
        close = 100 + i if i < 15 else 114
        high, low = close + 2, close - 2
        opening, volume = close - 1, 100
        if i == 19:
            opening, close, low, high, volume = 115, 118, 115, 118, 150
        if side == "PE":
            opening, close, low, high = (
                250 - opening,
                250 - close,
                250 - high,
                250 - low,
            )
        rows.append(
            dict(
                timestamp=start + timedelta(minutes=i),
                open=opening,
                close=close,
                high=high,
                low=low,
                volume=volume,
                is_complete=True,
                is_provisional=False,
            )
        )
    return rows


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_compression_breakout_and_gap(side):
    rows = _rows(side)
    config = TrendCompressionBreakoutStrategyConfig()
    assert compression_breakout(rows, side, config) is not None
    assert compression_breakout(rows[:-1], side, config) is None
    rows[17]["timestamp"] = rows[16]["timestamp"]
    assert compression_breakout(rows, side, config) is None


def test_only_isolated_replay_loads(monkeypatch):
    monkeypatch.setenv("STRATEGY_MODE", "directional_scalp")
    monkeypatch.setenv("ENABLE_TREND_COMPRESSION_REPLAY", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    assert not trend_compression_replay_enabled()
    assert not strategy_regime_eligible("TrendCompressionBreakout", "TREND")
    assert "TrendCompressionBreakout" not in {
        s.name for s in build_elite_strategies(EliteStrategiesSettings(), None)
    }
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    for key in ("REPLAY_ISOLATED_PROCESS", "BROKER_SIMULATION"):
        monkeypatch.setenv(key, "true")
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
    assert trend_compression_replay_enabled()
    assert strategy_regime_eligible("TrendCompressionBreakout", "TREND")
    assert not strategy_regime_eligible("TrendCompressionBreakout", "RANGE")
    assert "TrendCompressionBreakout" in {
        s.name for s in build_elite_strategies(EliteStrategiesSettings(), None)
    }
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(_rows("CE"))
    )
    anchor = _rows("CE")[-1]["timestamp"]
    context = {
        "futures_symbol": "NFO:NIFTY26DECFUT",
        "regime": "TREND",
        "underlying_direction_bias": "CE",
        "direction_resolution_reason": "spot_futures_agree",
        "direction_transition": False,
        "context_fresh": True,
        "bid": 99.9,
        "ask": 100.0,
        "atr": 4.0,
        "depth_available": True,
        "futures_ltp": 118.0,
        "tradable_quote": True,
        "latest_bar_ts": anchor.timestamp(),
        "decision_at": (anchor + timedelta(minutes=1, seconds=2)).timestamp(),
    }
    symbol = "NFO:NIFTY26DEC25000CE"
    signal = strategy._evaluate_signal(symbol, context, 100.0)
    assert signal is not None
    assert signal.stop_loss is not None and signal.target is not None
    assert signal.stop_loss < signal.entry_price < signal.target
    # Public generation must consume the actual prepared depth field.
    assert strategy.generate_signal(symbol, context, 100.0) is not None
    assert signal.metadata["depth_valid"] is True
    forming = dict(context, latest_bar_ts=(anchor + timedelta(minutes=1)).timestamp())
    assert strategy._evaluate_signal(symbol, forming, 100.0) is not None
    stale = dict(context, decision_at=(anchor + timedelta(minutes=2)).timestamp())
    assert strategy._evaluate_signal(symbol, stale, 100.0) is None
    future_anchor = dict(
        context, latest_bar_ts=(anchor + timedelta(minutes=2)).timestamp()
    )
    assert strategy._evaluate_signal(symbol, future_anchor, 100.0) is None
    for missing_depth in (False, None):
        assert (
            strategy._evaluate_signal(
                symbol, dict(context, depth_available=missing_depth), 100.0
            )
            is None
        )
    for invalid_price in (116.0, 120.0, None):
        assert (
            strategy._evaluate_signal(
                symbol, dict(context, futures_ltp=invalid_price), 100.0
            )
            is None
        )
    rows = _rows("CE")
    for complete in (False, None):
        rows[-1]["is_complete"] = complete
        incomplete = TrendCompressionBreakoutStrategy(
            TrendCompressionBreakoutStrategyConfig(), _History(rows)
        )
        assert incomplete._evaluate_signal(symbol, context, 100.0) is None
    strategy.notify_entry_accepted("CE", setup_id=signal.metadata["setup_id"])
    assert strategy._evaluate_signal(symbol, context, 100.0) is None
    monkeypatch.setenv("ALLOW_REAL_BROKER", "true")
    assert not trend_compression_replay_enabled()


class _History:
    def __init__(self, rows):
        self.rows = rows

    def get_history(self, symbol, count=None, *, field="close"):
        assert field == "bars"
        return self.rows[-count:]
