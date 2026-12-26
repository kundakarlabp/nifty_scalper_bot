"""Isolated candidate: trend VWAP distance caps use a single existing ceiling."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy


class _VwapEngine:
    def __init__(self, indicators: dict[str, object]) -> None:
        self.indicators = indicators

    def get_history(self, _symbol, count=None, *, field="close"):
        indicators = self.indicators
        current_ts = datetime.fromisoformat(str(indicators["latest_bar_ts"]))
        prior = [
            {
                "timestamp": current_ts - timedelta(minutes=i),
                "open": indicators.get("prior_open", 100.0),
                "high": indicators.get("prior_high", 103.0),
                "low": indicators.get("prior_low", 98.0),
                "close": indicators.get("prior_close", 101.0),
                "volume": 900.0,
                "is_complete": True,
                "is_provisional": False,
            }
            for i in range(10, 0, -1)
        ]
        bars = prior + [
            {
                "timestamp": indicators["latest_bar_ts"],
                "open": indicators["open"],
                "high": indicators["high"],
                "low": indicators["low"],
                "close": indicators["close"],
                "volume": indicators["volume"],
                "is_complete": True,
                "is_provisional": False,
            }
        ]
        return bars[-count:] if count is not None else bars

    def get_session_vwap_at(self, _symbol, timestamp):
        del timestamp
        return float(self.indicators["vwap"])


def _vwap_indicators(**updates):
    payload = {
        "vwap": 100.0,
        "session_vwap": 100.0,
        "atr": 5.0,
        "open": 100.0,
        "high": 104.0,
        "low": 100.0,
        "close": 103.0,
        "volume": 1800.0,
        "avg_volume": 900.0,
        "spread_pct": 0.3,
        "bid": 102.95,
        "ask": 103.05,
        "data_age_seconds": 0.1,
        "direction_bias": "CE",
        "underlying_direction_bias": "CE",
        "underlying_direction_confidence": 0.95,
        "context_age_seconds": 1.0,
        "context_fresh": True,
        "latest_bar_ts": "2026-09-10T10:00:00+05:30",
        "regime": "TREND",
        "futures_vwap_slope": 0.01,
        "futures_volume_ratio": 1.2,
        "is_complete": True,
        "is_provisional": False,
        "prior_high": 102.0,
        "prior_low": 99.5,
        "prior_open": 100.0,
        "prior_close": 101.0,
        "tradable_quote": True,
        "quote_depth_valid": True,
    }
    payload.update(updates)
    return payload


def _evaluate_vwap(monkeypatch, indicators, price, symbol="NFO:NIFTY2691523400CE"):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
    monkeypatch.setenv("VWAP_TREND_MOMENTUM_ENABLED", "false")
    monkeypatch.setenv("VWAP_TREND_RETEST_EXTENSION_ENABLED", "false")
    monkeypatch.setenv("VWAP_MAX_OPTION_DISTANCE_FRACTION", "0.02")
    monkeypatch.setenv("VWAP_MAX_ATR_DISTANCE_MULT", "1.5")
    monkeypatch.setenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0")
    monkeypatch.setenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0")
    strategy = VWAPProStrategy(VWAPProStrategyConfig(), _VwapEngine(indicators))
    signal = strategy._evaluate_signal(symbol, indicators, price)
    return strategy, signal


def test_trend_confirmed_setup_at_2_4_atr_passes_aligned_fraction_and_ask_recovery(
    monkeypatch,
):
    # 2.4 ATR is inside the 3.0 ATR trend cap, but outside the old 1.5 ATR
    # fraction and 2.0 ATR ask-recovery limits when the 2% floor is binding.
    indicators = _vwap_indicators(
        atr=1.2,
        open=102.4,
        high=103.1,
        low=102.3,
        close=102.88,
        bid=102.85,
        ask=102.90,
        prior_open=102.2,
        prior_high=102.5,
        prior_low=101.9,
        prior_close=102.3,
        current_price=102.88,
    )
    strategy, signal = _evaluate_vwap(monkeypatch, indicators, 102.88)

    assert strategy.last_no_vote_reason != "distance_outside_band"
    assert signal is not None
    assert signal.metadata["vwap_strong_fresh_trend_context"] is True
    assert signal.metadata["vwap_distance_atr"] == pytest.approx(2.4, abs=0.15)
    assert signal.metadata["vwap_quality_max_distance_atr"] == 3.0
    assert signal.metadata["allowed_distance_fraction"] == pytest.approx(
        3.0 * signal.metadata["vwap_distance_atr_reference"] / 100.0
    )


def test_trend_confirmed_setup_above_3_atr_still_fails_closed(monkeypatch):
    indicators = _vwap_indicators(
        atr=1.2,
        open=103.6,
        high=104.0,
        low=103.5,
        close=103.85,
        bid=103.80,
        ask=103.90,
        prior_open=103.4,
        prior_high=103.6,
        prior_low=103.2,
        prior_close=103.5,
    )
    strategy, signal = _evaluate_vwap(monkeypatch, indicators, 103.85)

    assert signal is None
    assert strategy.last_no_vote_reason == "distance_outside_band"


@pytest.mark.parametrize("regime", ["RANGE", "VOLATILE", "UNKNOWN"])
def test_nontrend_distance_rule_remains_identical_to_baseline(monkeypatch, regime):
    indicators = _vwap_indicators(
        atr=1.2,
        open=102.4,
        high=103.1,
        low=102.3,
        close=102.88,
        bid=102.85,
        ask=102.90,
        prior_open=102.2,
        prior_high=102.5,
        prior_low=101.9,
        prior_close=102.3,
        current_price=102.88,
        regime=regime,
    )
    strategy, signal = _evaluate_vwap(monkeypatch, indicators, 102.88)
    assert signal is None
    assert strategy.last_no_vote_reason == "distance_outside_band"
