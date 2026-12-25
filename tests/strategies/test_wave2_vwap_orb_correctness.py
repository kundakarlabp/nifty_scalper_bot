"""Wave 2 VWAPPro and ORBPro objective correctness regressions."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.strategies.elite_strategies import orb_pro
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    ORBProStrategyConfig,
    VWAPProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import ORBProStrategy
from nifty_scalper_bot.strategies.elite_strategies.vwap_pro import VWAPProStrategy
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage

FUTURE = "NFO:NIFTY26SEPFUT"
SPOT = "NSE:NIFTY"
CE = "NFO:NIFTY26SEP24050CE"
SESSION_OPEN = datetime(2026, 9, 1, 3, 45, tzinfo=timezone.utc)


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


class _OrbEngine:
    def __init__(self, rows_by_symbol: dict[str, list[dict[str, object]]]) -> None:
        self.rows_by_symbol = rows_by_symbol

    def get_history(
        self, symbol: str, count: int | None = None, *, field: str = "close"
    ):
        rows = list(self.rows_by_symbol.get(symbol, []))
        if count is not None:
            rows = rows[-count:]
        if field == "bars":
            return rows
        return [float(row["close"]) for row in rows]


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


def _orb_bar(
    minute: int,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float = 1_000.0,
):
    return {
        "timestamp": SESSION_OPEN + timedelta(minutes=minute),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "is_complete": True,
        "is_provisional": False,
    }


def _orb_rows(*, step: float, bar_range: float = 6.0) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    price = 24_000.0
    for minute in range(15):
        open_ = price
        close = price + step
        high = max(open_, close) + bar_range / 2.0
        low = min(open_, close) - bar_range / 2.0
        rows.append(_orb_bar(minute, open_=open_, high=high, low=low, close=close))
        price = close
    range_high = max(float(row["high"]) for row in rows)
    breakout_close = range_high + 10.0
    rows.append(
        _orb_bar(
            15,
            open_=price,
            high=breakout_close + 2.0,
            low=price - 2.0,
            close=breakout_close,
            volume=3_000.0,
        )
    )
    return rows


def _orb_indicators(latest_ts: datetime) -> dict[str, object]:
    return {
        "history_count": 100,
        "open": 48.0,
        "high": 52.0,
        "low": 47.0,
        "close": 51.0,
        "atr": 4.0,
        "volume": 2_000.0,
        "avg_volume": 1_000.0,
        "underlying_direction_bias": "CE",
        "direction_bias": "CE",
        "regime": "TREND_UP",
        "spread_pct": 0.3,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "stale_data_used": False,
        "futures_symbol": FUTURE,
        "spot_symbol": SPOT,
        "futures_vwap_slope": 1.0,
        "latest_bar_ts": latest_ts.timestamp(),
        "futures_price": 24_030.0,
    }


def test_below_vwap_opposite_side_contract_is_not_swept_into_distance_band(monkeypatch):
    indicators = _vwap_indicators(
        open=90.0,
        high=91.0,
        low=88.0,
        close=89.0,
        bid=88.95,
        ask=89.05,
        underlying_direction_bias="PE",
        direction_bias="PE",
        futures_vwap_slope=-0.01,
    )
    strategy, signal = _evaluate_vwap(monkeypatch, indicators, 89.0)

    assert signal is None
    assert strategy.last_no_vote_reason in {
        "vwap_thesis_reset",
        "underlying_direction_conflict",
    }
    assert strategy.last_no_vote_reason != "distance_outside_band"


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


@pytest.mark.parametrize(
    ("step", "bar_range", "expect_signal"),
    [
        (2.0, 6.0, True),
        (0.0, 4.0, False),
        (8.0, 6.0, False),
    ],
)
def test_orb_window_scaled_opening_range_keeps_balanced_bounds(
    monkeypatch, step, bar_range, expect_signal
):
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MIN_ATR", "0.25")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _orb_rows(step=step, bar_range=bar_range)
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=_OrbEngine({FUTURE: rows}),
    )
    signal = strategy.generate_signal(CE, _orb_indicators(rows[-1]["timestamp"]), 50.0)

    if expect_signal:
        assert signal is not None
        assert 0.25 <= signal.metadata["opening_range_width_atr"] <= 2.0
        assert signal.metadata["opening_range_balanced"] is True
        raw_one_minute_width = (
            float(signal.metadata["opening_range_high"])
            - float(signal.metadata["opening_range_low"])
        ) / float(signal.metadata["underlying_atr"])
        assert signal.metadata["opening_range_width_atr"] == pytest.approx(
            raw_one_minute_width / math.sqrt(15), rel=1e-3
        )
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == "orb_structural_contract_not_passed"
        assert "balanced_opening_range" in strategy.last_structural_failure_reasons


def test_orb_structural_failure_invalidates_setup_instead_of_contract_rejection(
    monkeypatch,
):
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _orb_rows(step=8.0, bar_range=6.0)
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=_OrbEngine({FUTURE: rows}),
    )
    recorded: list[tuple[object, object]] = []
    original_transition = orb_pro.transition_setup

    def _capture(stage, *args, **kwargs):
        recorded.append((stage, kwargs.get("reason")))
        return original_transition(stage, *args, **kwargs)

    monkeypatch.setattr(orb_pro, "transition_setup", _capture)
    signal = strategy.generate_signal(CE, _orb_indicators(rows[-1]["timestamp"]), 50.0)

    assert signal is None
    assert strategy.last_no_vote_reason == "orb_structural_contract_not_passed"
    key = ("2026-09-01", FUTURE, "CE")
    assert strategy._events[key]["status"] == "INVALIDATED"
    assert (SetupStage.INVALIDATED, "orb_structural_evidence_rejected") in recorded
    assert (
        SetupStage.CONTRACT_REJECTED,
        "orb_structural_contract_rejected",
    ) not in recorded
