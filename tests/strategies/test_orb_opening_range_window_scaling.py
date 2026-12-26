"""Isolated ORB window-scale candidate; no change to other strategies."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.strategies.elite_strategies import orb_pro
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    ORBProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import ORBProStrategy
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage

FUTURE = "NFO:NIFTY26SEPFUT"
SPOT = "NSE:NIFTY"
CE = "NFO:NIFTY26SEP24050CE"
SESSION_OPEN = datetime(2026, 9, 1, 3, 45, tzinfo=timezone.utc)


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
