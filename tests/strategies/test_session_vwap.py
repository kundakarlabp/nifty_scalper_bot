"""Verify session VWAP anchors, volume weighting and single-pass slope parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.strategies.indicators import IndicatorEngine

_IST = timezone(timedelta(hours=5, minutes=30))


def _engine_with_bars(bars: list[tuple[datetime, float, int]]) -> IndicatorEngine:
    engine = IndicatorEngine()
    for stamp, price, volume in bars:
        engine.update_price(
            "NFO:NIFTY2680424400CE",
            {"open": price, "high": price, "low": price, "close": price},
            volume=volume,
            timestamp=stamp,
        )
    return engine


def _session_bar(minute: int, price: float, volume: int):
    stamp = datetime(2026, 8, 3, 9, 15, tzinfo=_IST) + timedelta(minutes=minute)
    return stamp, price, volume


def test_session_vwap_is_volume_weighted() -> None:
    engine = _engine_with_bars(
        [_session_bar(0, 100.0, 100), _session_bar(1, 200.0, 300)]
    )

    # (100*100 + 200*300) / 400
    assert engine.get_session_vwap("NFO:NIFTY2680424400CE") == pytest.approx(175.0)


def test_session_vwap_differs_from_rolling_vwap() -> None:
    bars = [_session_bar(i, 100.0 + i, 10) for i in range(30)]
    engine = _engine_with_bars(bars)
    symbol = "NFO:NIFTY2680424400CE"

    rolling = engine.get_vwap(symbol)
    session = engine.get_session_vwap(symbol)

    assert rolling is not None and session is not None
    # The rolling 20-bar mean ignores the first 10 bars of the session.
    assert session < rolling


def test_live_unfinished_minute_uses_only_previous_completed_vwap() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars(
        [_session_bar(0, 100.0, 100), _session_bar(1, 200.0, 100)]
    )
    current = _session_bar(2, 900.0, 100)
    engine.update_price(
        symbol,
        {"open": 900.0, "high": 900.0, "low": 900.0, "close": 900.0},
        volume=100,
        timestamp=current[0],
        is_complete=False,
        is_provisional=True,
    )
    assert engine.get_session_vwap(symbol) == pytest.approx(150.0)
    assert engine.get_session_vwap_at(symbol, current[0]) is None


def test_session_vwap_does_not_reuse_stale_prior_bar_after_gap() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars(
        [_session_bar(0, 100.0, 100), _session_bar(1, 200.0, 100)]
    )
    current = _session_bar(4, 900.0, 100)
    engine.update_price(
        symbol,
        {"open": 900.0, "high": 900.0, "low": 900.0, "close": 900.0},
        volume=100,
        timestamp=current[0],
        is_complete=False,
        is_provisional=True,
    )
    assert engine.get_session_vwap(symbol) is None


def test_session_vwap_does_not_reuse_prior_day_when_new_day_is_unfinished() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars([_session_bar(0, 100.0, 100)])
    new_open = _session_bar(0, 200.0, 100)[0] + timedelta(days=1)
    engine.update_price(
        symbol,
        {"open": 200.0, "high": 200.0, "low": 200.0, "close": 200.0},
        volume=100,
        timestamp=new_open,
        is_complete=False,
        is_provisional=True,
    )
    assert engine.get_session_vwap(symbol) is None


def test_mid_session_history_without_open_does_not_invent_session_vwap() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars(
        [_session_bar(minute, 100.0 + minute, 100) for minute in (75, 76, 77)]
    )
    assert engine.get_vwap(symbol) is not None
    assert engine.get_session_vwap(symbol) is None


def test_missing_middle_minute_does_not_invent_session_vwap() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars(
        [_session_bar(minute, 100.0 + minute, 100) for minute in (0, 1, 3)]
    )
    assert engine.get_session_vwap(symbol) is None


def test_zero_volume_series_yields_no_vwap() -> None:
    engine = _engine_with_bars([_session_bar(i, 100.0 + i, 0) for i in range(5)])

    assert engine.get_session_vwap("NFO:NIFTY2680424400CE") is None


def test_session_vwap_slope_uses_finalized_positive_volume_bars(monkeypatch) -> None:
    engine = _engine_with_bars([_session_bar(i, 100.0 + i, 100) for i in range(5)])

    reads = []
    original = engine.get_history

    def tracked_history(symbol, *, field):
        reads.append((symbol, field))
        return original(symbol, field=field)

    monkeypatch.setattr(engine, "get_history", tracked_history)
    # Session VWAP progresses 100.0, 100.5, ..., 102.0.  Three bars back it
    # was 100.5, so the percentage slope is (102 / 100.5 - 1) * 100.
    assert engine.get_session_vwap_slope(
        "NFO:NIFTY2680424400CE", lookback=3
    ) == pytest.approx((102.0 / 100.5 - 1.0) * 100.0)
    assert reads == [("NFO:NIFTY2680424400CE", "bars")]


def test_slope_matches_two_causal_anchors_with_zero_volume_and_duplicates(
    monkeypatch,
) -> None:
    symbol = "NFO:NIFTY2680424400CE"
    volumes = [10, 20, 30, 0, 50, 60, 70]
    engine = _engine_with_bars(
        [_session_bar(i, 100.0 + i, size) for i, size in enumerate(volumes)]
    )
    rows = engine.get_history(symbol, field="bars")
    rows.insert(1, dict(rows[1]))
    monkeypatch.setattr(engine, "get_history", lambda *a, **kw: rows)
    reference = engine.get_session_vwap_at(symbol, rows[3]["timestamp"])
    current = engine.get_session_vwap_at(symbol, rows[-1]["timestamp"])
    assert reference and current
    assert engine.get_session_vwap_slope(symbol) == (current / reference - 1) * 100

    rows.insert(3, dict(rows[3], is_provisional=True))
    assert engine.get_session_vwap_slope(symbol) is None
    rows.pop(3)
    rows.pop(4)  # A missing minute cannot substitute for an observed zero.
    assert engine.get_session_vwap_slope(symbol) is None


def test_session_vwap_slope_fails_closed_without_enough_volume_history() -> None:
    engine = _engine_with_bars([_session_bar(0, 100.0, 100), _session_bar(1, 101.0, 0)])

    assert engine.get_session_vwap_slope("NFO:NIFTY2680424400CE", lookback=1) is None


def test_unvolumed_bars_do_not_get_fake_weights() -> None:
    engine = IndicatorEngine()
    # Only the second bar carries volume, so it alone defines VWAP.
    value = engine._calculate_vwap([100.0, 200.0], [0, 50])

    assert value == pytest.approx(200.0)


def test_vwap_pro_prefers_the_exchange_reference() -> None:
    import inspect
    import re

    from nifty_scalper_bot.strategies.elite_strategies import vwap_pro

    source = inspect.getsource(vwap_pro.VWAPProStrategy._evaluate_signal)
    exchange = source.index("exchange_vwap")
    session = source.index("session_vwap")
    rolling_match = re.search(r"indicators\.get\([\"']vwap[\"']\)", source)
    assert rolling_match is not None
    assert exchange < session < rolling_match.start()


def test_historical_session_vwap_uses_only_completed_bars_as_of_timestamp():
    symbol = "NFO:NIFTY2680424400CE"
    bars = [
        _session_bar(0, 100.0, 100),
        _session_bar(1, 100.0, 100),
        _session_bar(2, 180.0, 100),
    ]
    engine = _engine_with_bars(bars)
    assert engine.get_session_vwap_at(symbol, bars[1][0]) == pytest.approx(100.0)
    assert engine.get_session_vwap_at(symbol, bars[2][0]) == pytest.approx(380.0 / 3.0)
    assert engine.get_session_vwap(symbol) == pytest.approx(380.0 / 3.0)


def test_historical_session_vwap_fails_closed_without_opening_history():
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars([_session_bar(5, 100.0, 100)])
    assert engine.get_session_vwap_at(symbol, _session_bar(5, 100, 100)[0]) is None


def test_historical_session_vwap_requires_exact_finalized_target_bar():
    symbol = "NFO:NIFTY2680424400CE"
    first = _session_bar(0, 100.0, 100)
    second = _session_bar(1, 200.0, 300)
    engine = _engine_with_bars([first])
    engine.update_price(
        symbol,
        {"open": 200, "high": 200, "low": 200, "close": 200},
        volume=300,
        timestamp=second[0],
        is_complete=False,
    )
    assert engine.get_session_vwap_at(symbol, second[0]) is None
    assert engine.get_session_vwap_at(symbol, second[0] + timedelta(minutes=1)) is None
    assert engine.get_session_vwap_at(symbol, first[0]) == pytest.approx(100)


def test_historical_session_vwap_rejects_missing_intermediate_minute():
    symbol = "NFO:NIFTY2680424400CE"
    bars = [_session_bar(0, 100.0, 100), _session_bar(2, 200.0, 100)]
    engine = _engine_with_bars(bars)

    assert engine.get_session_vwap_at(symbol, bars[-1][0]) is None


def test_historical_session_vwap_rejects_unfinished_intermediate_minute():
    symbol = "NFO:NIFTY2680424400CE"
    first = _session_bar(0, 100.0, 100)
    last = _session_bar(2, 200.0, 100)
    engine = _engine_with_bars([first])
    engine.update_price(
        symbol,
        {"open": 170, "high": 170, "low": 170, "close": 170},
        volume=400,
        timestamp=_session_bar(1, 170.0, 400)[0],
        is_complete=False,
        is_provisional=True,
    )
    engine.update_price(
        symbol,
        {"open": 200, "high": 200, "low": 200, "close": 200},
        volume=100,
        timestamp=last[0],
    )

    assert engine.get_session_vwap_at(symbol, last[0]) is None


def test_historical_session_vwap_rejects_subminute_intermediate_candle():
    symbol = "NFO:NIFTY2680424400CE"
    first, last = _session_bar(0, 100.0, 100), _session_bar(2, 200.0, 100)
    engine = _engine_with_bars([first])
    engine.update_price(
        symbol,
        {"open": 160, "high": 160, "low": 160, "close": 160},
        volume=300,
        timestamp=_session_bar(1, 160.0, 300)[0] + timedelta(seconds=30),
    )
    engine.update_price(
        symbol,
        {"open": 200, "high": 200, "low": 200, "close": 200},
        volume=100,
        timestamp=last[0],
    )

    assert engine.get_session_vwap_at(symbol, last[0]) is None


def test_historical_session_vwap_preserves_complete_zero_volume_minutes():
    symbol = "NFO:NIFTY2680424400CE"
    bars = [
        _session_bar(0, 100.0, 100),
        _session_bar(1, 160.0, 0),
        _session_bar(2, 200.0, 100),
    ]
    engine = _engine_with_bars(bars)

    assert engine.get_session_vwap_at(symbol, bars[-1][0]) == pytest.approx(150.0)


def test_rolling_vwap_does_not_use_only_provisional_bars():
    symbol = "NFO:NIFTY2680424400CE"
    engine = IndicatorEngine()
    for minute in range(3):
        stamp, price, volume = _session_bar(minute, 100.0 + minute, 100)
        engine.update_price(
            symbol,
            {"open": price, "high": price, "low": price, "close": price},
            volume=volume,
            timestamp=stamp,
            is_complete=False,
            is_provisional=True,
        )
    assert engine.get_vwap(symbol) is None


@pytest.mark.parametrize("minutes", [(5, 6, 7, 8, 9), (0, 1, 3, 4, 5)])
def test_session_vwap_slope_rejects_incomplete_session_history(minutes) -> None:
    engine = _engine_with_bars([_session_bar(i, 100.0 + i, 100) for i in minutes])
    assert engine.get_session_vwap_slope("NFO:NIFTY2680424400CE") is None


def test_session_vwap_slope_rejects_unfinished_intermediate_candle() -> None:
    symbol = "NFO:NIFTY2680424400CE"
    engine = _engine_with_bars([_session_bar(0, 100.0, 100)])
    for i in range(1, 6):
        stamp, price, volume = _session_bar(i, 100.0 + i, 100)
        engine.update_price(
            symbol,
            price,
            volume=volume,
            timestamp=stamp,
            is_complete=i != 2,
        )
    assert engine.get_session_vwap_slope(symbol) is None
