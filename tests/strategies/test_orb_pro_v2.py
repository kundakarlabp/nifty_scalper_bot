from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    ORBProStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import ORBProStrategy

FUTURE = "NFO:NIFTY26SEPFUT"
SPOT = "NSE:NIFTY"
CE = "NFO:NIFTY26SEP24050CE"
PE = "NFO:NIFTY26SEP24050PE"
SESSION_OPEN = datetime(2026, 9, 1, 3, 45, tzinfo=timezone.utc)  # 09:15 IST


class _IndicatorEngine:
    def __init__(self, rows_by_symbol: dict[str, list[dict[str, object]]]) -> None:
        self.rows_by_symbol = rows_by_symbol

    def get_history(
        self,
        symbol: str,
        count: int | None = None,
        *,
        field: str = "close",
    ) -> list[object]:
        rows = list(self.rows_by_symbol.get(symbol, []))
        if count is not None:
            rows = rows[-count:]
        if field == "bars":
            return rows
        return [float(row["close"]) for row in rows]


def _bar(
    minute: int,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float = 1_000.0,
) -> dict[str, object]:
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


def _opening_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for minute in range(15):
        rows.append(
            _bar(
                minute,
                open_=24_000.0,
                high=24_020.0 if minute == 8 else 24_012.0,
                low=23_980.0 if minute == 4 else 23_992.0,
                close=24_000.0,
            )
        )
    return rows


def _base_indicators(side: str, latest_ts: datetime) -> dict[str, object]:
    return {
        "history_count": 100,
        "open": 48.0,
        "high": 52.0,
        "low": 47.0,
        "close": 51.0,
        "atr": 4.0,
        "volume": 2_000.0,
        "avg_volume": 1_000.0,
        "underlying_direction_bias": side,
        "direction_bias": side,
        "regime": "TREND_UP" if side == "CE" else "TREND_DOWN",
        "spread_pct": 0.3,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "stale_data_used": False,
        "futures_symbol": FUTURE,
        "spot_symbol": SPOT,
        "futures_vwap_slope": 1.0 if side == "CE" else -1.0,
        "latest_bar_ts": latest_ts.timestamp(),
        # Deliberately contradictory legacy option-premium ORB. V2 must ignore it.
        "orb_ready": True,
        "orb_high": 105.0,
        "orb_low": 95.0,
    }


def _strategy(
    rows_by_symbol: dict[str, list[dict[str, object]]], *, orb_minutes: int = 15
) -> ORBProStrategy:
    return ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=orb_minutes),
        indicator_engine=_IndicatorEngine(rows_by_symbol),
    )


def test_orb_does_not_require_legacy_option_opening_range_indicators() -> None:
    required = _strategy({}).get_required_indicators()

    assert {"orb_high", "orb_low", "orb_ready"}.isdisjoint(required)


def test_orb_uses_configured_futures_opening_range_not_option_premium(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["futures_price"] = 24_030.0

    signal = strategy.generate_signal(CE, indicators, 50.0)

    assert signal is not None
    assert signal.symbol == CE
    assert signal.metadata["opening_range_source"] == "futures"
    assert signal.metadata["opening_range_high"] == 24_020.0
    assert signal.metadata["opening_range_low"] == 23_980.0
    assert signal.metadata["orb_window_minutes"] == 15
    assert "legacy_option_orb_high" not in signal.metadata
    assert "legacy_option_orb_low" not in signal.metadata
    assert "legacy_option_orb_ready" not in signal.metadata
    assert signal.metadata["signal_domain"] == "NIFTY_FUTURES"
    assert signal.stop_loss is not None and 0 < signal.stop_loss < 50.0
    assert signal.take_profit is not None and signal.take_profit > 50.0


def test_same_completed_breakout_bar_cannot_vote_twice(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["futures_price"] = 24_030.0

    assert strategy.generate_signal(CE, indicators, 50.0) is not None
    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"


def test_orb_frequency_is_restart_deterministic_after_prior_emission(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MAX_EVENTS_PER_SIDE", "1")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    continuous = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )
    first = _base_indicators("CE", rows[-1]["timestamp"])

    assert continuous.generate_signal(CE, first, 50.0) is not None

    # Return inside the range to close the first structural event.
    rows.append(
        _bar(
            16,
            open_=24_018.0,
            high=24_019.0,
            low=24_010.0,
            close=24_015.0,
            volume=1_000.0,
        )
    )
    reset = _base_indicators("CE", rows[-1]["timestamp"])
    assert continuous.generate_signal(CE, reset, 50.0) is None

    # A second independent breakout must not depend on whether the process
    # restarted between the two setups.
    rows.append(
        _bar(
            17,
            open_=24_015.0,
            high=24_038.0,
            low=24_014.0,
            close=24_034.0,
            volume=3_000.0,
        )
    )
    second = _base_indicators("CE", rows[-1]["timestamp"])
    restarted = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )

    continuous_signal = continuous.generate_signal(CE, second, 50.0)
    restarted_signal = restarted.generate_signal(CE, second, 50.0)

    assert continuous_signal is not None
    assert restarted_signal is not None
    continuous_setup_id = continuous_signal.metadata["setup_id"]
    restarted_setup_id = restarted_signal.metadata["setup_id"]
    assert continuous_setup_id == restarted_setup_id


def test_retest_must_follow_breakout_before_retest_branch_votes(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )
    first = _base_indicators("CE", rows[-1]["timestamp"])
    first["futures_price"] = 24_030.0

    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    second = _base_indicators("CE", rows[-1]["timestamp"])
    second["futures_price"] = 24_021.0
    signal = strategy.generate_signal(CE, second, 50.0)

    assert signal is not None
    assert signal.metadata["entry_branch"] == "retest"
    assert signal.metadata["retest_confirmed"] is True
    assert signal.metadata["breakout_timestamp"] != signal.metadata["retest_timestamp"]
    assert signal.metadata["underlying_volume_ratio"] > 1.2
    assert signal.metadata["underlying_current_volume_ratio"] < 1.2
    assert signal.metadata["underlying_penetration_atr"] >= 0.2
    assert signal.metadata["underlying_current_penetration_atr"] < 0.2


def test_retest_cannot_rescue_low_participation_breakout(monkeypatch, caplog) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=900.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )

    first = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=4_000.0,
        )
    )
    second = _base_indicators("CE", rows[-1]["timestamp"])

    with caplog.at_level("INFO"):
        assert strategy.generate_signal(CE, second, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_structural_contract_not_passed"
    assert strategy.last_structural_failure_reasons == (
        "underlying_volume_confirmation",
    )
    assert any(
        "ORB_STRUCTURAL_EVIDENCE_REJECTED" in record.getMessage()
        and "underlying_volume_confirmation" in record.getMessage()
        for record in caplog.records
    )


def test_retest_tolerance_stays_anchored_to_breakout_volatility(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )

    first = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    # A large upper wick inflates the later ATR. Its low is still too far above
    # the boundary to be a retest under the breakout-time tolerance.
    rows.append(
        _bar(
            16,
            open_=24_028.0,
            high=24_300.0,
            low=24_025.0,
            close=24_030.0,
            volume=400.0,
        )
    )
    second = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, second, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    rows.append(
        _bar(
            17,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    third = _base_indicators("CE", rows[-1]["timestamp"])
    signal = strategy.generate_signal(CE, third, 50.0)

    assert signal is not None
    assert signal.metadata["entry_branch"] == "retest"


def test_missed_prior_retest_cannot_be_replayed_on_later_bar(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )
    first = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    # Minute 16 is a valid first retest, but the strategy is not evaluated on it.
    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    rows.append(
        _bar(
            17,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    later = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, later, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_retest_missed"


def test_missed_prior_invalidation_blocks_later_retest(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    engine = _IndicatorEngine({FUTURE: rows})
    strategy = ORBProStrategy(
        ORBProStrategyConfig(orb_minutes=15),
        indicator_engine=engine,
    )
    first = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"

    # Minute 16 invalidates the breakout while the strategy is not evaluated.
    rows.append(
        _bar(
            16,
            open_=24_018.0,
            high=24_020.0,
            low=24_006.0,
            close=24_010.0,
            volume=400.0,
        )
    )
    rows.append(
        _bar(
            17,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    later = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, later, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_breakout_invalidated"


def test_option_premium_breakout_without_underlying_breakout_does_not_vote(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_000.0,
            high=24_015.0,
            low=23_995.0,
            close=24_010.0,
            volume=2_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators.update({"close": 120.0, "high": 121.0, "futures_price": 24_010.0})

    assert strategy.generate_signal(CE, indicators, 120.0) is None
    assert strategy.last_no_vote_reason == "no_fresh_underlying_breakout"


def test_pe_breakout_keeps_long_option_stop_below_entry(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=23_990.0,
            high=23_992.0,
            low=23_955.0,
            close=23_962.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("PE", rows[-1]["timestamp"])
    indicators["futures_price"] = 23_962.0

    signal = strategy.generate_signal(PE, indicators, 48.0)

    assert signal is not None
    assert signal.stop_loss is not None and 0 < signal.stop_loss < 48.0
    assert signal.take_profit is not None and signal.take_profit > 48.0
    assert signal.metadata["underlying_invalidation"] > 23_962.0
    assert signal.metadata["breakout_side"] == "PE"


def test_futures_unavailable_does_not_use_non_traded_spot_volume(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    for row in rows:
        row["volume"] = 0.0
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=0.0,
        )
    )
    strategy = _strategy({SPOT: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["futures_price"] = None
    indicators["spot_price"] = 24_030.0

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


def test_prior_session_volume_cannot_dilute_current_breakout_participation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    prior_session = []
    for minute in range(5):
        row = _bar(
            minute,
            open_=23_900.0,
            high=23_910.0,
            low=23_890.0,
            close=23_900.0,
            volume=100_000.0,
        )
        row["timestamp"] = row["timestamp"] - timedelta(days=1)
        prior_session.append(row)

    rows = [*prior_session, *_opening_rows()]
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    signal = strategy.generate_signal(
        CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
    )

    assert signal is not None
    assert signal.metadata["underlying_volume_ratio"] == pytest.approx(3.0)
    assert (
        signal.metadata["underlying_volume_ratio_basis"]
        == "same_session_prior_completed_bars"
    )


def test_short_orb_atr_ignores_previous_session_gap(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    prior_session = []
    for minute in range(10):
        row = _bar(
            minute,
            open_=23_000.0,
            high=23_005.0,
            low=22_995.0,
            close=23_000.0,
        )
        row["timestamp"] = row["timestamp"] - timedelta(days=1)
        prior_session.append(row)

    rows = [*prior_session, *_opening_rows()[:5]]
    rows.append(
        _bar(
            5,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows}, orb_minutes=5)
    signal = strategy.generate_signal(
        CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
    )

    assert signal is not None
    assert signal.metadata["underlying_atr"] < 50.0
    assert signal.metadata["underlying_atr_basis"] == "same_session_completed_bars"


def test_late_breakout_outside_orb_entry_lifetime_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MAX_ENTRY_MINUTES_AFTER_RANGE", "120")
    rows = _opening_rows()
    rows.append(_bar(164, open_=24_000.0, high=24_015.0, low=23_995.0, close=24_010.0))
    rows.append(
        _bar(
            165,
            open_=24_010.0,
            high=24_040.0,
            low=24_008.0,
            close=24_035.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["futures_price"] = 24_035.0

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_entry_window_expired"


@pytest.mark.parametrize("missing_minute", [0, 8, 14])
def test_incomplete_opening_range_cannot_generate_breakout(
    monkeypatch, missing_minute
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.pop(missing_minute)
    # A duplicate must not disguise a missing minute as fifteen complete bars.
    rows.append(dict(rows[1]))
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})

    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


def test_incomplete_futures_range_cannot_be_rescued_by_spot_index(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    futures_rows = _opening_rows()
    spot_rows = [dict(row) for row in futures_rows]
    breakout = _bar(
        15,
        open_=24_008.0,
        high=24_034.0,
        low=24_006.0,
        close=24_030.0,
        volume=3_000.0,
    )
    futures_rows.append(breakout)
    spot_rows.append({**breakout, "volume": 0.0})
    strategy = _strategy({FUTURE: futures_rows[1:], SPOT: spot_rows})

    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", breakout["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


@pytest.mark.parametrize("orb_minutes", [5, 10, 15])
def test_opening_range_backfill_restores_same_bar_evaluation(
    monkeypatch, orb_minutes
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()[:orb_minutes]
    missing = rows.pop(0)
    rows.append(
        _bar(
            orb_minutes,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows}, orb_minutes=orb_minutes)
    indicators = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    rows.insert(0, missing)
    signal = strategy.generate_signal(CE, indicators, 50.0)

    assert signal is not None
    assert signal.metadata["opening_range_complete"] is True
    assert signal.metadata["orb_window_minutes"] == orb_minutes


def test_missing_post_range_minute_cannot_create_fresh_orb_breakout(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(_bar(15, open_=24_002.0, high=24_012.0, low=23_998.0, close=24_010.0))
    rows.append(
        _bar(
            17,
            open_=24_010.0,
            high=24_044.0,
            low=24_008.0,
            close=24_040.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_post_range_data_gap"

    # History backfill may make the same latest completed bar eligible.
    rows.insert(
        -1,
        _bar(16, open_=24_010.0, high=24_016.0, low=24_006.0, close=24_011.0),
    )
    recovered = strategy.generate_signal(CE, indicators, 50.0)
    assert recovered is not None
    assert recovered.metadata["entry_branch"] == "momentum"


def test_missing_bar_between_orb_breakout_and_retest_is_not_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    rows.append(
        _bar(
            17,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    result = strategy.generate_signal(
        CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
    )

    assert result is None
    assert strategy.last_no_vote_reason == "orb_post_range_data_gap"


def test_impossible_futures_breakout_candle_never_authorizes_orb(monkeypatch) -> None:
    """A close above the quoted high cannot be breakout confirmation."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    impossible = _bar(
        15,
        open_=24_008.0,
        high=23_990.0,
        low=24_006.0,
        close=24_030.0,
        volume=3_000.0,
    )
    rows.append(impossible)
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", impossible["timestamp"])

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


def test_orb_does_not_use_futures_bar_ahead_of_option_observation(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    option_timestamp = rows[-1]["timestamp"]
    rows.append(_bar(16, open_=24_030.0, high=24_042.0, low=24_025.0, close=24_035.0))
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", option_timestamp)

    signal = strategy.generate_signal(CE, indicators, 50.0)
    assert signal is not None
    assert signal.metadata["breakout_timestamp"] == option_timestamp.timestamp()
    assert signal.metadata["underlying_entry"] == 24_030.0


def test_orb_does_not_trade_using_future_breakout_before_option_bar(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-2]["timestamp"])

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


def test_orb_allows_same_bar_retry_after_direction_context_recovers(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["underlying_direction_bias"] = "PE"
    indicators["direction_bias"] = "PE"

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    indicators["underlying_direction_bias"] = "CE"
    indicators["direction_bias"] = "CE"
    assert strategy.generate_signal(CE, indicators, 50.0) is not None


def test_orb_uses_entry_acceptance_not_preliminary_signal_to_consume_setup(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    signal = strategy.generate_signal(CE, indicators, 50.0)
    assert signal is not None
    key = ("2026-09-01", FUTURE, "CE")
    assert strategy._events[key]["status"] == "AWAITING_RETEST"

    strategy.notify_entry_accepted("PE", setup_id=signal.metadata["setup_id"])
    strategy.notify_entry_accepted("CE", setup_id="different-setup")
    assert strategy._events[key]["status"] == "AWAITING_RETEST"
    strategy.notify_entry_accepted("CE", setup_id=signal.metadata["setup_id"])
    assert strategy._events[key]["status"] == "EMITTED"


@pytest.mark.parametrize("invalid_anchor", ["not-a-timestamp", float("inf")])
def test_orb_invalid_explicit_option_timestamp_cannot_bypass_causality(
    monkeypatch, invalid_anchor
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["latest_bar_ts"] = invalid_anchor

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


@pytest.mark.parametrize("duplicate_minute", [0, 8, 15])
def test_orb_rejects_duplicate_completed_futures_minute(monkeypatch, duplicate_minute):
    """A complete timestamp set is not sufficient if a minute is duplicated."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    rows.insert(duplicate_minute + 1, dict(rows[duplicate_minute]))
    strategy = _strategy({FUTURE: rows})

    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"


@pytest.mark.parametrize(
    ("unavailable", "reason"),
    [
        ({"context_fresh": False}, "underlying_context_stale"),
        ({"futures_vwap_slope": None}, "orb_futures_vwap_slope_unavailable"),
    ],
)
def test_orb_retries_same_bar_after_required_context_recovers(
    monkeypatch, unavailable, reason
):
    """Temporary missing context must not permanently consume a valid breakout."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators.update(unavailable)

    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == reason

    indicators["context_fresh"] = True
    indicators["futures_vwap_slope"] = 1.0
    assert strategy.generate_signal(CE, indicators, 50.0) is not None
    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"


@pytest.mark.parametrize("premium", [0.05, float("nan"), float("inf"), float("-inf")])
def test_orb_does_not_emit_non_executable_option_premium(monkeypatch, premium) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})

    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), premium
        )
        is None
    )
    # The shared EliteStrategy guard already rejects a negative premium before
    # ORB can record its own no-vote reason.
    if premium != float("-inf"):
        assert strategy.last_no_vote_reason == "stale_or_invalid_data"


@pytest.mark.parametrize("side, symbol", [("CE", CE), ("PE", PE)])
def test_orb_target_uses_actual_capped_stop_distance(monkeypatch, side, symbol) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    if side == "CE":
        rows.append(
            _bar(
                15,
                open_=24_008.0,
                high=24_034.0,
                low=24_006.0,
                close=24_030.0,
                volume=3_000.0,
            )
        )
    else:
        rows.append(
            _bar(
                15,
                open_=23_992.0,
                high=23_994.0,
                low=23_960.0,
                close=23_965.0,
                volume=3_000.0,
            )
        )
    strategy = _strategy({FUTURE: rows})
    premium = 0.30

    signal = strategy.generate_signal(
        symbol, _base_indicators(side, rows[-1]["timestamp"]), premium
    )

    assert signal is not None
    assert 0.0 < signal.stop_loss < premium < signal.take_profit
    actual_distance = premium - signal.stop_loss
    assert actual_distance == pytest.approx(0.25)
    assert signal.metadata["premium_stop_distance"] == pytest.approx(actual_distance)
    assert (signal.take_profit - premium) / actual_distance == pytest.approx(
        signal.metadata["premium_target_rr"]
    )


@pytest.mark.parametrize("raw_atr", [float("nan"), float("inf"), "unavailable"])
def test_orb_ignores_nonfinite_optional_premium_atr(monkeypatch, raw_atr) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    indicators["atr"] = raw_atr
    signal = _strategy({FUTURE: rows}).generate_signal(CE, indicators, 50.0)

    assert signal is not None
    assert signal.stop_loss == pytest.approx(49.25)
    assert signal.take_profit == pytest.approx(51.35)


@pytest.mark.parametrize("bad_config", ["inf", "-inf", "nan"])
def test_orb_nonfinite_numeric_configuration_uses_safe_defaults(
    monkeypatch, bad_config
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    baseline = _strategy({FUTURE: rows}).generate_signal(CE, indicators, 50.0)
    assert baseline is not None

    monkeypatch.setenv("ORB_PREMIUM_STOP_ATR_MULT", bad_config)
    monkeypatch.setenv("ORB_TARGET_RR", bad_config)
    actual = _strategy({FUTURE: rows}).generate_signal(CE, indicators, 50.0)

    assert actual is not None
    assert actual.stop_loss == pytest.approx(baseline.stop_loss)
    assert actual.take_profit == pytest.approx(baseline.take_profit)


def test_orb_retest_retries_same_bar_after_slope_alignment_recovers(
    monkeypatch,
) -> None:
    """Dynamic slope may recover; breakout evidence and bar remain immutable."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    first = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, first, 50.0) is None
    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    context = _base_indicators("CE", rows[-1]["timestamp"])
    context["futures_vwap_slope"] = -1.0
    assert strategy.generate_signal(CE, context, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_futures_vwap_slope_not_aligned"
    key = ("2026-09-01", FUTURE, "CE")
    assert strategy._events[key]["status"] == "AWAITING_RETEST"
    # The transient retest is unconsumed, but the breakout remains consumed.
    assert strategy._last_bar_by_key[key] == rows[-2]["timestamp"]
    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"
    context["futures_vwap_slope"] = 1.0
    recovered = strategy.generate_signal(CE, context, 50.0)
    assert recovered is not None
    assert recovered.metadata["entry_branch"] == "retest"
    assert (
        recovered.metadata["breakout_timestamp"]
        < recovered.metadata["retest_timestamp"]
    )


def test_orb_wrong_slope_at_breakout_can_only_recover_with_later_retest(
    monkeypatch,
) -> None:
    """Do not manufacture a late same-bar momentum signal from recovered context."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    context = _base_indicators("CE", rows[-1]["timestamp"])
    context["futures_vwap_slope"] = -1.0
    assert strategy.generate_signal(CE, context, 50.0) is None
    key = ("2026-09-01", FUTURE, "CE")
    assert strategy._events[key]["status"] == "AWAITING_RETEST"
    context["futures_vwap_slope"] = 1.0
    assert strategy.generate_signal(CE, context, 50.0) is None
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"
    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    retest = _base_indicators("CE", rows[-1]["timestamp"])
    signal = strategy.generate_signal(CE, retest, 50.0)
    assert signal is not None
    assert signal.metadata["entry_branch"] == "retest"


@pytest.mark.parametrize(
    ("range_max", "target_rr", "expected_stage", "expected_reason"),
    [
        ("0.25", "1.8", "INVALIDATED", "orb_structural_evidence_rejected"),
        ("2.0", "1e308", "CONTRACT_REJECTED", "orb_invalid_premium_stop_geometry"),
    ],
)
def test_orb_momentum_rejection_uses_owning_stage(
    monkeypatch, range_max, target_rr, expected_stage, expected_reason
):
    from nifty_scalper_bot.strategies.elite_strategies import orb_pro

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "true")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", range_max)
    monkeypatch.setenv("ORB_TARGET_RR", target_rr)
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    observed = []
    monkeypatch.setattr(
        orb_pro,
        "transition_setup",
        lambda stage, **kw: observed.append((stage.value, kw["reason"])),
    )
    strategy = _strategy({FUTURE: rows})
    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    if expected_stage == "CONTRACT_REJECTED":
        assert observed[-1] == ("CONFIRMING", "orb_momentum_confirmation")
    else:
        assert observed[-1] == (expected_stage, expected_reason)
    assert strategy._events[("2026-09-01", FUTURE, "CE")]["status"] == expected_stage
    # The next completed bar closes any unused sibling retry.
    rows.append(_bar(16, open_=24_030.0, high=24_034.0, low=24_025.0, close=24_031.0))
    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "orb_event_inactive"
    assert observed[-1] == (expected_stage, expected_reason)


def test_orb_immutable_breakout_volume_failure_remains_terminal(
    monkeypatch,
) -> None:
    """A slope recovery cannot override inadequate breakout participation."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=900.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    context = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, context, 50.0) is None
    assert "underlying_volume_confirmation" in strategy.last_structural_failure_reasons
    key = ("2026-09-01", FUTURE, "CE")
    assert strategy._events[key]["status"] == "INVALIDATED"
    context["futures_vwap_slope"] = 1.0
    assert strategy.generate_signal(CE, context, 50.0) is None
    assert strategy._events[key]["status"] == "INVALIDATED"


def test_first_post_range_futures_bar_evaluated_once_across_strike_rotation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    strategy = _strategy({FUTURE: rows})
    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "underlying_orb_not_ready"

    breakout = _bar(
        15,
        open_=24_008.0,
        high=24_034.0,
        low=24_006.0,
        close=24_030.0,
        volume=3_000.0,
    )
    rows.append(breakout)
    indicators = _base_indicators("CE", breakout["timestamp"])
    assert strategy.generate_signal(CE, indicators, 50.0) is not None
    rotated_ce = CE[:-7] + "24100CE"
    assert strategy.generate_signal(rotated_ce, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"
    assert len(strategy._last_bar_by_key) == 1

    # A genuinely new completed futures minute permits one new evaluation,
    # but cannot replay the already-emitted breakout.
    next_bar = _bar(
        16,
        open_=24_030.0,
        high=24_036.0,
        low=24_026.0,
        close=24_032.0,
        volume=1_200.0,
    )
    rows.append(next_bar)
    next_indicators = _base_indicators("CE", next_bar["timestamp"])
    assert strategy.generate_signal(rotated_ce, next_indicators, 50.0) is None
    assert strategy.generate_signal(CE, next_indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"
    assert len(strategy._last_bar_by_key) == 1


def test_delayed_option_bar_cannot_rewind_orb_consumed_minute(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(15, open_=24_008, high=24_034, low=24_006, close=24_030, volume=3_000)
    )
    strategy = _strategy({FUTURE: rows})
    first = _base_indicators("CE", rows[-1]["timestamp"])
    signal = strategy.generate_signal(CE, first, 50.0)
    assert signal is not None
    strategy.notify_entry_accepted("CE", setup_id=signal.metadata["setup_id"])
    rows.append(
        _bar(16, open_=24_030, high=24_036, low=24_026, close=24_032, volume=1_200)
    )
    current = _base_indicators("CE", rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, current, 50.0) is None
    key = ("2026-09-01", FUTURE, "CE")
    latest = strategy._last_bar_by_key[key]
    assert strategy.generate_signal(CE, first, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_out_of_order"
    assert strategy._last_bar_by_key[key] == latest
    assert strategy._events[key]["status"] == "EMITTED"
    assert strategy.generate_signal(CE, current, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("return_inside", [True, False])
@pytest.mark.parametrize("terminal_status", ["EMITTED", "CONTRACT_REJECTED"])
def test_orb_consumed_breakout_releases_after_skipped_inside_bar(
    monkeypatch, side: str, return_inside: bool, terminal_status: str
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "true")

    def mirror(bar: dict[str, object]) -> dict[str, object]:
        if side == "CE":
            return bar
        return {
            **bar,
            "open": 48000 - float(bar["open"]),
            "high": 48000 - float(bar["low"]),
            "low": 48000 - float(bar["high"]),
            "close": 48000 - float(bar["close"]),
        }

    rows = [mirror(bar) for bar in _opening_rows()]
    rows.append(
        mirror(_bar(15, open_=24008, high=24034, low=24006, close=24030, volume=3000))
    )
    strategy = _strategy({FUTURE: rows})
    symbol = CE if side == "CE" else PE
    if terminal_status == "CONTRACT_REJECTED":
        monkeypatch.setenv("ORB_TARGET_RR", "1e308")
    first = strategy.generate_signal(
        symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
    )
    if terminal_status == "EMITTED":
        assert first is not None
        strategy.notify_entry_accepted(side, setup_id=first.metadata["setup_id"])
    else:
        assert first is None
        monkeypatch.setenv("ORB_TARGET_RR", "1.8")
    key = ("2026-09-01", FUTURE, side)
    assert strategy._events[key]["status"] == terminal_status
    first_breakout = strategy._events[key]["breakout_timestamp"]

    # The runner does not evaluate the option on this completed underlying bar.
    if return_inside:
        middle = _bar(16, open_=24018, high=24019, low=24010, close=24015)
    else:
        middle = _bar(16, open_=24030, high=24034, low=24021, close=24021)
    rows.append(mirror(middle))
    rows.append(
        mirror(
            _bar(
                17,
                open_=24015 if return_inside else 24021,
                high=24038,
                low=24014 if return_inside else 24021,
                close=24034,
                volume=3000,
            )
        )
    )
    second = strategy.generate_signal(
        symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
    )
    if return_inside:
        assert second is not None
        assert second.metadata["breakout_timestamp"] != first_breakout.timestamp()
        assert (
            second.metadata["breakout_timestamp"] == rows[-1]["timestamp"].timestamp()
        )
    else:
        assert second is None
        assert strategy.last_no_vote_reason == (
            "orb_event_already_emitted"
            if terminal_status == "EMITTED"
            else "orb_event_inactive"
        )


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("prior_retest", [False, True])
def test_orb_new_breakout_parity_after_skipped_old_resolution(
    monkeypatch, side: str, prior_retest: bool
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "true")

    def mirror(bar: dict[str, object]) -> dict[str, object]:
        if side == "CE":
            return bar
        return {
            **bar,
            "open": 48000 - float(bar["open"]),
            "high": 48000 - float(bar["low"]),
            "low": 48000 - float(bar["high"]),
            "close": 48000 - float(bar["close"]),
        }

    rows = [mirror(bar) for bar in _opening_rows()]
    rows.append(
        mirror(_bar(15, open_=24014, high=24034, low=24012, close=24030, volume=900))
    )
    continuous = _strategy({FUTURE: rows})
    skipped = _strategy({FUTURE: rows})
    symbol = CE if side == "CE" else PE
    first = _base_indicators(side, rows[-1]["timestamp"])
    assert continuous.generate_signal(symbol, first, 50.0) is None
    assert skipped.generate_signal(symbol, first, 50.0) is None
    assert skipped.last_no_vote_reason == "awaiting_orb_retest"

    if prior_retest:
        rows.append(
            mirror(
                _bar(16, open_=24024, high=24026, low=24019, close=24021, volume=400)
            )
        )
        vote = continuous.generate_signal(
            symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
        )
        if vote is not None:
            continuous.notify_entry_accepted(side, setup_id=vote.metadata["setup_id"])
    inside_minute = 17 if prior_retest else 16
    rows.append(
        mirror(
            _bar(
                inside_minute,
                open_=24018,
                high=24020,
                low=24000,
                close=24008,
                volume=400,
            )
        )
    )
    assert (
        continuous.generate_signal(
            symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
        )
        is None
    )

    rows.append(
        mirror(
            _bar(
                inside_minute + 1,
                open_=24008,
                high=24042,
                low=24006,
                close=24038,
                volume=3000,
            )
        )
    )
    last = _base_indicators(side, rows[-1]["timestamp"])
    reference = continuous.generate_signal(symbol, last, 50.0)
    candidate = skipped.generate_signal(symbol, last, 50.0)
    assert reference is not None
    assert candidate is not None
    assert candidate.metadata["setup_id"] == reference.metadata["setup_id"]
    assert candidate.metadata["breakout_timestamp"] == rows[-1]["timestamp"].timestamp()


@pytest.mark.parametrize("skip_inside", [False, True])
@pytest.mark.parametrize("inside_reset", [False, True])
@pytest.mark.parametrize("side", ["CE", "PE"])
def test_orb_expiry_on_inside_bar_does_not_lock_fresh_breakout(
    monkeypatch, skip_inside: bool, inside_reset: bool, side: str
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "true")
    monkeypatch.setenv("ORB_BREAKOUT_MAX_AGE_SECONDS", "60")

    def mirror(bar: dict[str, object]) -> dict[str, object]:
        if side == "CE":
            return bar
        return {
            **bar,
            "open": 48000 - float(bar["open"]),
            "high": 48000 - float(bar["low"]),
            "low": 48000 - float(bar["high"]),
            "close": 48000 - float(bar["close"]),
        }

    rows = [mirror(bar) for bar in _opening_rows()]
    rows.append(
        mirror(_bar(15, open_=24014, high=24034, low=24012, close=24030, volume=900))
    )
    strategy = _strategy({FUTURE: rows})
    symbol = CE if side == "CE" else PE
    assert (
        strategy.generate_signal(
            symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "awaiting_orb_retest"
    rows.append(
        mirror(_bar(16, open_=24030, high=24042, low=24026, close=24034, volume=500))
    )
    assert (
        strategy.generate_signal(
            symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    middle = (
        _bar(17, open_=24018, high=24020, low=24000, close=24008, volume=400)
        if inside_reset
        else _bar(17, open_=24034, high=24038, low=24021, close=24025, volume=400)
    )
    rows.append(mirror(middle))
    if not skip_inside:
        assert (
            strategy.generate_signal(
                symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
            )
            is None
        )
        assert strategy.last_no_vote_reason == "orb_breakout_expired"
    current = (
        _bar(18, open_=24008, high=24042, low=24006, close=24038, volume=3000)
        if inside_reset
        else _bar(18, open_=24025, high=24042, low=24023, close=24038, volume=3000)
    )
    rows.append(mirror(current))
    candidate = strategy.generate_signal(
        symbol, _base_indicators(side, rows[-1]["timestamp"]), 50.0
    )
    if inside_reset:
        assert candidate is not None
        assert (
            candidate.metadata["breakout_timestamp"]
            == rows[-1]["timestamp"].timestamp()
        )
    else:
        assert candidate is None
        assert strategy.last_no_vote_reason == (
            "orb_breakout_expired" if skip_inside else "orb_event_inactive"
        )


def test_orb_contract_geometry_failure_allows_one_alternative_same_bar_retry(
    monkeypatch,
) -> None:
    """One contract's invalid premium geometry must not block a valid sibling strike."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    rotated_ce = CE[:-7] + "24100CE"
    third_ce = CE[:-7] + "24150CE"

    # Overflowing finite quote fails only the contract-local premium geometry check.
    assert strategy.generate_signal(CE, indicators, 1.79e308) is None
    assert strategy.last_no_vote_reason == "orb_invalid_premium_stop_geometry"

    # Re-evaluating the failed contract stays blocked on the same bar.
    assert strategy.generate_signal(CE, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"

    # A healthy sibling strike can still evaluate the valid underlying breakout once.
    sibling = strategy.generate_signal(rotated_ce, indicators, 50.0)
    assert sibling is not None
    assert sibling.symbol == rotated_ce
    assert sibling.metadata["entry_branch"] == "momentum"

    # No second contract may emit from the same breakout bar after sibling succeeds.
    assert strategy.generate_signal(third_ce, indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"


def test_orb_retest_contract_geometry_failure_allows_one_alternative_retest_retry(
    monkeypatch,
) -> None:
    """A contract-local geometry failure on retest keeps the retest for a sibling."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_MOMENTUM_BRANCH_ENABLED", "false")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_014.0,
            high=24_034.0,
            low=24_012.0,
            close=24_030.0,
            volume=1_600.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    assert (
        strategy.generate_signal(
            CE, _base_indicators("CE", rows[-1]["timestamp"]), 50.0
        )
        is None
    )
    rows.append(
        _bar(
            16,
            open_=24_024.0,
            high=24_026.0,
            low=24_019.0,
            close=24_021.0,
            volume=400.0,
        )
    )
    retest_indicators = _base_indicators("CE", rows[-1]["timestamp"])
    rotated_ce = CE[:-7] + "24100CE"
    third_ce = CE[:-7] + "24150CE"

    assert strategy.generate_signal(CE, retest_indicators, 1.79e308) is None
    assert strategy.last_no_vote_reason == "orb_invalid_premium_stop_geometry"

    conflict = {**retest_indicators, "futures_vwap_slope": -1.0}
    assert strategy.generate_signal(rotated_ce, conflict, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_futures_vwap_slope_not_aligned"

    sibling = strategy.generate_signal(rotated_ce, retest_indicators, 50.0)
    assert sibling is not None
    assert sibling.symbol == rotated_ce
    assert sibling.metadata["entry_branch"] == "retest"

    assert strategy.generate_signal(third_ce, retest_indicators, 50.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"


def test_orb_realistic_atm_rejection_selects_affordable_sibling_once(
    monkeypatch,
) -> None:
    """Realistic ATM wide-spread rejection selects one healthy sibling strike."""
    import nifty_scalper_bot.strategies.trade_selector as selector_module
    from nifty_scalper_bot.strategies.trade_selector import TradeCandidateSelector

    monkeypatch.setattr(selector_module, "expiry_theta_block", lambda: (False, "ok"))
    monkeypatch.setattr(selector_module, "midday_pause_block", lambda: (False, "ok"))
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    monkeypatch.setenv("NIFTY_LOT_SIZE", "65")

    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    strategy = _strategy({FUTURE: rows})
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    atm_ce = "NFO:NIFTY26SEP24000CE"
    sibling_ce = "NFO:NIFTY26SEP24100CE"

    # Realistic ATM option premium passes ORBPro and emits the shared setup_id.
    orb_signal = strategy.generate_signal(atm_ce, indicators, 120.0)
    assert orb_signal is not None
    assert orb_signal.stop_loss is not None
    assert orb_signal.stop_loss < 120.0 < orb_signal.take_profit

    # Downstream selector rejects ATM on wide spread and selects the tight sibling.
    selector = TradeCandidateSelector(
        min_option_premium=40.0,
        max_option_premium=650.0,
        max_tick_age_s=2.5,
        max_option_spread_pct=1.0,
        require_real_ticks_last_60s=2,
    )
    ranked = selector.select_ranked_candidates(
        direction_bias="CE",
        atm_strike=24000,
        snapshots=[
            {
                "symbol": atm_ce,
                "side": "CE",
                "strike": 24000,
                "bid": 117.0,
                "ask": 120.0,  # >2.5% spread: rejected
                "ltp": 118.5,
                "tick_age_ms": 100.0,
                "real_ticks_last_60s": 5,
                "atr_option": 4.0,
            },
            {
                "symbol": sibling_ce,
                "side": "CE",
                "strike": 24100,
                "bid": 64.9,
                "ask": 65.0,  # ~0.15% spread: eligible
                "ltp": 64.95,
                "tick_age_ms": 100.0,
                "real_ticks_last_60s": 5,
                "atr_option": 3.0,
            },
        ],
        gross_rr=1.8,
    )
    assert [c.symbol for c in ranked] == [sibling_ce]
    # Underlying breakout remains locked against duplicate same-bar ORB emissions.
    assert strategy.generate_signal(sibling_ce, indicators, 65.0) is None
    assert strategy.last_no_vote_reason == "orb_bar_already_evaluated"
    strategy.notify_entry_accepted("CE", setup_id=orb_signal.metadata["setup_id"])
    assert strategy._events[("2026-09-01", FUTURE, "CE")]["status"] == "EMITTED"


def test_orb_retry_lifecycle_parity_and_shared_failure_clearing(
    monkeypatch,
) -> None:
    """Retry matches normal lifecycle status and clears metadata on terminal failure."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    rows = _opening_rows()
    rows.append(
        _bar(
            15,
            open_=24_008.0,
            high=24_034.0,
            low=24_006.0,
            close=24_030.0,
            volume=3_000.0,
        )
    )
    key = ("2026-09-01", FUTURE, "CE")
    indicators = _base_indicators("CE", rows[-1]["timestamp"])
    sibling_ce = CE[:-7] + "24100CE"
    third_ce = CE[:-7] + "24150CE"

    from nifty_scalper_bot.strategies import setup_lifecycle

    registry = setup_lifecycle.SetupLifecycleRegistry()
    monkeypatch.setattr(setup_lifecycle, "SETUP_LIFECYCLE", registry)
    # Case 1: temporary stale context preserves retry; sibling success matches normal.
    strat = _strategy({FUTURE: rows})
    assert strat.generate_signal(CE, indicators, 1.79e308) is None
    stale = {**indicators, "context_fresh": False}
    assert strat.generate_signal(sibling_ce, stale, 50.0) is None
    assert strat.last_no_vote_reason == "underlying_context_stale"
    assert strat._events[key].get("contract_retry_bar_ts") == rows[-1]["timestamp"]
    # Second untried contract also failing geometry stays tracked (per-symbol).
    assert strat.generate_signal(sibling_ce, indicators, 1.79e308) is None
    emitted = strat.generate_signal(third_ce, indicators, 50.0)
    assert emitted is not None
    assert strat._events[key]["status"] == "AWAITING_RETEST"
    assert "contract_retry_bar_ts" not in strat._events[key]
    strat.notify_entry_accepted("CE", setup_id=emitted.metadata["setup_id"])
    assert strat._events[key]["status"] == "EMITTED"
    accepted = registry.transition(
        setup_lifecycle.SetupStage.BROKER_ACCEPTED,
        strategy="ORBPro",
        setup_id=emitted.metadata["setup_id"],
        symbol=third_ce,
        side="CE",
    )
    assert accepted is not None and accepted.stage == "BROKER_ACCEPTED"
    assert accepted.symbol == third_ce
    # Subsequent bar outside range sees the exact same terminal status as normal emit.
    rows_next = [
        *rows,
        _bar(16, open_=24030, high=24035, low=24025, close=24032, volume=1000),
    ]
    strat._indicator_engine.rows_by_symbol[FUTURE] = rows_next
    assert (
        strat.generate_signal(
            third_ce, _base_indicators("CE", rows_next[-1]["timestamp"]), 50.0
        )
        is None
    )
    assert strat.last_no_vote_reason == "orb_event_already_emitted"

    # A slope conflict alone must neither emit nor consume this sibling.
    retry = _strategy({FUTURE: rows})
    assert retry.generate_signal(CE, indicators, 1.79e308) is None
    opposing_slope = {**indicators, "futures_vwap_slope": -1.0}
    assert retry.generate_signal(sibling_ce, opposing_slope, 50.0) is None
    assert retry.last_no_vote_reason == "orb_futures_vwap_slope_not_aligned"
    assert retry._events[key]["contract_retry_bar_ts"] == rows[-1]["timestamp"]
    assert retry.generate_signal(sibling_ce, indicators, 50.0) is not None
    assert retry.generate_signal(third_ce, indicators, 50.0) is None

    # Failed breakout volume is terminal even with a simultaneous slope gap.
    strat2 = _strategy({FUTURE: rows})
    assert strat2.generate_signal(CE, indicators, 1.79e308) is None
    strat2._events[key]["volume_ratio"] = 0.1
    assert strat2.generate_signal(sibling_ce, opposing_slope, 50.0) is None
    assert strat2.last_no_vote_reason == "orb_structural_contract_not_passed"
    assert "contract_retry_bar_ts" not in strat2._events[key]
    assert "contract_retry_branch" not in strat2._events[key]
    assert strat2._events[key]["status"] == "INVALIDATED"
