from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    SMCStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.smc_liquidity import SMCStrategy

FUTURES = "NFO:NIFTY26SEPFUT"
SPOT = "NSE:NIFTY"
CE = "NFO:NIFTY2690324100CE"
PE = "NFO:NIFTY2690324100PE"
START = datetime(2026, 9, 2, 3, 45, tzinfo=timezone.utc)


class FakeIndicatorEngine:
    def __init__(self, histories: dict[str, list[dict[str, Any]]]) -> None:
        self.histories = histories

    def get_history(
        self, symbol: str, count: int | None = None, *, field: str = "close"
    ):
        rows = list(self.histories.get(symbol, []))
        if count is not None:
            rows = rows[-count:]
        if field == "bars":
            return rows
        return [row["close"] for row in rows]


def _bar(
    minute: int,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float = 1000.0,
) -> dict[str, Any]:
    return {
        "timestamp": START + timedelta(minutes=minute),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "is_complete": True,
        "is_provisional": False,
    }


def _base_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for minute in range(30):
        center = 24000.0 + ((minute % 5) - 2) * 1.5
        rows.append(
            _bar(
                minute,
                open_=center - 1.0,
                high=center + 4.0,
                low=center - 4.0,
                close=center + 1.0,
                volume=1000.0,
            )
        )
    # Confirmed pivot low at minute 22 and pivot high at minute 25. Each has
    # two completed bars on either side before a later sweep can occur.
    rows[20] = _bar(20, open_=23991, high=23997, low=23988, close=23994)
    rows[21] = _bar(21, open_=23990, high=23996, low=23986, close=23992)
    rows[22] = _bar(22, open_=23988, high=23995, low=23980, close=23991)
    rows[23] = _bar(23, open_=23991, high=23999, low=23987, close=23996)
    rows[24] = _bar(24, open_=23996, high=24008, low=23992, close=24004)
    rows[25] = _bar(25, open_=24004, high=24020, low=23998, close=24008)
    rows[26] = _bar(26, open_=24008, high=24014, low=23999, close=24005)
    rows[27] = _bar(27, open_=24005, high=24012, low=23997, close=24001)
    rows[28] = _bar(28, open_=24001, high=24009, low=23995, close=24003)
    rows[29] = _bar(29, open_=24003, high=24010, low=23996, close=24002)
    return rows


def _indicators(side: str = "CE", **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "open": 100.0,
        "high": 104.0,
        "low": 98.0,
        "close": 102.0,
        "atr": 4.0,
        "history_count": 10,
        "history_resolved_count": 10,
        "option_history_count": 10,
        "direction_bias": side,
        "underlying_direction_bias": side,
        "futures_symbol": FUTURES,
        "spot_symbol": SPOT,
        "premium_reclaim": True,
        "bos_confirmed": True,
        "choch_confirmed": False,
        "retest_confirmed": True,
        "spread_pct": 0.4,
        "tradable_quote": True,
        "quote_depth_valid": True,
        "stale_data_used": False,
    }
    payload.update(overrides)
    return payload


def _strategy(rows: list[dict[str, Any]], **config_overrides: Any) -> SMCStrategy:
    config = SMCStrategyConfig(**config_overrides)
    return SMCStrategy(config, FakeIndicatorEngine({FUTURES: rows, SPOT: rows}))


def test_option_premium_sweep_cannot_replace_underlying_structure(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    strategy = _strategy(rows)
    indicators = _indicators(
        prior_swing_low=99.0,
        low=95.0,
        close=101.0,
        liquidity_sweep_confirmed=True,
        latest_bar_ts=rows[-1]["timestamp"],
    )

    assert strategy.generate_signal(CE, indicators, 102.0) is None
    assert strategy.last_no_vote_reason in {
        "underlying_no_liquidity_sweep",
        "smc_awaiting_sweep",
        "smc_awaiting_confirmation",
    }
    if strategy.last_no_vote_reason == "smc_awaiting_confirmation":
        recovered = strategy._events[(FUTURES, "CE")]
        assert recovered["recovered_from_history"] is True
        assert all(not key.startswith("premium_") for key in recovered)


def test_bullish_underlying_sweep_requires_later_confirmation_bar(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    engine = FakeIndicatorEngine({FUTURES: rows, SPOT: rows})
    strategy = SMCStrategy(SMCStrategyConfig(), engine)

    sweep = _bar(
        30,
        open_=23988.0,
        high=23991.0,
        low=23974.0,
        close=23984.0,
        volume=2400.0,
    )
    rows.append(sweep)
    first = strategy.generate_signal(
        CE,
        _indicators(latest_bar_ts=sweep["timestamp"]),
        102.0,
    )
    assert first is None
    assert strategy.last_no_vote_reason == "smc_awaiting_confirmation"

    confirm = _bar(
        31,
        open_=23984.0,
        high=23999.0,
        low=23982.0,
        close=23997.0,
        volume=2100.0,
    )
    rows.append(confirm)
    signal = strategy.generate_signal(
        CE,
        _indicators(latest_bar_ts=confirm["timestamp"]),
        103.0,
    )

    assert signal is not None
    assert signal.symbol == CE
    assert signal.metadata["trade_side"] == "CE"
    assert signal.metadata["structure_source"] == "futures"
    assert signal.metadata["source_domain"] == "underlying_price"
    assert signal.metadata["sweep_depth_points"] > 0
    assert signal.metadata["sweep_depth_atr"] > 0
    assert signal.metadata["reclaim_distance_points"] > 0
    assert signal.metadata["requires_independent_confirmation"] is True
    assert signal.metadata["confirmation_owner"] == "StrategyManager"
    assert "requires_orderflow_confirmation" not in signal.metadata
    assert "orderflow_confirmation_owner" not in signal.metadata
    assert signal.metadata["underlying_invalidation_level"] < 23974.0


@pytest.mark.parametrize("feature", ["bos", "choch"])
@pytest.mark.parametrize("mode", ["SHADOW", "LIVE"])
def test_opposite_side_option_structure_does_not_confirm_ce_sweep(
    monkeypatch, feature: str, mode: str
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", mode)
    rows = _base_rows()
    rows.append(
        _bar(
            30,
            open_=23988.0,
            high=23991.0,
            low=23974.0,
            close=23984.0,
            volume=2400.0,
        )
    )
    opposite = _strategy(rows)
    aligned = _strategy(rows)
    sweep_indicators = _indicators(latest_bar_ts=rows[-1]["timestamp"])
    assert opposite.generate_signal(CE, sweep_indicators, 102.0) is None
    assert aligned.generate_signal(CE, sweep_indicators, 102.0) is None

    rows.append(
        _bar(
            31,
            open_=23984.0,
            high=23999.0,
            low=23982.0,
            close=23997.0,
            volume=2100.0,
        )
    )
    features = {
        "latest_bar_ts": rows[-1]["timestamp"],
        "bos_confirmed": feature == "bos",
        "choch_confirmed": feature == "choch",
        "smc_enrichment_source": "strategy_manager_pre_strategy",
        f"{feature}_ts_epoch": rows[-1]["timestamp"].timestamp(),
    }
    opposite_vote = opposite.generate_signal(
        CE, _indicators(**features, **{f"{feature}_side": "PE"}), 103.0
    )
    aligned_vote = aligned.generate_signal(
        CE, _indicators(**features, **{f"{feature}_side": "CE"}), 103.0
    )

    assert opposite_vote is not None and aligned_vote is not None
    assert opposite_vote.metadata["structure_confirmed"] is False
    assert "structure_confirmation" not in opposite_vote.metadata["setup_reasons"]
    assert aligned_vote.metadata["structure_confirmed"] is True
    assert "structure_confirmation" in aligned_vote.metadata["setup_reasons"]


def test_tiny_one_tick_breach_is_not_accepted_as_liquidity_sweep(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    strategy = _strategy(rows)
    tiny = _bar(
        30,
        open_=23984.0,
        high=23989.0,
        low=23979.8,
        close=23982.0,
        volume=2500.0,
    )
    rows.append(tiny)

    assert (
        strategy.generate_signal(
            CE,
            _indicators(latest_bar_ts=tiny["timestamp"]),
            102.0,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_sweep_too_shallow"


def test_shallow_smc_sweep_needs_structural_or_volume_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, sweep_distance_points=0.5)
    sweep = _bar(
        30,
        open_=23984.0,
        high=23991.0,
        low=23979.4,
        close=23984.0,
        volume=1000.0,
    )
    rows.append(sweep)
    indicators = _indicators(
        latest_bar_ts=sweep["timestamp"],
        bos_confirmed=False,
        choch_confirmed=False,
        retest_confirmed=True,
        premium_reclaim=False,
    )
    assert strategy.generate_signal(CE, indicators, 102.0) is None
    rows.append(
        _bar(
            31,
            open_=23984.0,
            high=23999.0,
            low=23982.0,
            close=23997.0,
            volume=1000.0,
        )
    )
    indicators["latest_bar_ts"] = rows[-1]["timestamp"]
    assert strategy.generate_signal(CE, indicators, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_shallow_sweep_unconfirmed"


def test_sweep_that_is_too_deep_is_treated_as_break_not_liquidity_grab(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    strategy = _strategy(rows)
    breakdown = _bar(
        30,
        open_=23988.0,
        high=23990.0,
        low=23945.0,
        close=23984.0,
        volume=3000.0,
    )
    rows.append(breakdown)

    assert (
        strategy.generate_signal(
            CE,
            _indicators(latest_bar_ts=breakdown["timestamp"]),
            102.0,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_sweep_too_deep"


def test_configured_sweep_distance_is_used_as_normalized_threshold_cap(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    # A deliberately small cap proves the config is not dead: effective minimum
    # sweep depth cannot exceed this absolute point value even when ATR expands.
    strategy = _strategy(rows, sweep_distance_points=0.5)
    sweep = _bar(
        30,
        open_=23984.0,
        high=23990.0,
        low=23979.4,
        close=23982.0,
        volume=2400.0,
    )
    rows.append(sweep)

    assert (
        strategy.generate_signal(
            CE,
            _indicators(latest_bar_ts=sweep["timestamp"]),
            102.0,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_awaiting_confirmation"
    assert strategy.last_sweep_diagnostics["effective_min_sweep_points"] == 0.5


def test_equal_low_cluster_is_preferred_over_minor_recent_swing(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    rows[13] = _bar(13, open_=23990, high=23997, low=23986, close=23993)
    rows[14] = _bar(14, open_=23989, high=23996, low=23985, close=23992)
    rows[15] = _bar(15, open_=23987, high=23994, low=23980.4, close=23991)
    rows[16] = _bar(16, open_=23991, high=23998, low=23985, close=23995)
    rows[17] = _bar(17, open_=23995, high=24000, low=23987, close=23997)
    rows[25] = _bar(25, open_=24000, high=24012, low=23994, close=24006)
    rows[26] = _bar(26, open_=24006, high=24010, low=23991, close=24002)
    rows[27] = _bar(27, open_=24002, high=24008, low=23986, close=23999)
    rows[28] = _bar(28, open_=23999, high=24007, low=23992, close=24002)
    rows[29] = _bar(29, open_=24002, high=24009, low=23993, close=24004)
    strategy = _strategy(rows)

    sweep = _bar(
        30,
        open_=23988.0,
        high=23991.0,
        low=23976.0,
        close=23984.0,
        volume=2400.0,
    )
    rows.append(sweep)

    snapshot = strategy._underlying_snapshot(
        _indicators(latest_bar_ts=sweep["timestamp"])
    )
    assert snapshot is not None
    pivot_low = snapshot["pivot_low"]
    assert pivot_low is not None
    assert pivot_low["liquidity_level_type"] == "equal_low"
    assert pivot_low["liquidity_touch_count"] >= 2
    assert pivot_low["liquidity_level_priority"] == 3
    assert pivot_low["low"] == pytest.approx(23980.0)

    bullish, _ = strategy._sweep_diagnostics(snapshot)
    assert bullish["valid"] is True
    assert bullish["liquidity_level_type"] == "equal_low"


def test_volume_spike_config_is_consumed_as_structural_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    engine = FakeIndicatorEngine({FUTURES: rows})
    strategy = SMCStrategy(
        SMCStrategyConfig(
            volume_spike_mult=1.5,
        ),
        engine,
    )
    sweep = _bar(
        30,
        open_=23988.0,
        high=23991.0,
        low=23974.0,
        close=23984.0,
        volume=2500.0,
    )
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 102.0
        )
        is None
    )
    confirm = _bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200)
    rows.append(confirm)

    signal = strategy.generate_signal(
        CE,
        _indicators(latest_bar_ts=confirm["timestamp"]),
        103.0,
    )
    assert signal is not None
    assert signal.metadata["volume_confirmation"] is True
    assert signal.metadata["volume_spike_threshold"] == 1.5
    assert "volume_confirmation" in signal.metadata["setup_reasons"]


def test_smc_naked_trend_sweep_cannot_be_rescued_by_manager_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    engine = FakeIndicatorEngine({FUTURES: rows})
    strategy = SMCStrategy(
        SMCStrategyConfig(volume_spike_mult=10.0),
        engine,
    )

    sweep = _bar(
        30,
        open_=23988.0,
        high=23991.0,
        low=23975.0,
        close=23984.0,
        volume=1000.0,
    )
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE,
            _indicators(
                latest_bar_ts=sweep["timestamp"],
                premium_reclaim=False,
                bos_confirmed=False,
                choch_confirmed=False,
                retest_confirmed=False,
            ),
            102.0,
        )
        is None
    )

    event = strategy._events[(FUTURES, "CE")]
    assert 0.12 <= float(event["depth_atr"]) <= 0.50
    assert event["volume_confirmation"] is False

    confirm = _bar(
        31,
        open_=23984.0,
        high=23999.0,
        low=23982.0,
        close=23997.0,
        volume=1000.0,
    )
    rows.append(confirm)

    signal = strategy.generate_signal(
        CE,
        _indicators(
            latest_bar_ts=confirm["timestamp"],
            premium_reclaim=False,
            bos_confirmed=False,
            choch_confirmed=False,
            retest_confirmed=False,
        ),
        103.0,
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "smc_trend_corroboration_missing"


def test_bearish_underlying_sweep_confirms_long_pe(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    engine = FakeIndicatorEngine({FUTURES: rows})
    strategy = SMCStrategy(SMCStrategyConfig(), engine)
    sweep = _bar(
        30,
        open_=24012.0,
        high=24027.0,
        low=24009.0,
        close=24017.0,
        volume=2400.0,
    )
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=sweep["timestamp"]), 98.0
        )
        is None
    )
    confirm = _bar(
        31,
        open_=24017.0,
        high=24019.0,
        low=23999.0,
        close=24001.0,
        volume=2200.0,
    )
    rows.append(confirm)

    signal = strategy.generate_signal(
        PE,
        _indicators("PE", latest_bar_ts=confirm["timestamp"]),
        99.0,
    )
    assert signal is not None
    assert signal.symbol == PE
    assert signal.metadata["trade_side"] == "PE"
    assert signal.metadata["smc_sweep_type"] == "bearish"
    assert signal.metadata["underlying_invalidation_level"] > 24027.0


def test_capacity_rejected_smc_requires_fresh_completed_bar_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 102.0
        )
        is None
    )
    confirm = _bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200)
    rows.append(confirm)
    indicators = _indicators(latest_bar_ts=confirm["timestamp"])

    first = strategy.generate_signal(CE, indicators, 103.0)
    assert first is not None
    strategy.notify_entry_rejected(
        "CE",
        setup_id=first.metadata["setup_id"],
        reason="no_affordable_execution_candidate",
    )

    assert strategy.generate_signal(CE, indicators, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_retry_requires_fresh_confirmation"

    fresh_confirm = _bar(
        32,
        open_=23994.0,
        high=24005.0,
        low=23992.0,
        close=24002.0,
        volume=2100.0,
    )
    rows.append(fresh_confirm)
    refreshed = strategy.generate_signal(
        CE,
        _indicators(latest_bar_ts=fresh_confirm["timestamp"]),
        104.0,
    )
    assert refreshed is not None
    assert refreshed.metadata["setup_id"] == first.metadata["setup_id"]
    assert refreshed.metadata["setup_candle_timestamp"] == fresh_confirm["timestamp"]
    assert refreshed.metadata["capacity_rejection_retry"] is True


def test_same_confirmation_bar_reuses_identity_until_entry_is_accepted(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    engine = FakeIndicatorEngine({FUTURES: rows})
    strategy = SMCStrategy(SMCStrategyConfig(), engine)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 102.0
        )
        is None
    )
    confirm = _bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200)
    rows.append(confirm)
    indicators = _indicators(latest_bar_ts=confirm["timestamp"])

    first = strategy.generate_signal(CE, indicators, 103.0)
    repeated = strategy.generate_signal(CE, indicators, 103.0)
    assert first is not None
    assert repeated is not None
    assert repeated.deterministic_id == first.deterministic_id

    strategy.notify_entry_accepted("CE", setup_id=first.metadata["setup_id"])

    assert strategy.generate_signal(CE, indicators, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_duplicate_confirmation_bar"


def test_live_smc_rejects_stale_confirmed_setup_after_multiple_bars(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_CONFIRMED_VOTE_MAX_SECONDS", "120")
    rows = _base_rows()
    strategy = _strategy(rows)
    rows.append(_bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500))
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200))
    first = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 138.60
    )
    assert first is not None

    rows.append(_bar(32, open_=23994, high=24005, low=23992, close=24002, volume=2100))
    within_window = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 137.0
    )
    assert within_window is not None
    assert within_window.metadata["setup_id"] == first.metadata["setup_id"]

    rows.extend(
        [
            _bar(33, open_=23995, high=24006, low=23993, close=24003),
            _bar(34, open_=23996, high=24007, low=23994, close=24004),
        ]
    )
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 136.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_confirmed_vote_expired"


def test_live_smc_declining_premium_past_initial_risk_invalidates_setup(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(_bar(30, open_=24012, high=24027, low=24009, close=24017, volume=2400))
    strategy = _strategy(rows)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=24017, high=24019, low=23999, close=24001, volume=2200))
    context = _indicators("PE", latest_bar_ts=rows[-1]["timestamp"])
    signal = strategy.generate_signal(PE, context, 138.60)
    assert signal is not None
    assert strategy.generate_signal(PE, context, 134.65) is not None
    delayed = _indicators("PE", latest_bar_ts=rows[-2]["timestamp"])
    assert strategy.generate_signal(PE, delayed, 138.60) is None
    assert strategy.last_no_vote_reason == "smc_observation_out_of_order"
    recovered = strategy.generate_signal(PE, context, 134.65)
    assert recovered is not None
    assert recovered.metadata["setup_id"] == signal.metadata["setup_id"]
    assert strategy.generate_signal(PE, context, 131.55) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"
    # The same underlying confirmation cannot be silently re-armed.
    assert strategy.generate_signal(PE, context, 131.55) is None


def test_smc_contract_switch_cannot_reset_prior_option_risk_reference(
    monkeypatch,
) -> None:
    """Rechecking the first PE must use its first vote price after rotation."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(_bar(30, open_=24012, high=24027, low=24009, close=24017, volume=2400))
    strategy = _strategy(rows)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=24017, high=24019, low=23999, close=24001, volume=2200))
    context = _indicators("PE", latest_bar_ts=rows[-1]["timestamp"])
    original = strategy.generate_signal(PE, context, 138.60)
    rotated = strategy.generate_signal("NFO:NIFTY2690324050PE", context, 145.00)

    assert original is not None and rotated is not None
    assert original.metadata["setup_id"] == rotated.metadata["setup_id"]
    assert strategy.generate_signal(PE, context, 131.55) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"


@pytest.mark.parametrize(
    ("regime", "structure", "should_vote"),
    [
        ("RANGE", False, False),
        ("CHOPPY", False, False),
        ("UNKNOWN", True, False),
        ("RANGE", True, False),
        ("TREND", False, False),
    ],
)
def test_regime_aware_smc_requires_corroboration_in_ranges(
    monkeypatch, regime: str, structure: bool, should_vote: bool
) -> None:
    """A naked range-market sweep must not become an option entry vote."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=1000)
    rows.append(sweep)
    indicators = _indicators(
        latest_bar_ts=sweep["timestamp"],
        regime=regime,
        regime_context_only=regime == "UNKNOWN",
        regime_gate_allowed=True,
        bos_confirmed=structure,
        choch_confirmed=False,
        retest_confirmed=False,
        premium_reclaim=False,
    )
    assert strategy.generate_signal(CE, indicators, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=1000))
    indicators["latest_bar_ts"] = rows[-1]["timestamp"]
    indicators["smc_enrichment_source"] = "strategy_manager_pre_strategy"
    if structure:
        indicators["bos_ts_epoch"] = rows[-1]["timestamp"].timestamp()
    signal = strategy.generate_signal(CE, indicators, 103.0)

    if should_vote:
        assert signal is not None
        assert signal.metadata["smc_regime"] in {"RANGE", "TREND"}
        assert signal.metadata["smc_quality_corroborated"] is True
    else:
        assert signal is None
        if regime == "TREND":
            assert strategy.last_no_vote_reason == "smc_trend_corroboration_missing"
        elif regime == "CHOPPY":
            assert strategy.last_no_vote_reason == "smc_regime_unverified_or_inactive"
        else:
            assert strategy.last_no_vote_reason == (
                "smc_range_correlated_structure_only"
                if structure
                else "smc_range_corroboration_missing"
            )


@pytest.mark.parametrize(
    ("evidence_offset_minutes", "should_vote"),
    [(-2, False), (0, False), (1, True), (2, False)],
)
def test_smc_manager_option_structure_must_follow_its_actual_sweep(
    monkeypatch, evidence_offset_minutes: int, should_vote: bool
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=1000)
    rows.append(sweep)
    indicators = _indicators(
        latest_bar_ts=sweep["timestamp"],
        regime="TREND",
        bos_confirmed=True,
        bos_side="CE",
        bos_ts_epoch=(
            sweep["timestamp"] + timedelta(minutes=evidence_offset_minutes)
        ).timestamp(),
        smc_enrichment_source="strategy_manager_pre_strategy",
        choch_confirmed=False,
        retest_confirmed=False,
        premium_reclaim=False,
    )
    assert strategy.generate_signal(CE, indicators, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=1000))
    indicators["latest_bar_ts"] = rows[-1]["timestamp"]
    signal = strategy.generate_signal(CE, indicators, 103.0)
    if should_vote:
        assert signal is not None
        assert signal.metadata["structure_confirmed"] is True
        assert signal.metadata["smc_quality_corroborated"] is True
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == "smc_trend_corroboration_missing"


def test_smc_manager_option_retest_and_reclaim_do_not_use_pre_sweep_bars(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=1000)
    rows.append(sweep)
    stale_feature_timestamp = (sweep["timestamp"] - timedelta(minutes=1)).timestamp()
    indicators = _indicators(
        latest_bar_ts=sweep["timestamp"],
        regime="RANGE",
        bos_confirmed=False,
        choch_confirmed=False,
        retest_confirmed=True,
        retest_ts_epoch=stale_feature_timestamp,
        premium_reclaim=True,
        premium_reclaim_ts_epoch=stale_feature_timestamp,
        smc_enrichment_source="strategy_manager_pre_strategy",
    )
    assert strategy.generate_signal(CE, indicators, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=1000))
    indicators["latest_bar_ts"] = rows[-1]["timestamp"]
    assert strategy.generate_signal(CE, indicators, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_range_corroboration_missing"


@pytest.mark.parametrize(
    ("quote_age_seconds", "decision_age", "should_vote"),
    [
        (290, None, True),
        (315, None, False),
        (None, 300.0, True),
        (None, 340.092, False),
        (290, 300.1, False),
        (315, 290.0, False),
    ],
)
def test_smc_live_sweep_expires_by_quote_time_not_stale_bar_clock(
    monkeypatch, quote_age_seconds, decision_age, should_vote: bool
) -> None:
    """Do not extend five-minute setups using a lagging completed candle."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_CONFIRMATION_MAX_MINUTES", "5")
    rows = _base_rows()
    strategy = _strategy(rows)
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2400)
    rows.append(sweep)
    indicators = _indicators(latest_bar_ts=sweep["timestamp"])
    assert strategy.generate_signal(CE, indicators, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=2100))
    indicators["latest_bar_ts"] = rows[-1]["timestamp"]
    if quote_age_seconds is not None:
        quote_time = sweep["timestamp"] + timedelta(seconds=quote_age_seconds)
        indicators["last_tick_ts_ms"] = int(quote_time.timestamp() * 1000)
    if decision_age is not None:
        sweep_epoch = sweep["timestamp"].timestamp()
        indicators["smc_evaluation_epoch"] = sweep_epoch + decision_age
    signal = strategy.generate_signal(CE, indicators, 103.0)
    if should_vote:
        assert signal is not None
        assert signal.metadata["sweep_age_minutes"] == pytest.approx(
            max(quote_age_seconds or 0, decision_age or 0) / 60.0, abs=0.0001
        )
    else:
        assert signal is None
        assert strategy.last_no_vote_reason == "smc_sweep_expired"


def test_impossible_futures_sweep_candle_never_arms_smc(monkeypatch) -> None:
    """An impossible candle must not invent a sweep of a prior valid pivot."""
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = [
        _bar(minute, open_=24000.0, high=24010.0, low=23990.0, close=24000.0)
        for minute in range(30)
    ]
    rows[22] = _bar(22, open_=24000.0, high=24010.0, low=23980.0, close=24000.0)
    impossible = _bar(
        30,
        open_=23988.0,
        high=23960.0,
        low=23974.0,
        close=23984.0,
        volume=2400.0,
    )
    rows.append(impossible)
    strategy = _strategy(rows)

    assert (
        strategy.generate_signal(
            CE,
            _indicators(latest_bar_ts=impossible["timestamp"]),
            102.0,
        )
        is None
    )
    assert strategy.last_no_vote_reason == "underlying_no_liquidity_sweep"


@pytest.mark.parametrize(
    ("lead_minutes", "expected_reason"),
    [
        (1, "smc_awaiting_confirmation"),
        (2, "underlying_context_not_ready"),
    ],
)
def test_smc_never_arms_on_completed_futures_bar_ahead_of_option(
    monkeypatch, lead_minutes: int, expected_reason: str
) -> None:
    """An available future-completed bar is not past data for an older option."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(
        _bar(
            30,
            open_=23988.0,
            high=23991.0,
            low=23974.0,
            close=23984.0,
            volume=2400.0,
        )
    )
    strategy = _strategy(rows)
    option_ts = rows[-1]["timestamp"] - timedelta(minutes=lead_minutes)

    signal = strategy.generate_signal(CE, _indicators(latest_bar_ts=option_ts), 102.0)

    assert signal is None
    # An earlier *real* sweep can still be pending, but the later futures bar
    # must never create or confirm an event before the option observation.
    assert strategy.last_no_vote_reason == expected_reason
    assert all(event["sweep_ts"] <= option_ts for event in strategy._events.values())


@pytest.mark.parametrize("invalid_anchor", ["not-a-timestamp", "2026-99-99"])
def test_smc_invalid_option_bar_anchor_cannot_authorize_futures_structure(
    monkeypatch, invalid_anchor
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    result = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=invalid_anchor), 102.0
    )
    assert result is None
    assert strategy.last_no_vote_reason == "underlying_context_not_ready"
    assert strategy._events == {}


def test_smc_lagged_option_cannot_use_later_futures_displacement(monkeypatch) -> None:
    """The confirmation bar must be completed before the option observation."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    rows.append(
        _bar(
            30,
            open_=23988.0,
            high=23991.0,
            low=23974.0,
            close=23984.0,
            volume=2400.0,
        )
    )
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 102.0
        )
        is None
    )
    rows.append(
        _bar(
            31,
            open_=23984.0,
            high=23999.0,
            low=23982.0,
            close=23997.0,
            volume=2100.0,
        )
    )

    premature = strategy.generate_signal(
        CE,
        _indicators(latest_bar_ts=rows[-2]["timestamp"]),
        103.0,
    )

    assert premature is None
    assert strategy.last_no_vote_reason == "smc_awaiting_confirmation"
    assert (FUTURES, "CE") in strategy._events
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 103.0
        )
        is not None
    )


@pytest.mark.parametrize(
    ("manager_enriched", "expected_structure_domain"),
    [
        (True, "option_premium"),
        (False, None),
    ],
)
def test_smc_separates_futures_setup_from_premium_structure_evidence(
    monkeypatch, manager_enriched: bool, expected_structure_domain: str
) -> None:
    """Do not present option BOS as independent futures market structure."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    rows.append(
        _bar(
            30,
            open_=23988.0,
            high=23991.0,
            low=23974.0,
            close=23984.0,
            volume=2400.0,
        )
    )
    sweep_indicators = _indicators(latest_bar_ts=rows[-1]["timestamp"])
    assert strategy.generate_signal(CE, sweep_indicators, 102.0) is None
    rows.append(
        _bar(
            31,
            open_=23984.0,
            high=23999.0,
            low=23982.0,
            close=23997.0,
            volume=2100.0,
        )
    )
    confirmed = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        bos_confirmed=True,
        bos_side="CE",
    )
    if manager_enriched:
        confirmed["smc_enrichment_source"] = "strategy_manager_pre_strategy"
        confirmed["smc_bos_source_domain"] = "option_premium"
        confirmed["bos_ts_epoch"] = rows[-1]["timestamp"].timestamp()

    signal = strategy.generate_signal(CE, confirmed, 103.0)

    assert signal is not None
    # Unversioned historical premium structure is no longer LIVE corroboration.
    assert signal.metadata["structure_confirmed"] is manager_enriched
    assert signal.metadata["structure_confirmation_domain"] == (
        expected_structure_domain
    )
    assert signal.metadata["source_domain"] == "underlying_price"
    assert signal.metadata["structure_symbol"] == FUTURES
    assert signal.metadata["confirmation_owner"] == "StrategyManager"


def test_smc_bos_enrichment_preserves_preexisting_feature_provenance() -> None:
    from nifty_scalper_bot.core.strategy_manager import _enrich_smc_pre_strategy

    option_bars = _base_rows()
    generated = _enrich_smc_pre_strategy(CE, {}, option_bars)
    provided = _enrich_smc_pre_strategy(
        CE, {"bos_confirmed": True, "choch_confirmed": True}, option_bars
    )

    assert generated["smc_bos_source_domain"] == "option_premium"
    assert generated["smc_choch_source_domain"] == "option_premium"
    assert provided["smc_bos_source_domain"] == "prepared_indicator_unverified"
    assert provided["smc_choch_source_domain"] == "prepared_indicator_unverified"


def test_smc_uses_latest_causal_futures_bar_when_feed_is_ahead(monkeypatch) -> None:
    """A later completed futures candle must neither block nor leak into SMC."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    sweep = _bar(
        30,
        open_=23988.0,
        high=23991.0,
        low=23974.0,
        close=23984.0,
        volume=2400.0,
    )
    displacement = _bar(
        31,
        open_=23984.0,
        high=23999.0,
        low=23982.0,
        close=23997.0,
        volume=2100.0,
    )
    rows.extend([sweep, displacement])
    strategy = _strategy(rows)

    # The futures feed already contains minute 31, but the option's latest
    # completed bar is minute 30. That must permit the sweep, not displacement.
    premature = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=sweep["timestamp"]), 102.0
    )

    assert premature is None
    assert strategy.last_no_vote_reason == "smc_awaiting_confirmation"
    assert (FUTURES, "CE") in strategy._events
    assert strategy._events[(FUTURES, "CE")]["sweep_ts"] == sweep["timestamp"]

    # Once the option observation reaches minute 31, the same pre-existing
    # sweep can receive the independent completed futures displacement.
    confirmed = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=displacement["timestamp"]), 103.0
    )
    assert confirmed is not None
    assert confirmed.metadata["sweep_timestamp"] == sweep["timestamp"]
    assert confirmed.metadata["latest_bar_ts"] == displacement["timestamp"]


def test_smc_causal_futures_snapshot_still_rejects_stale_history(
    monkeypatch,
) -> None:
    """Selecting an earlier bar must not weaken the futures freshness cap."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    stale_option_ts = rows[-1]["timestamp"] + timedelta(minutes=4)

    signal = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=stale_option_ts), 102.0
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "underlying_context_not_ready"
    assert strategy._events == {}


@pytest.mark.parametrize("mode", ["SHADOW", "LIVE"])
def test_duplicate_completed_futures_bar_cannot_satisfy_smc_warmup(
    monkeypatch, mode: str
) -> None:
    """A retransmitted minute cannot count as an additional structural candle."""
    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("SMC_MIN_BARS_REQUIRED", "30")
    rows = _base_rows()[:29]
    # 30 records, but only 29 genuine completed 1-minute candles.
    rows.insert(10, dict(rows[10]))
    strategy = _strategy(rows)

    signal = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 102.0
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "underlying_context_not_ready"


@pytest.mark.parametrize("mode", ["SHADOW", "LIVE"])
def test_conflicting_completed_futures_candles_fail_closed(
    monkeypatch, mode: str
) -> None:
    """Two different completed OHLC values for one timestamp are untrusted."""
    monkeypatch.setenv("EXECUTION_MODE", mode)
    rows = _base_rows()
    conflicting = dict(rows[10])
    conflicting["high"] = float(conflicting["high"]) + 2.0
    rows.insert(11, conflicting)
    strategy = _strategy(rows)

    signal = strategy.generate_signal(
        CE, _indicators(latest_bar_ts=rows[-1]["timestamp"]), 102.0
    )

    assert signal is None
    assert strategy.last_no_vote_reason == "underlying_context_not_ready"


@pytest.mark.parametrize("regime", ["RANGE", "UNKNOWN", "LOW_ACTIVITY"])
def test_range_smc_requires_distinct_support(monkeypatch, regime) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=1.5)
    rows.append(_bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2400))
    ctx = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        regime=regime,
        regime_context_only=True,
        regime_gate_allowed=True,
        bos_confirmed=False,
        choch_confirmed=False,
        retest_confirmed=False,
        premium_reclaim=False,
    )
    assert strategy.generate_signal(CE, ctx, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=1000))
    ctx["latest_bar_ts"] = rows[-1]["timestamp"]
    assert strategy.generate_signal(CE, ctx, 103.0) is not None


def test_range_smc_accepts_timestamped_retest_reclaim(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    rows.append(_bar(30, open_=23988, high=23991, low=23974, close=23984, volume=1000))
    ctx = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        regime="RANGE",
        bos_confirmed=False,
        choch_confirmed=False,
        retest_confirmed=True,
        premium_reclaim=True,
        smc_enrichment_source="strategy_manager_pre_strategy",
    )
    assert strategy.generate_signal(CE, ctx, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997, volume=1000))
    stamp = rows[-1]["timestamp"].timestamp()
    ctx.update(
        latest_bar_ts=rows[-1]["timestamp"],
        retest_ts_epoch=stamp,
        premium_reclaim_ts_epoch=stamp,
    )
    signal = strategy.generate_signal(CE, ctx, 103.0)
    assert signal is not None
    assert signal.metadata["smc_quality_corroborated"] is True


def test_trend_smc_accepts_timestamped_structure_without_volume(monkeypatch) -> None:
    """An independently dated post-sweep BOS can validate trend displacement."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    rows.append(_bar(30, open_=23988, high=23991, low=23974, close=23984))
    ctx = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        regime="TREND",
        bos_confirmed=True,
        choch_confirmed=False,
        retest_confirmed=False,
        premium_reclaim=False,
        smc_enrichment_source="strategy_manager_pre_strategy",
    )
    assert strategy.generate_signal(CE, ctx, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997))
    ctx.update(
        latest_bar_ts=rows[-1]["timestamp"],
        bos_ts_epoch=rows[-1]["timestamp"].timestamp(),
    )
    signal = strategy.generate_signal(CE, ctx, 103.0)
    assert signal is not None
    assert signal.metadata["smc_quality_corroborated"] is True
    assert "structure" in signal.metadata["smc_local_support_sources"]


def test_trend_smc_rejects_untimed_structure_without_volume(monkeypatch) -> None:
    """A stale or unversioned structure label cannot compensate for thin flow."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows, volume_spike_mult=10.0)
    rows.append(_bar(30, open_=23988, high=23991, low=23974, close=23984))
    ctx = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        regime="TREND",
        bos_confirmed=True,
        choch_confirmed=False,
        retest_confirmed=False,
        premium_reclaim=False,
        smc_enrichment_source="strategy_manager_pre_strategy",
    )
    assert strategy.generate_signal(CE, ctx, 102.0) is None
    rows.append(_bar(31, open_=23984, high=23999, low=23982, close=23997))
    ctx["latest_bar_ts"] = rows[-1]["timestamp"]
    assert strategy.generate_signal(CE, ctx, 103.0) is None
    assert strategy.last_no_vote_reason == "smc_trend_corroboration_missing"


def test_live_smc_rotation_preserves_setup_id_and_stale_quote_blocks(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    rotated = CE[:-7] + "24150CE"
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 138.60
        )
        is None
    )
    assert (FUTURES, "CE") in strategy._events

    confirm = _bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200)
    rows.append(confirm)
    stale = _indicators(latest_bar_ts=confirm["timestamp"], stale_data_used=True)
    assert strategy.generate_signal(rotated, stale, 138.60) is None
    assert strategy.last_no_vote_reason == "stale_or_invalid_data"
    assert (FUTURES, "CE") in strategy._events

    fresh = _indicators(latest_bar_ts=confirm["timestamp"])
    signal = strategy.generate_signal(rotated, fresh, 138.60)
    assert signal is not None
    assert signal.symbol == rotated
    assert signal.metadata["setup_id"] == strategy._setup_id(
        FUTURES, "CE", sweep["timestamp"]
    )
    # The same underlying setup cannot turn into a second independent trade
    # merely because a different option contract is currently selected.
    repeated = strategy.generate_signal(CE, fresh, 138.60)
    assert repeated is not None
    assert repeated.metadata["setup_id"] == signal.metadata["setup_id"]


def test_live_smc_rotation_keeps_opposing_context_veto(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    rotated = CE[:-7] + "24150CE"
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 138.60
        )
        is None
    )
    confirm = _bar(31, open_=23984, high=24000, low=23982, close=23998, volume=2200)
    rows.append(confirm)
    opposite = _indicators(
        latest_bar_ts=confirm["timestamp"],
        direction_bias="PE",
        underlying_direction_bias="PE",
    )
    assert strategy.generate_signal(rotated, opposite, 138.60) is None
    assert strategy.last_no_vote_reason == "smc_direction_conflict"
    fresh = _indicators(latest_bar_ts=confirm["timestamp"])
    assert strategy.generate_signal(CE, fresh, 138.60) is None
    assert (FUTURES, "CE") not in strategy._events


def test_live_smc_rotated_option_cannot_rescue_invalidated_sweep(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    strategy = _strategy(rows)
    rotated = CE[:-7] + "24150CE"
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    rows.append(sweep)
    assert (
        strategy.generate_signal(
            CE, _indicators(latest_bar_ts=sweep["timestamp"]), 138.60
        )
        is None
    )
    invalidation = _bar(
        31, open_=23984, high=23987, low=23970, close=23972, volume=2200
    )
    rows.append(invalidation)
    assert (
        strategy.generate_signal(
            rotated, _indicators(latest_bar_ts=invalidation["timestamp"]), 138.60
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_sweep_invalidated"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("invalidated", [True, False])
def test_smc_skipped_completed_bar_preserves_sweep_invalidation(
    monkeypatch, side: str, invalidated: bool
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2500)
    middle = (
        _bar(31, open_=23984, high=23986, low=23969, close=23972, volume=1800)
        if invalidated
        else _bar(31, open_=23984, high=23990, low=23976, close=23985, volume=1800)
    )
    confirm = _bar(32, open_=23984, high=24000, low=23982, close=23998, volume=2200)

    def mirror(bar: dict[str, Any]) -> dict[str, Any]:
        if side == "CE":
            return bar
        return {
            **bar,
            "open": 48000 - bar["open"],
            "high": 48000 - bar["low"],
            "low": 48000 - bar["high"],
            "close": 48000 - bar["close"],
        }

    rows = [mirror(bar) for bar in rows]
    strategy = _strategy(rows)
    symbol = CE if side == "CE" else PE
    rows.append(mirror(sweep))
    assert (
        strategy.generate_signal(
            symbol, _indicators(side, latest_bar_ts=sweep["timestamp"]), 102.0
        )
        is None
    )
    assert strategy.last_no_vote_reason == "smc_awaiting_confirmation"
    # The underlying candle completed while candidate evaluation was gated.
    # The next option evaluation must honor it before emitting a vote.
    rows.extend([mirror(middle), mirror(confirm)])
    signal = strategy.generate_signal(
        symbol, _indicators(side, latest_bar_ts=confirm["timestamp"]), 103.0
    )
    if invalidated:
        assert signal is None
        assert strategy.last_no_vote_reason == "smc_sweep_invalidated"
        assert (FUTURES, side) not in strategy._events
    else:
        assert signal is not None
        assert signal.metadata["sweep_timestamp"] == sweep["timestamp"]


def test_live_smc_one_option_premium_invalidation_preserves_shared_sweep_for_sibling(
    monkeypatch,
) -> None:
    """Premium breach on one PE strike invalidates only that strike, not the sweep."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(_bar(30, open_=24012, high=24027, low=24009, close=24017, volume=2400))
    strategy = _strategy(rows)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=24017, high=24019, low=23999, close=24001, volume=2200))
    context = _indicators("PE", latest_bar_ts=rows[-1]["timestamp"])
    rotated_pe = "NFO:NIFTY2690324050PE"

    original = strategy.generate_signal(PE, context, 138.60)
    assert original is not None
    assert strategy.generate_signal(rotated_pe, context, 145.00) is not None

    # Original PE drops past its own risk band and stays invalidated even on rebound.
    assert strategy.generate_signal(PE, context, 131.55) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"
    assert strategy.generate_signal(PE, context, 138.60) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"

    # Healthy sibling retains the shared underlying sweep and original setup identity.
    sibling = strategy.generate_signal(rotated_pe, context, 145.00)
    assert sibling is not None
    assert sibling.metadata["setup_id"] == original.metadata["setup_id"]
    assert sibling.metadata["sweep_timestamp"] == original.metadata["sweep_timestamp"]

    # Sibling still enforces its own premium risk band independently.
    assert strategy.generate_signal(rotated_pe, context, 138.00) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"


def test_live_smc_unseen_sibling_can_evaluate_after_first_option_invalidates(
    monkeypatch,
) -> None:
    """A sibling checked only after the first option breaches remains eligible."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(_bar(30, open_=24012, high=24027, low=24009, close=24017, volume=2400))
    strategy = _strategy(rows)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=24017, high=24019, low=23999, close=24001, volume=2200))
    context = _indicators("PE", latest_bar_ts=rows[-1]["timestamp"])
    original = strategy.generate_signal(PE, context, 138.60)
    assert original is not None
    assert strategy.generate_signal(PE, context, 131.55) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"

    rotated_pe = "NFO:NIFTY2690324050PE"
    sibling = strategy.generate_signal(rotated_pe, context, 145.00)
    assert sibling is not None
    assert sibling.metadata["setup_id"] == original.metadata["setup_id"]
    assert sibling.metadata["sweep_timestamp"] == original.metadata["sweep_timestamp"]


def test_live_smc_contract_invalidation_keeps_shared_lifecycle_open(
    monkeypatch,
) -> None:
    """Breached PE must not poison the shared SETUP_LIFECYCLE record for siblings."""
    from nifty_scalper_bot.strategies import setup_lifecycle as sl_mod
    from nifty_scalper_bot.strategies.setup_lifecycle import (
        SetupLifecycleRegistry,
        SetupStage,
        transition_setup,
    )

    registry = SetupLifecycleRegistry()
    monkeypatch.setattr(sl_mod, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    rows = _base_rows()
    rows.append(_bar(30, open_=24012, high=24027, low=24009, close=24017, volume=2400))
    strategy = _strategy(rows)
    assert (
        strategy.generate_signal(
            PE, _indicators("PE", latest_bar_ts=rows[-1]["timestamp"]), 138.60
        )
        is None
    )
    rows.append(_bar(31, open_=24017, high=24019, low=23999, close=24001, volume=2200))
    context = _indicators("PE", latest_bar_ts=rows[-1]["timestamp"])
    rotated_pe = "NFO:NIFTY2690324050PE"

    original = strategy.generate_signal(PE, context, 138.60)
    assert original is not None
    shared_setup_id = original.metadata["setup_id"]
    shared_key = registry.key("SMC", shared_setup_id, "PE")
    tracked_before = registry.snapshot()["tracked_count"]

    # Breach on PE must not create a second structural setup.
    assert strategy.generate_signal(PE, context, 131.55) is None
    assert strategy.last_no_vote_reason == "smc_pre_entry_premium_invalidated"
    assert registry.snapshot()["tracked_count"] == tracked_before
    assert registry._records[shared_key].stage != SetupStage.INVALIDATED.value

    # Healthy sibling retains identical setup identity and can advance shared lifecycle.
    sibling = strategy.generate_signal(rotated_pe, context, 145.00)
    assert sibling is not None
    assert sibling.metadata["setup_id"] == shared_setup_id
    assert sibling.deterministic_id == original.deterministic_id
    transition_setup(
        SetupStage.BROKER_ACCEPTED,
        strategy="SMC",
        setup_id=shared_setup_id,
        symbol=rotated_pe,
        side="PE",
        reason="accepted",
    )
    assert registry._records[shared_key].stage == SetupStage.BROKER_ACCEPTED.value

    # Original sweep age still governs expiry even after rotating strikes.
    expired_ctx = _indicators(
        "PE", latest_bar_ts=rows[-1]["timestamp"] + timedelta(minutes=6)
    )
    rows.append(_bar(37, open_=24001, high=24005, low=23998, close=24000, volume=1000))
    assert strategy.generate_signal(rotated_pe, expired_ctx, 145.00) is None
    assert strategy.last_no_vote_reason == "smc_sweep_expired"


def test_recovered_sweep_has_one_shared_lifecycle(monkeypatch):
    from nifty_scalper_bot.strategies import setup_lifecycle as sl

    registry = sl.SetupLifecycleRegistry()
    monkeypatch.setattr(sl, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    rows = _base_rows()
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2400)
    rows.append(sweep)
    rows.append(_bar(31, open_=23984, high=23990, low=23982, close=23986, volume=2100))
    strategy = _strategy(rows)
    ctx = _indicators(latest_bar_ts=rows[-1]["timestamp"])
    for _ in range(2):
        assert strategy.generate_signal(CE, ctx, 102.0) is None
    assert strategy._events[(FUTURES, "CE")]["recovered_from_history"]
    (record,) = registry.snapshot()["active"]
    assert record["setup_id"] == strategy._setup_id(FUTURES, "CE", sweep["timestamp"])
    assert record["stage"] == "CONFIRMING"
    assert record["transitions"] == 2


@pytest.mark.parametrize("age, recovered", [(300.0, True), (300.1, False)])
def test_live_history_respects_decision_clock_before_arming(
    monkeypatch, age, recovered
):
    from nifty_scalper_bot.strategies import setup_lifecycle as sl

    registry = sl.SetupLifecycleRegistry()
    monkeypatch.setattr(sl, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_CONFIRMATION_MAX_MINUTES", "10")
    rows = _base_rows()
    sweep = _bar(30, open_=23988, high=23991, low=23974, close=23984, volume=2400)
    rows.append(sweep)
    rows.append(_bar(31, open_=23984, high=23990, low=23982, close=23986, volume=2100))
    strategy = _strategy(rows)
    ctx = _indicators(
        latest_bar_ts=rows[-1]["timestamp"],
        smc_evaluation_epoch=sweep["timestamp"].timestamp() + age,
    )
    assert strategy.generate_signal(CE, ctx, 102.0) is None
    assert ((FUTURES, "CE") in strategy._events) is recovered
    assert registry.snapshot()["tracked_count"] == int(recovered)
