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
    compression_retest,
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
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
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


def _retest_rows(side):
    rows = _rows("CE")
    anchor = rows[-1]["timestamp"] + timedelta(minutes=1)
    rows.append(
        dict(
            timestamp=anchor,
            open=116.2,
            high=117.5,
            low=115.8,
            close=117.3,
            volume=120,
            is_complete=True,
            is_provisional=False,
        )
    )
    if side == "PE":
        for row in rows:
            row["open"], row["close"], row["low"], row["high"] = (
                250 - row["open"],
                250 - row["close"],
                250 - row["high"],
                250 - row["low"],
            )
    return rows


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_compression_retest_requires_distinct_causal_hold_and_rebreak(side):
    rows = _retest_rows(side)
    cfg = TrendCompressionBreakoutStrategyConfig()
    evidence = compression_retest(rows, side, cfg)
    assert evidence is not None
    assert evidence["breakout_timestamp"] == rows[-2]["timestamp"]
    assert evidence["retest_trigger"] == (
        rows[-1]["high"] if side == "CE" else rows[-1]["low"]
    )
    assert compression_retest(rows[:-1], side, cfg) is None
    broken = [dict(row) for row in rows]
    if side == "CE":
        broken[-1]["low"] = 113.0
    else:
        broken[-1]["high"] = 137.0
    assert compression_retest(broken, side, cfg) is None
    broken = [dict(row) for row in rows]
    broken[-1]["timestamp"] += timedelta(minutes=1)
    assert compression_retest(broken, side, cfg) is None


def test_compression_retest_is_isolated_and_requires_executable_rebreak(monkeypatch):
    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "REPLAY_ISOLATED_PROCESS": "true",
        "BROKER_SIMULATION": "true",
        "ENABLE_TREND_COMPRESSION_REPLAY": "true",
        "ENABLE_TREND_COMPRESSION_RETEST_REPLAY": "true",
        **dict.fromkeys(
            (
                "ALLOW_REAL_BROKER",
                "ALLOW_NETWORK",
                "ENABLE_LIVE",
                "ENABLE_LIVE_TRADING",
                "ORDERS__ENABLE_LIVE",
                "PAPER__ENABLED",
                "PAPER_MODE",
                "SHADOW_MODE",
            ),
            "false",
        ),
    }.items():
        monkeypatch.setenv(key, value)
    rows = _retest_rows("CE")
    anchor = rows[-1]["timestamp"]
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    ctx = dict(
        futures_symbol="NFO:NIFTY26DECFUT",
        active_futures_symbol="NFO:NIFTY26DECFUT",
        regime="TREND",
        regime_gate_allowed=True,
        underlying_direction_bias="CE",
        direction_resolution_reason="spot_futures_agree",
        direction_transition=False,
        context_fresh=True,
        bid=99.9,
        ask=100.0,
        atr=4.0,
        depth_available=True,
        futures_ltp=117.6,
        tradable_quote=True,
        latest_bar_ts=anchor.timestamp(),
        decision_at=(anchor + timedelta(minutes=1, seconds=2)).timestamp(),
    )
    symbol = "NFO:NIFTY26DEC25000CE"
    signal = strategy.generate_signal(symbol, ctx, 100.0)
    assert signal is not None
    assert signal.metadata["setup_type"] == "underlying_trend_compression_retest"
    assert (
        strategy.generate_signal(symbol, {**ctx, "futures_ltp": 117.4}, 100.0) is None
    )
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    assert strategy.generate_signal(symbol, ctx, 100.0) is None


def _live_environment(monkeypatch):
    for key, value in {
        "EXECUTION_MODE": "LIVE",
        "ENABLE_LIVE": "true",
        "ENABLE_LIVE_TRADING": "false",
        "ALLOW_REAL_BROKER": "true",
        "REPLAY_ISOLATED_PROCESS": "false",
        "BROKER_SIMULATION": "false",
        "PAPER__ENABLED": "false",
        "PAPER_MODE": "false",
        "SHADOW_MODE": "false",
        "STRATEGY_MODE": "directional_scalp",
    }.items():
        monkeypatch.setenv(key, value)


def _live_context(rows, side):
    anchor = rows[-1]["timestamp"]
    at = anchor + timedelta(minutes=1, seconds=2)
    symbol = f"NFO:NIFTY26DEC25000{side}"
    future = "NFO:NIFTY26DECFUT"
    price = rows[-1]["high"] + 0.1 if side == "CE" else rows[-1]["low"] - 0.1
    context = {
        "active_futures_symbol": future,
        "futures_ltp": price,
        "futures_context": {"symbol": future, "ltp": price},
        "regime": "RANGE",
        "regime_gate_allowed": True,
        "regime_context_only": True,
        "underlying_direction_bias": side,
        "direction_resolution_reason": "spot_futures_agree",
        "direction_transition": False,
        "context_fresh": True,
        "context_age_seconds": 0.2,
        "stale_data_used": False,
        "atr": 4.0,
        "latest_bar_ts": anchor.timestamp(),
        "decision_at": at.isoformat(),
        "bid": 99.9,
        "ask": 100.0,
        "depth_available": True,
        "tradable_quote": True,
    }
    return symbol, context


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_live_tcb_uses_common_live_mode_and_native_retest(side, monkeypatch):
    _live_environment(monkeypatch)
    rows = _retest_rows(side)
    symbol, context = _live_context(rows, side)
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    assert "TrendCompressionBreakout" in {
        s.name
        for s in build_elite_strategies(EliteStrategiesSettings(), _History(rows))
    }
    assert strategy_regime_eligible(
        "TrendCompressionBreakout", "RANGE", symbol=symbol, context=context
    )
    signal = strategy.generate_signal(symbol, context, 100.0)
    assert signal is not None
    assert signal.metadata["setup_type"] == "underlying_trend_compression_retest"
    assert signal.stop_loss < signal.metadata["price"] < signal.take_profit
    strategy.notify_entry_accepted(side, setup_id=signal.metadata["setup_id"])
    assert strategy.generate_signal(symbol, context, 100.0) is None


def test_live_tcb_rejects_unverified_inputs_and_other_modes(monkeypatch):
    _live_environment(monkeypatch)
    rows = _retest_rows("CE")
    symbol, context = _live_context(rows, "CE")
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    for changes in (
        {"regime_gate_allowed": False},
        {"context_fresh": False},
        {"direction_transition": True},
        {"direction_resolution_reason": "conflict"},
        {"underlying_direction_bias": "PE"},
        {"stale_data_used": True},
        {"depth_available": False},
        {"tradable_quote": False},
        {"bid": 100.0, "ask": 99.9},
        {"ask": float("nan")},
        {"futures_ltp": 117.4},
    ):
        assert strategy.generate_signal(symbol, {**context, **changes}, 100.0) is None
    for key, value in (
        ("ENABLE_LIVE", "false"),
        ("EXECUTION_MODE", "SHADOW"),
        ("BROKER_SIMULATION", "true"),
        ("REPLAY_ISOLATED_PROCESS", "true"),
        ("PAPER_MODE", "true"),
    ):
        with monkeypatch.context() as m:
            m.setenv(key, value)
            assert strategy.generate_signal(symbol, context, 100.0) is None


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_isolated_retest_matches_live_context_only_decision(side, monkeypatch):
    _live_environment(monkeypatch)
    rows = _retest_rows(side)
    symbol, context = _live_context(rows, side)
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    live_signal = strategy.generate_signal(symbol, context, 100.0)
    assert live_signal is not None
    for key, value in {
        "EXECUTION_MODE": "LIVE_SIMULATION",
        "REPLAY_ISOLATED_PROCESS": "true",
        "BROKER_SIMULATION": "true",
        "ENABLE_TREND_COMPRESSION_REPLAY": "true",
        "ENABLE_TREND_COMPRESSION_RETEST_REPLAY": "true",
        "REGIME_CONTEXT_ONLY_REPLAY": "true",
        **dict.fromkeys(
            (
                "ALLOW_REAL_BROKER",
                "ALLOW_NETWORK",
                "ENABLE_LIVE",
                "ENABLE_LIVE_TRADING",
                "ORDERS__ENABLE_LIVE",
                "PAPER__ENABLED",
                "PAPER_MODE",
                "SHADOW_MODE",
            ),
            "false",
        ),
    }.items():
        monkeypatch.setenv(key, value)
    assert strategy_regime_eligible(
        "TrendCompressionBreakout", "RANGE", context=context
    )
    replay_signal = strategy.generate_signal(symbol, context, 100.0)
    assert replay_signal is not None
    assert replay_signal.metadata["setup_id"] == live_signal.metadata["setup_id"]
    assert replay_signal.metadata["setup_type"] == live_signal.metadata["setup_type"]
    assert (
        strategy.generate_signal(
            symbol, {**context, "regime_gate_allowed": False}, 100.0
        )
        is None
    )


@pytest.mark.parametrize("side", ["CE", "PE"])
def test_retest_failure_reports_first_predicate_without_changing_decision(side):
    rows = _retest_rows(side)
    cfg = TrendCompressionBreakoutStrategyConfig()
    failure = {"predicate": "old"}
    assert compression_retest(rows, side, cfg, failure=failure) is not None
    assert failure == {}

    broken = [dict(row) for row in rows]
    if side == "CE":
        broken[-1]["low"] = 113.0
    else:
        broken[-1]["high"] = 137.0
    assert compression_retest(broken, side, cfg) is None
    assert compression_retest(broken, side, cfg, failure=failure) is None
    assert failure["predicate"] == "retest_wick_distance"
    assert failure["observed"] > failure["limit"]

    broken = [dict(row) for row in rows]
    broken[-2]["volume"] = 1
    assert compression_retest(broken, side, cfg, failure=failure) is None
    assert failure["predicate"] == "breakout_volume_ratio"
    assert failure["observed"] < failure["limit"]

    broken = [dict(row) for row in rows]
    broken[-1]["timestamp"] += timedelta(minutes=1)
    assert compression_retest(broken, side, cfg, failure=failure) is None
    assert failure["predicate"] == "retest_not_adjacent"


def test_live_tcb_dedupes_identical_bars_and_fetches_headroom_for_max_window(
    monkeypatch,
) -> None:
    """Max n=6 retest must survive duplicate completed bars and a forming tail."""
    _live_environment(monkeypatch)
    n = 6
    start = datetime(2026, 12, 3, 4, 0, tzinfo=timezone.utc)
    rows = []
    # 15 prior + 6 compression + 1 breakout + 1 retest = 23 completed bars.
    for i in range(15 + n + 2):
        close = 100 + i if i < 15 else 114
        high, low = close + 2, close - 2
        opening, volume = close - 1, 100
        if i == 15 + n:  # breakout bar
            opening, close, low, high, volume = 115, 118, 115, 118, 150
        elif i == 15 + n + 1:  # retest bar
            opening, close, low, high, volume = 116.2, 117.3, 115.8, 117.5, 120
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
    anchor = rows[-1]["timestamp"]
    # Add two duplicate completed bars (with differing metadata only) + 1 forming tail.
    dup_a = {**rows[-3], "source": "backfill"}
    dup_b = {**rows[-1], "source": "ws"}
    forming = {
        **rows[-1],
        "timestamp": anchor + timedelta(minutes=1),
        "is_complete": False,
        "is_provisional": True,
    }
    history_rows = [*rows[:-3], rows[-3], dup_a, rows[-2], rows[-1], dup_b, forming]
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(compression_bars=n),
        _History(history_rows),
    )
    symbol, context = _live_context(rows, "CE")

    signal = strategy.generate_signal(symbol, context, 100.0)
    assert signal is not None
    assert signal.metadata["setup_type"] == "underlying_trend_compression_retest"


def test_live_tcb_fails_closed_on_conflicting_duplicate_completed_bar(
    monkeypatch,
) -> None:
    """Conflicting OHLCV for the same finalized minute must fail closed."""
    _live_environment(monkeypatch)
    rows = _retest_rows("CE")
    symbol, context = _live_context(rows, "CE")
    conflict = {
        **rows[-2],
        "close": rows[-2]["close"] + 1.0,
        "high": rows[-2]["high"] + 1.0,
    }
    history_rows = [*rows[:-2], rows[-2], conflict, rows[-1]]
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(history_rows)
    )

    assert strategy.generate_signal(symbol, context, 100.0) is None
    assert strategy.last_no_vote_reason == "trend_compression_conflicting_bar"


def test_live_tcb_remembers_earlier_accepted_setup_after_later_acceptance(
    monkeypatch,
) -> None:
    """Accepting a newer setup must not erase memory of an earlier accepted setup."""
    _live_environment(monkeypatch)
    rows = _retest_rows("CE")
    symbol, context = _live_context(rows, "CE")
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    signal = strategy.generate_signal(symbol, context, 100.0)
    assert signal is not None
    first_id = signal.metadata["setup_id"]
    strategy.notify_entry_accepted("CE", setup_id=first_id)
    strategy.notify_entry_accepted("CE", setup_id="tcb:NFO:NIFTY26DECFUT:CE:later")

    assert strategy.generate_signal(symbol, context, 100.0) is None
    assert strategy.last_no_vote_reason == "trend_compression_setup_consumed"


def test_live_tcb_allows_out_of_window_conflict_and_blocks_in_window_conflict(
    monkeypatch,
) -> None:
    """Conflicts outside the causal decision window must not veto an intact setup."""
    _live_environment(monkeypatch)
    n = 6
    start = datetime(2026, 12, 3, 4, 0, tzinfo=timezone.utc)
    # Build 26 completed bars (3 extra older bars before the 23-bar decision window).
    extra = 3
    total = 15 + n + 2 + extra
    rows = []
    for i in range(total):
        j = i - extra
        close = 100 + max(0, j) if j < 15 else 114
        high, low = close + 2, close - 2
        opening, volume = close - 1, 100
        if j == 15 + n:
            opening, close, low, high, volume = 115, 118, 115, 118, 150
        elif j == 15 + n + 1:
            opening, close, low, high, volume = 116.2, 117.3, 115.8, 117.5, 120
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
    # Conflict on bar 0 (strictly outside the 23-bar causal window).
    old_conflict = {
        **rows[0],
        "close": rows[0]["close"] + 1.0,
        "high": rows[0]["high"] + 1.0,
    }
    history_rows = [rows[0], old_conflict, *rows[1:]]
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(compression_bars=n),
        _History(history_rows),
    )
    symbol, context = _live_context(rows, "CE")
    assert strategy.generate_signal(symbol, context, 100.0) is not None

    # Conflict inside the 23-bar window must still fail closed.
    in_window_conflict = {
        **rows[-2],
        "close": rows[-2]["close"] + 1.0,
        "high": rows[-2]["high"] + 1.0,
    }
    bad_rows = [*rows[:-2], rows[-2], in_window_conflict, rows[-1]]
    bad_strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(compression_bars=n),
        _History(bad_rows),
    )
    assert bad_strategy.generate_signal(symbol, context, 100.0) is None
    assert bad_strategy.last_no_vote_reason == "trend_compression_conflicting_bar"


def test_live_tcb_durable_dedup_blocks_sibling_strike_after_restart(
    monkeypatch, tmp_path
) -> None:
    """OrderManager's persisted signal_id ledger blocks TCB siblings post-restart."""
    import json
    import logging
    import threading
    from collections import deque

    from nifty_scalper_bot.execution.order_manager_core import OrderManager

    _live_environment(monkeypatch)
    rows = _retest_rows("CE")
    strike_a, context = _live_context(rows, "CE")
    strike_b = "NFO:NIFTY26DEC25050CE"
    strategy = TrendCompressionBreakoutStrategy(
        TrendCompressionBreakoutStrategyConfig(), _History(rows)
    )
    sig_a = strategy.generate_signal(strike_a, context, 100.0)
    sig_b = strategy.generate_signal(strike_b, context, 80.0)
    assert sig_a is not None and sig_b is not None
    assert sig_a.metadata["setup_id"] == sig_b.metadata["setup_id"]
    assert sig_a.deterministic_id == sig_b.deterministic_id

    ledger = tmp_path / "positions.json"
    ledger.write_text(json.dumps({"positions": []}), encoding="utf-8")

    def _stub_om() -> OrderManager:
        om = OrderManager.__new__(OrderManager)
        om._lock = threading.RLock()
        om._signal_history = deque(maxlen=500)
        om._seen_signal_ids = set()
        om._pending_signal_ids = {}
        om._logger = logging.getLogger("test_tcb_durable_dedup")
        om._consumed_signal_state_path = lambda: ledger
        om._trading_date_key = lambda: "2026-12-03"
        return om

    before_restart = _stub_om()
    before_restart._remember_signal(sig_a.deterministic_id)

    after_restart = _stub_om()
    after_restart._restore_consumed_signal_ids()
    assert after_restart._is_duplicate_signal(sig_a.deterministic_id)
    assert after_restart._is_duplicate_signal(sig_b.deterministic_id)
