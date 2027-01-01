from datetime import datetime, timedelta, timezone

from nifty_scalper_bot.strategies.bar_builder import OneMinuteBar
from nifty_scalper_bot.strategies.runner import StrategyRunner


def _bar(ts: datetime, close: float) -> OneMinuteBar:
    return OneMinuteBar(
        open=close,
        high=close,
        low=close,
        close=close,
        volume=10,
        start=ts,
        end=ts + timedelta(seconds=59),
        synthetic=False,
    )


def test_gap_repair_skips_small_option_gap() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._main_loop = None
    runner._gap_repair_inflight = set()
    runner._load_history_cache = lambda _s: []
    runner._logger = type('L', (), {'warning': lambda *a, **k: None})()
    prev_bar = _bar(datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc), 100.0)
    incoming = _bar(datetime(2026, 1, 1, 9, 17, tzinfo=timezone.utc), 101.0)
    repaired = runner._repair_candle_gap('NFO:NIFTY26JAN25000CE', prev_bar, incoming)
    assert repaired == []


def test_gap_repair_does_not_fabricate_underlying_minutes_without_source() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._main_loop = None
    runner._gap_repair_inflight = set()
    runner._load_history_cache = lambda _s: []
    runner._logger = type('L', (), {'warning': lambda *a, **k: None, 'info': lambda *a, **k: None})()
    prev_bar = _bar(datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc), 100.0)
    incoming = _bar(datetime(2026, 1, 1, 9, 20, tzinfo=timezone.utc), 101.0)
    repaired = runner._repair_candle_gap('NSE:NIFTY', prev_bar, incoming)
    assert repaired == []


def test_gap_repair_does_not_create_synthetic_option_bars() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._main_loop = None
    runner._gap_repair_inflight = set()
    runner._load_history_cache = lambda _s: []
    runner._logger = type('L', (), {'warning': lambda *a, **k: None, 'info': lambda *a, **k: None})()
    runner._should_log_throttled = lambda *_a, **_k: False
    prev_bar = _bar(datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc), 100.0)
    incoming = _bar(datetime(2026, 1, 1, 9, 20, tzinfo=timezone.utc), 101.0)
    repaired = runner._repair_candle_gap('NFO:NIFTY26JAN25000CE', prev_bar, incoming)
    assert repaired == []


def test_backfill_skips_in_progress_partial_minute_and_dedupes() -> None:
    """Zerodha minute history includes the current PARTIAL candle. Backfill
    must skip it (the live builder owns the current minute) or the correct
    closed bar is later dropped as out-of-order and indicators keep the
    partial OHLC (observed all-day in the 2026-07-06 Railway logs)."""
    import logging
    from datetime import datetime, timedelta, timezone

    from nifty_scalper_bot.strategies.runner import OneMinuteBar, StrategyRunner

    r = StrategyRunner.__new__(StrategyRunner)
    r._logger = logging.getLogger("test")
    r._last_bar_ts = {}
    r._symbol_history = {}
    r._should_log_throttled = lambda _k, _s: True

    now_min = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    # Monotonic gate: equal-ts duplicate and older bar are both dropped.
    r._last_bar_ts["X"] = now_min
    dup = OneMinuteBar(open=1, high=1, low=1, close=1, volume=0,
                       start=now_min, end=now_min + timedelta(minutes=1))
    r._ingest_bar("X", dup)
    older = OneMinuteBar(open=1, high=1, low=1, close=1, volume=0,
                         start=now_min - timedelta(minutes=2),
                         end=now_min - timedelta(minutes=1))
    r._ingest_bar("X", older)
    assert r._last_bar_ts["X"] == now_min

    # Backfill ingest: current (partial) minute skipped, closed minute kept.
    seen: list = []
    r._ingest_bar = lambda _s, bar, is_backfill=False: seen.append(bar.start)
    r._ingest_historical_bar_unlocked(
        {"symbol": "X", "timestamp": now_min, "open": 1, "high": 1,
         "low": 1, "close": 1, "volume": 0}
    )
    assert seen == [], "partial current-minute bar must not be ingested"
    closed_ts = now_min - timedelta(minutes=1)
    r._ingest_historical_bar_unlocked(
        {"symbol": "X", "timestamp": closed_ts, "open": 1, "high": 1,
         "low": 1, "close": 1, "volume": 0}
    )
    assert seen == [closed_ts]


def test_overlapping_historical_backfill_cannot_duplicate_live_runner_minute() -> None:
    """Delayed history callbacks are idempotent against an already closed bar."""
    import logging

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._logger = logging.getLogger("test_runner_backfill_identity")
    runner._should_log_throttled = lambda *_a: False
    minute = datetime(2026, 10, 21, 3, 52, tzinfo=timezone.utc)
    recent = _bar(minute, 120.0)
    symbol = "NFO:NIFTY26OCT23100CE"
    runner._last_bar_ts = {symbol: minute}
    runner._symbol_history = {symbol: [recent]}

    runner._ingest_bar(symbol, _bar(minute, 121.0), is_backfill=True)
    runner._ingest_bar(
        symbol, _bar(minute - timedelta(minutes=1), 119.0), is_backfill=True
    )

    assert runner._symbol_history[symbol] == [recent]
    assert runner._last_bar_ts[symbol] == minute


def test_gap_repair_accepts_only_observed_historical_minute() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._main_loop = None
    runner._gap_repair_inflight = set()
    runner._should_log_throttled = lambda *_a, **_k: False
    runner._logger = type("L", (), {"info": lambda *a, **k: None})()
    prev = _bar(datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc), 100)
    incoming = _bar(datetime(2026, 1, 1, 9, 20, tzinfo=timezone.utc), 102)
    confirmed = prev.timestamp + timedelta(minutes=2)
    runner._load_history_cache = lambda _s: [
        {
            "timestamp": confirmed,
            "open": 100.5,
            "high": 101.5,
            "low": 100,
            "close": 101,
            "volume": 25,
        }
    ]

    repaired = runner._repair_candle_gap("NFO:NIFTY26JUNFUT", prev, incoming)

    assert len(repaired) == 1
    assert repaired[0].timestamp == confirmed
    assert repaired[0].synthetic is False
    assert repaired[0].volume == 25


def _canonical_live_bar_runner() -> StrategyRunner:
    """Minimal real _ingest_bar path without network, orders or broker state."""
    import logging

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._logger = logging.getLogger("test.canonical_close_live_version")
    runner._lock = __import__("threading").RLock()
    runner._active_symbols = set()
    runner._data_phase = {}
    runner._symbol_state = {}
    runner._symbol_states = {}
    runner._symbol_history = {}
    runner._last_bar_ts = {}
    runner._candle_versions = {"NFO:NIFTY26N1725100CE": 0}
    runner._live_bar_seen = set()
    runner._vwap_state = {}
    runner._hydration_ready_streak = {}
    runner._bracket_manager = None
    runner._update_symbol_readiness = lambda _symbol: None
    runner._should_log_throttled = lambda *_args, **_kwargs: False

    class Indicators:
        def __init__(self):
            self.bars = []

        def update_bar(self, _symbol, bar):
            self.bars.append(bar.timestamp)

        def get_vwap(self, _symbol):
            return 110.0

    runner._indicator_engine = Indicators()
    return runner


def _canonical_test_bar(minute: datetime, source: str) -> dict:
    return {
        "symbol": "NFO:NIFTY26N1725100CE",
        "timestamp": minute,
        "open": 110.0,
        "high": 112.0,
        "low": 109.0,
        "close": 111.0,
        "volume": 65_000,
        "source": source,
    }


def test_closed_ws_and_clock_flush_bars_advance_live_versions() -> None:
    """Only finalized MDM publications change LIVE provenance or live VWAP."""
    symbol = "NFO:NIFTY26N1725100CE"
    now_minute = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    minute = now_minute - timedelta(minutes=3)
    for canonical_source in ("ws_candle", "clock_flush_candle"):
        runner = _canonical_live_bar_runner()
        runner.ingest_historical_bar(_canonical_test_bar(minute, "historical"))
        assert runner._candle_versions[symbol] == 0
        assert runner._data_phase[symbol] == "HYDRATION"
        assert symbol not in runner._live_bar_seen

        closed = _canonical_test_bar(minute + timedelta(minutes=1), canonical_source)
        runner.ingest_historical_bar(closed)
        assert runner._candle_versions[symbol] == 1
        assert runner._data_phase[symbol] == "LIVE"
        assert symbol in runner._live_bar_seen
        assert runner._symbol_state[symbol].vwap == 111.0
        assert len(runner._indicator_engine.bars) == 2

        runner.ingest_historical_bar(closed)
        assert runner._candle_versions[symbol] == 1
        assert len(runner._indicator_engine.bars) == 2

        runner.ingest_historical_bar(
            _canonical_test_bar(minute + timedelta(minutes=2), canonical_source)
        )
        assert runner._candle_versions[symbol] == 2
        assert len(runner._indicator_engine.bars) == 3


def test_rest_history_and_current_partial_never_mark_live() -> None:
    """A current partial bar is never accepted, even with a WS source label."""
    symbol = "NFO:NIFTY26N1725100CE"
    runner = _canonical_live_bar_runner()
    minute = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    runner.ingest_historical_bar(
        _canonical_test_bar(minute - timedelta(minutes=2), "historical")
    )
    runner.ingest_historical_bar(
        _canonical_test_bar(minute - timedelta(minutes=1), "rest_history")
    )
    runner.ingest_historical_bar(_canonical_test_bar(minute, "ws_candle"))
    assert runner._candle_versions[symbol] == 0
    assert runner._data_phase[symbol] == "HYDRATION"
    assert len(runner._indicator_engine.bars) == 2


def test_failed_indicator_update_keeps_completed_candle_retryable(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner._should_skip_live_nifty_candle",
        lambda *_: False,
    )
    runner = _canonical_live_bar_runner()
    symbol = "NFO:NIFTY26N1725100CE"
    minute = datetime(2026, 11, 17, 4, 0, tzinfo=timezone.utc)
    rows = [
        _canonical_test_bar(minute + timedelta(minutes=i), "ws_candle")
        for i in range(2)
    ]
    runner._candle_engines = {
        symbol: SimpleNamespace(get_completed_tail=lambda _limit: rows)
    }
    update = runner._indicator_engine.update_bar

    def unavailable(_symbol, _bar):
        raise RuntimeError("indicator ingestion failed")

    runner._indicator_engine.update_bar = unavailable
    assert runner._ingest_live_canonical_completed_bars(symbol) is None
    assert symbol not in runner._last_bar_ts
    assert not runner._symbol_history.get(symbol)
    assert runner._candle_versions[symbol] == 0

    runner._indicator_engine.update_bar = update
    accepted = runner._ingest_live_canonical_completed_bars(symbol)
    assert accepted is not None
    assert accepted.timestamp == minute + timedelta(minutes=1)
    assert runner._indicator_engine.bars == [row["timestamp"] for row in rows]
    assert runner._candle_versions[symbol] == 2
    assert runner._ingest_live_canonical_completed_bars(symbol) is None


def test_completed_underlying_refresh_precedes_bracket_statistics(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "nifty_scalper_bot.strategies.runner._should_skip_live_nifty_candle",
        lambda *_: False,
    )
    runner = _canonical_live_bar_runner()
    symbol = "NSE:NIFTY"
    runner._candle_versions[symbol] = 0
    minute = datetime(2026, 11, 17, 4, 0, tzinfo=timezone.utc)
    observed: list[str] = []
    runner._strategy_manager = SimpleNamespace(
        _regime_manager=SimpleNamespace(request_refresh=observed.append)
    )
    runner._bracket_manager = SimpleNamespace()

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("ATR unavailable")

    runner._indicator_engine.compute_atr = unavailable
    runner._ingest_bar(symbol, _bar(minute, 24_000.0))
    assert runner._last_bar_ts[symbol] == minute
    assert runner._indicator_engine.bars == [minute]
    assert observed == [symbol]
    runner._ingest_bar(symbol, _bar(minute, 24_000.0))
    assert observed == [symbol]


def test_missing_single_minute_requests_canonical_recovery_without_disk_cache() -> None:
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    symbol = "NFO:NIFTY26JUNFUT"
    runner._main_loop = SimpleNamespace(is_running=lambda: True)
    runner._candle_engines = {
        symbol: SimpleNamespace(get_completed_tail=lambda _limit: [])
    }
    runner._load_history_cache = lambda _s: (_ for _ in ()).throw(
        AssertionError("live gap recovery must not read the disk cache")
    )
    runner._required_bars_for_symbol = lambda _s: 40
    runner._history_role_for_symbol = lambda _s: "futures_context"
    calls = []
    runner._schedule_runtime_history_ensure = lambda *a, **k: calls.append((a, k))
    previous = _bar(datetime(2026, 12, 4, 4, 0, tzinfo=timezone.utc), 100.0)
    incoming = _bar(previous.timestamp + timedelta(minutes=2), 102.0)

    assert runner._repair_candle_gap(symbol, previous, incoming) == []
    assert len(calls) == 1
    assert calls[0][0] == (symbol,)
    assert calls[0][1]["phase"] == "recovery"
    assert calls[0][1]["reason"] == "recovery_gap_fill"
    assert calls[0][1]["required_bars"] == 40


def test_nonselected_basket_gap_uses_bounded_readiness_repair_when_flat() -> None:
    from types import SimpleNamespace

    symbol = "NFO:NIFTY26DEC26000CE"
    previous = _bar(datetime(2026, 12, 10, 4, 0, tzinfo=timezone.utc), 100.0)
    incoming = _bar(previous.timestamp + timedelta(minutes=2), 102.0)
    for role, in_basket, position, pending, expected in (
        ("option_context", True, False, False, False),
        ("option_context", True, True, False, True),
        ("option_context", True, False, True, True),
        ("option_context", False, False, False, True),
        ("selected_option", True, False, False, True),
    ):
        runner = StrategyRunner.__new__(StrategyRunner)
        runner._main_loop = SimpleNamespace(is_running=lambda: True)
        runner._candle_engines = {
            symbol: SimpleNamespace(get_completed_tail=lambda _limit: [])
        }
        runner._active_basket_all_symbols = {symbol} if in_basket else set()
        runner._runtime_history_ensurer = lambda *a, **k: None
        runner._position_manager = SimpleNamespace(
            has_position=lambda _s: position,
            get_pending_orders=lambda _s: [object()] if pending else [],
        )
        runner._required_bars_for_symbol = lambda _s: 5
        runner._history_role_for_symbol = lambda _s: role
        calls = []
        runner._schedule_runtime_history_ensure = lambda *a, **k: calls.append((a, k))

        assert runner._repair_candle_gap(symbol, previous, incoming) == []
        assert bool(calls) is expected


def test_overnight_gap_does_not_request_intraday_recovery() -> None:
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    symbol = "NFO:NIFTY26JUNFUT"
    runner._main_loop = SimpleNamespace(is_running=lambda: True)
    runner._candle_engines = {
        symbol: SimpleNamespace(get_completed_tail=lambda _limit: [])
    }

    def unexpected_recovery(*args, **kwargs):
        raise AssertionError("overnight closure is not an intraday gap")

    runner._schedule_runtime_history_ensure = unexpected_recovery
    previous = _bar(datetime(2026, 12, 3, 9, 59, tzinfo=timezone.utc), 100.0)
    incoming = _bar(datetime(2026, 12, 4, 3, 45, tzinfo=timezone.utc), 102.0)
    assert runner._repair_candle_gap(symbol, previous, incoming) == []


def test_retired_option_gap_does_not_rehydrate_after_committed_rotation() -> None:
    from types import SimpleNamespace

    symbol = "NFO:NIFTY26DEC26000CE"
    ce = "NFO:NIFTY26DEC25650CE"
    pe = "NFO:NIFTY26DEC25650PE"
    previous = _bar(datetime(2026, 12, 16, 8, 50, tzinfo=timezone.utc), 100.0)
    incoming = _bar(previous.timestamp + timedelta(minutes=2), 102.0)
    for committed, pending_selection, position, pending_order, expected in (
        (True, False, False, False, False),
        (False, False, False, False, True),
        (True, True, False, False, True),
        (True, False, True, False, True),
        (True, False, False, True, True),
    ):
        runner = StrategyRunner.__new__(StrategyRunner)
        runner._main_loop = SimpleNamespace(is_running=lambda: True)
        runner._candle_engines = {
            symbol: SimpleNamespace(get_completed_tail=lambda _limit: [])
        }
        runner._active_basket_all_symbols = {ce, pe} if committed else set()
        runner._active_selected_ce = ce
        runner._active_selected_pe = pe
        runner._active_option_symbols = {ce, pe}
        runner._pending_selected_ce = symbol if pending_selection else None
        runner._runtime_history_ensurer = lambda *a, **k: None
        runner._position_manager = SimpleNamespace(
            has_position=lambda _s: position,
            get_pending_orders=lambda _s: [object()] if pending_order else [],
        )
        runner._required_bars_for_symbol = lambda _s: 5
        runner._history_role_for_symbol = lambda _s: "option_context"
        calls = []
        runner._schedule_runtime_history_ensure = lambda *a, **k: calls.append((a, k))

        assert runner._repair_candle_gap(symbol, previous, incoming) == []
        assert bool(calls) is expected


def test_futures_session_gap_no_vote_schedules_throttled_canonical_recovery() -> None:
    """Gap no-votes must trigger canonical futures recovery without hammering REST."""
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    runner._schedule_runtime_history_ensure = lambda *a, **k: (
        calls.append((a, k)) or True
    )
    decision = SimpleNamespace(
        no_vote_reason_counts={"orb_post_range_data_gap": 1},
        strategy_reasons={"ORBPro": "orb_post_range_data_gap"},
    )

    assert runner._maybe_schedule_futures_session_gap_recovery(decision, now=100.0)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("NFO:NIFTY26DECFUT",)
    assert kwargs["role"] == "futures_context"
    assert kwargs["phase"] == "recovery"
    assert kwargs["reason"] == "recovery_gap_fill"
    assert kwargs["required_bars"] == 40
    assert kwargs["target_bars"] >= 375

    # Throttled within 60s window.
    assert not runner._maybe_schedule_futures_session_gap_recovery(decision, now=120.0)
    assert len(calls) == 1

    # Retries after cooldown elapses.
    assert runner._maybe_schedule_futures_session_gap_recovery(decision, now=161.0)
    assert len(calls) == 2


def test_non_gap_no_vote_does_not_schedule_futures_gap_recovery() -> None:
    """Unrelated strategy no-votes must never trigger historical recovery calls."""
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    calls: list[object] = []
    runner._schedule_runtime_history_ensure = (
        lambda *a, **k: calls.append((a, k)) or True
    )
    decision = SimpleNamespace(
        no_vote_reason_counts={"no_fresh_underlying_breakout": 1},
        strategy_reasons={"ORBPro": "no_fresh_underlying_breakout"},
    )

    assert not runner._maybe_schedule_futures_session_gap_recovery(decision, now=100.0)
    assert calls == []


def test_orb_not_ready_with_verified_opening_range_gap_schedules_recovery() -> None:
    """After 09:30 IST, a missing opening-range bar triggers canonical recovery."""
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    session_open = datetime(2026, 12, 3, 9, 15, tzinfo=ist).astimezone(timezone.utc)
    # Missing 09:20 IST inside the opening range, with 09:35 IST bar present.
    bars = [
        {"timestamp": session_open + timedelta(minutes=m), "is_complete": True}
        for m in range(21)
        if m != 5
    ]
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    runner._indicator_engine = SimpleNamespace(
        get_history=lambda _sym, count=None, field="close": bars
    )
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    runner._schedule_runtime_history_ensure = lambda *a, **k: (
        calls.append((a, k)) or True
    )
    decision = SimpleNamespace(
        no_vote_reason_counts={"underlying_orb_not_ready": 1},
        strategy_reasons={"ORBPro": "underlying_orb_not_ready"},
    )

    assert runner._maybe_schedule_futures_session_gap_recovery(
        decision,
        now=200.0,
        now_dt=datetime(2026, 12, 3, 9, 36, tzinfo=ist),
    )
    assert len(calls) == 1
    assert calls[0][1]["reason"] == "recovery_gap_fill"


def test_orb_not_ready_ignores_stale_previous_session_bars() -> None:
    """Previous-session bars with a gap must not trigger today's recovery."""
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    yesterday_open = datetime(2026, 12, 2, 9, 15, tzinfo=ist).astimezone(timezone.utc)
    bars = [
        {"timestamp": yesterday_open + timedelta(minutes=m), "is_complete": True}
        for m in range(21)
        if m != 5
    ]
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    runner._indicator_engine = SimpleNamespace(
        get_history=lambda _sym, count=None, field="close": bars
    )
    calls: list[object] = []
    runner._schedule_runtime_history_ensure = lambda *a, **k: (
        calls.append((a, k)) or True
    )
    decision = SimpleNamespace(
        no_vote_reason_counts={"underlying_orb_not_ready": 1},
        strategy_reasons={"ORBPro": "underlying_orb_not_ready"},
    )
    assert not runner._maybe_schedule_futures_session_gap_recovery(
        decision,
        now=200.0,
        now_dt=datetime(2026, 12, 3, 9, 40, tzinfo=ist),
    )
    assert calls == []


def test_futures_gap_recovery_throttles_before_scan_and_on_failed_schedule() -> None:
    """Throttle must run before scanning history and apply even if scheduling fails."""
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    scan_calls = 0

    def _get_history(_sym, count=None, field="close"):
        nonlocal scan_calls
        scan_calls += 1
        return []

    runner._indicator_engine = SimpleNamespace(get_history=_get_history)
    schedule_calls = 0

    def _schedule_fail(*_a, **_k):
        nonlocal schedule_calls
        schedule_calls += 1
        return False

    runner._schedule_runtime_history_ensure = _schedule_fail
    gap_decision = SimpleNamespace(
        no_vote_reason_counts={"orb_post_range_data_gap": 1},
        strategy_reasons={"ORBPro": "orb_post_range_data_gap"},
    )
    assert not runner._maybe_schedule_futures_session_gap_recovery(
        gap_decision, now=100.0
    )
    assert schedule_calls == 1

    # Second call within 60s returns early before scanning history or re-scheduling.
    orb_decision = SimpleNamespace(
        no_vote_reason_counts={"underlying_orb_not_ready": 1},
        strategy_reasons={"ORBPro": "underlying_orb_not_ready"},
    )
    assert not runner._maybe_schedule_futures_session_gap_recovery(
        orb_decision, now=120.0
    )
    assert scan_calls == 0
    assert schedule_calls == 1


def test_pending_gap_reasons_survive_winning_strategy_signal() -> None:
    """R7: Another strategy emitting a signal must not suppress ORB gap recovery."""
    import threading

    from nifty_scalper_bot.core.strategy_manager import StrategyManager

    sm = StrategyManager.__new__(StrategyManager)
    sm._signal_observability_lock = threading.RLock()
    sm._strategy_no_vote_counts_window = {}
    sm._strategy_no_vote_counts_total = {}
    sm._record_strategy_no_vote_observability(
        "ORBPro",
        "orb_post_range_data_gap",
        indicators={"active_futures_symbol": "NFO:NIFTY26DECFUT"},
    )

    drained = sm.pop_pending_futures_gap_reasons()
    assert drained == frozenset({("NFO:NIFTY26DECFUT", "orb_post_range_data_gap")})
    assert sm.pop_pending_futures_gap_reasons() == frozenset()

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    calls: list[dict[str, object]] = []
    runner._schedule_runtime_history_ensure = lambda *_a, **k: calls.append(k) or True
    assert runner._maybe_schedule_futures_session_gap_recovery(
        extra_reasons=(reason for _, reason in drained), now=100.0
    )
    assert len(calls) == 1
    assert calls[0]["reason"] == "recovery_gap_fill"


def test_internal_futures_gap_forces_recovery_and_restores_orb(monkeypatch) -> None:
    """R5: Count-sufficient gapped futures history repairs via force=True for ORB."""
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.strategies.elite_strategies.config_models import (
        ORBProStrategyConfig,
    )
    from nifty_scalper_bot.strategies.elite_strategies.orb_pro import ORBProStrategy

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_BALANCED_RANGE_MAX_ATR", "2.0")
    ist = ZoneInfo("Asia/Kolkata")
    session_open = datetime(2026, 9, 1, 9, 15, tzinfo=ist).astimezone(timezone.utc)
    future = "NFO:NIFTY26SEPFUT"
    ce = "NFO:NIFTY26SEP24050CE"

    def _mk(minute: int, o: float, h: float, lo: float, c: float, v: float = 1000.0):
        return {
            "timestamp": session_open + timedelta(minutes=minute),
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": v,
            "is_complete": True,
            "is_provisional": False,
        }

    # Build 50 completed minutes (> required_bars=40) with one breakout on bar 49.
    full_bars = [
        _mk(
            m,
            24000.0,
            24020.0 if m == 8 else 24012.0,
            23980.0 if m == 4 else 23992.0,
            24000.0,
        )
        for m in range(49)
    ]
    full_bars.append(_mk(49, 24008.0, 24034.0, 24006.0, 24030.0, v=3000.0))
    # Remove minute 32 internally (49 bars left > required_bars=40).
    gapped_bars = [b for b in full_bars if b["timestamp"] != full_bars[32]["timestamp"]]
    assert len(gapped_bars) > 40

    cache = list(gapped_bars)

    class _Engine:
        def get_history(self, _sym, count=None, *, field="close"):
            rows = cache[-count:] if count else cache
            return rows if field == "bars" else [r["close"] for r in rows]

    orb = ORBProStrategy(ORBProStrategyConfig(orb_minutes=15), _Engine())
    indicators = {
        "history_count": 100,
        "open": 48.0,
        "high": 52.0,
        "low": 47.0,
        "close": 51.0,
        "atr": 4.0,
        "volume": 2000.0,
        "avg_volume": 1000.0,
        "underlying_direction_bias": "CE",
        "direction_bias": "CE",
        "regime": "TREND_UP",
        "spread_pct": 0.3,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "stale_data_used": False,
        "futures_symbol": future,
        "spot_symbol": "NSE:NIFTY",
        "futures_vwap_slope": 1.0,
        "latest_bar_ts": full_bars[-1]["timestamp"].timestamp(),
    }
    assert orb.generate_signal(ce, indicators, 50.0) is None
    assert orb.last_no_vote_reason == "orb_post_range_data_gap"

    # Execute the actual async app coordinator with an in-memory history provider.
    import asyncio

    from nifty_scalper_bot.core import app

    force_flags: list[bool] = []

    async def ensure_history(_sym, **kwargs):
        force = kwargs["force"]
        force_flags.append(force)
        if force:
            existing = {b["timestamp"]: b for b in cache}
            for bar in full_bars:
                existing.setdefault(bar["timestamp"], bar)
            cache[:] = [existing[t] for t in sorted(existing)]
        return SimpleNamespace(failure_reason=None)

    mdm = SimpleNamespace(
        ensure_history=ensure_history,
        get_ohlc_bars=lambda _sym: cache,
        history_capacity_for=lambda *_a: 1000,
    )
    sync = SimpleNamespace(
        sync_history_from_mdm=lambda *_a, **_k: SimpleNamespace(
            runner_bars=len(cache),
            indicator_bars=len(cache),
            success=True,
            failure_reason=None,
        )
    )
    ctx = SimpleNamespace(market_data_manager=mdm, strategy_runner=sync)

    def _schedule(sym, **kwargs):
        result = asyncio.run(
            app._ensure_symbol_runtime_history_canonical(ctx, sym, **kwargs)
        )
        return result.minimum_ready

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = future
    runner._required_bars_for_symbol = lambda _s: 40
    runner._futures_gap_recovery_requested_at = {}
    runner._schedule_runtime_history_ensure = _schedule
    decision = SimpleNamespace(
        no_vote_reason_counts={orb.last_no_vote_reason: 1},
        strategy_reasons={"ORBPro": orb.last_no_vote_reason},
    )

    assert runner._maybe_schedule_futures_session_gap_recovery(decision, now=500.0)
    assert force_flags == [True]
    assert len(cache) == 50

    recovered = orb.generate_signal(ce, indicators, 50.0)
    assert recovered is not None
    assert recovered.metadata["entry_branch"] == "momentum"


def test_negative_gap_scan_throttled_without_blocking_confirmed_gap() -> None:
    from types import SimpleNamespace

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40
    scans = []
    runner._indicator_engine = SimpleNamespace(
        get_history=lambda *_a, **_k: scans.append(True) or []
    )
    runner._schedule_runtime_history_ensure = lambda *_a, **_k: True
    for now in (100.0, 101.0):
        assert not runner._maybe_schedule_futures_session_gap_recovery(
            extra_reasons={"underlying_orb_not_ready"}, now=now
        )
    assert len(scans) == 1
    assert runner._maybe_schedule_futures_session_gap_recovery(
        extra_reasons={"orb_post_range_data_gap"}, now=102.0
    )


def test_gap_scheduler_exception_is_nonfatal() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._active_futures_symbol = "NFO:NIFTY26DECFUT"
    runner._required_bars_for_symbol = lambda _s: 40

    def fail(*_a, **_k):
        raise RuntimeError("recovery unavailable")

    runner._schedule_runtime_history_ensure = fail
    assert not runner._maybe_schedule_futures_session_gap_recovery(
        extra_reasons={"orb_post_range_data_gap"}, now=100.0
    )
