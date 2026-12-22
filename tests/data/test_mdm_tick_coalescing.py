from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import nifty_scalper_bot.data.market_data_manager as market_data_module
from nifty_scalper_bot.data.market_data_manager import MarketDataManager


def _make_mdm():
    mdm = MarketDataManager(kite=None)
    mdm._symbol_by_token[1] = "NFO:NIFTY26JUN24000CE"
    mdm._symbol_to_token["NFO:NIFTY26JUN24000CE"] = 1
    return mdm


def _set_pending_far(mdm, symbol="NFO:NIFTY26JUN24000CE", *, enqueued_mono=None):
    tick = {"symbol": symbol, "last_price": 1, "timestamp": 1}
    if enqueued_mono is not None:
        tick["_mdm_enqueued_mono"] = enqueued_mono
    mdm._pending_far_ticks[symbol] = tick
    mdm._pending_tick_count = max(0, int(getattr(mdm, "_pending_tick_count", 0))) + 1
    if enqueued_mono is not None:
        mdm._pending_heap_push_locked(tick, symbol)
    return tick


def _set_pending_queue(mdm, symbol, tick):
    mdm._pending_tick_queues[symbol].append(tick)
    mdm._pending_tick_count = max(0, int(getattr(mdm, "_pending_tick_count", 0))) + 1
    mdm._pending_heap_push_locked(tick, symbol)


async def _stop_mdm(mdm):
    await mdm.stop_tick_drain(timeout=1.0)
    task = getattr(mdm, "_tick_consumer_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        mdm._tick_consumer_task = None


@pytest.mark.asyncio
async def test_threadsafe_tick_ingress_coalesces_and_loop_runs(monkeypatch):
    mdm = _make_mdm()
    processed = []
    monkeypatch.setattr(
        mdm, "_process_queued_tick", lambda raw: processed.append(dict(raw))
    )
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)

    def submit():
        for i in range(50_000):
            mdm._enqueue_tick_threadsafe(
                {
                    "instrument_token": 1,
                    "last_price": i,
                    "timestamp": i,
                }
            )

    thread = threading.Thread(target=submit)
    thread.start()
    unrelated_ticks = 0
    while thread.is_alive():
        unrelated_ticks += 1
        await asyncio.sleep(0)
    thread.join()
    await asyncio.sleep(0.05)
    stats = mdm.get_tick_pressure_stats()
    assert stats["drain_callbacks_scheduled"] < 1_000
    assert stats["coalesced_total"] > 0
    assert stats["pending_max_seen"] < 50_000
    assert unrelated_ticks > 0
    assert processed
    assert processed[-1]["last_price"] == 49_999
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_selected_ticks_span_multiple_budget_batches_without_loss(monkeypatch):
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm.set_open_position_symbols([symbol])
    processed = []
    monkeypatch.setattr(mdm, "_tick_drain_batch_size", 3)
    monkeypatch.setattr(mdm, "_tick_drain_budget_s", 0.000001)
    monkeypatch.setattr(
        mdm, "_process_queued_tick", lambda raw: processed.append(raw["last_price"])
    )
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)
    for i in range(10):
        mdm._enqueue_tick_threadsafe(
            {
                "instrument_token": 1,
                "last_price": i,
                "timestamp": i,
            }
        )
    await mdm.drain_pending_ticks(timeout=2.0)
    assert processed == list(range(10))
    stats = mdm.get_tick_pressure_stats()
    assert stats["unexplained_loss"] == 0
    assert stats["max_active_drains"] == 1
    await _stop_mdm(mdm)


@pytest.mark.parametrize("token", [1, 3, 4])
def test_required_tick_backlog_is_bounded_and_keeps_latest_tick(token: int) -> None:
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    mdm._tick_queue_maxsize = 5
    loop = asyncio.new_event_loop()
    try:
        for second in range(20):
            mdm._enqueue_latest_tick_for_drain(
                _ws_tick(token, 100 + second, second), loop
            )

        stats = mdm.get_tick_pressure_stats()
        pending = mdm._pop_pending_tick_batch()

        assert stats["pending_tick_count"] <= mdm._tick_queue_maxsize
        assert pending[-1]["last_price"] == 119
        assert stats["unexplained_loss"] == 0
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_direct_push_tick_uses_bounded_drain(monkeypatch):
    mdm = _make_mdm()
    processed = []
    monkeypatch.setattr(
        mdm, "_process_queued_tick", lambda raw: processed.append(raw["last_price"])
    )
    mdm.set_event_loop(asyncio.get_running_loop())
    await mdm.push_tick({"instrument_token": 1, "last_price": 10, "timestamp": 1})
    await mdm.drain_pending_ticks(timeout=2.0)
    assert processed == [10]
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_slow_tick_processing_does_not_block_event_loop(monkeypatch):
    """An indivisible tick must not execute on the asyncio owner thread."""
    mdm = _make_mdm()
    owner_thread = threading.get_ident()
    worker_threads: list[int] = []
    processed = threading.Event()

    def _slow_tick(_raw):
        worker_threads.append(threading.get_ident())
        time.sleep(0.12)
        processed.set()

    monkeypatch.setattr(mdm, "_process_queued_tick", _slow_tick)
    mdm.set_event_loop(asyncio.get_running_loop())
    mdm._enqueue_tick_threadsafe(
        {"instrument_token": 1, "last_price": 10, "timestamp": 1}
    )

    started = time.monotonic()
    await asyncio.sleep(0.01)
    loop_delay = time.monotonic() - started
    await mdm.drain_pending_ticks(timeout=2.0)

    assert loop_delay < 0.06
    assert worker_threads
    assert worker_threads[0] != owner_thread
    assert processed.is_set()
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_malformed_ticks_are_bounded_and_accounted(monkeypatch):
    mdm = _make_mdm()
    mdm.set_event_loop(asyncio.get_running_loop())
    for _ in range(100):
        mdm._enqueue_tick_threadsafe({"last_price": 1})
    await asyncio.sleep(0.01)
    stats = mdm.get_tick_pressure_stats()
    assert stats["pending_ticks"] == 0
    assert stats["dropped_by_reason"]["missing_symbol_token"] == 100
    assert stats["unexplained_loss"] == 0
    await _stop_mdm(mdm)


def _wire_symbols(mdm):
    mapping = {
        1: "NFO:NIFTY26JUN24000CE",
        2: "NFO:NIFTY26JUN24000PE",
        3: "NSE:NIFTY",
        4: "NFO:NIFTY26JUNFUT",
        5: "NFO:NIFTY26JUN25000CE",
    }
    for token, symbol in mapping.items():
        mdm._symbol_by_token[token] = symbol
        mdm._token_to_symbol[token] = symbol
        mdm._symbol_to_token[symbol] = token
        mdm._token_by_symbol[symbol] = token
    mdm.set_active_contract_basket(
        {
            "all_tokens": list(mapping),
            "token_by_symbol": {symbol: token for token, symbol in mapping.items()},
            "spot_symbol": "NSE:NIFTY",
            "spot_token": 3,
            "futures_symbol": "NFO:NIFTY26JUNFUT",
            "selected_ce": "NFO:NIFTY26JUN24000CE",
            "selected_pe": "NFO:NIFTY26JUN24000PE",
            "option_symbols": ["NFO:NIFTY26JUN24000CE", "NFO:NIFTY26JUN24000PE"],
        }
    )
    return mapping


def _ws_tick(
    token: int,
    price: float,
    second: int,
    volume: int | None = None,
    *,
    bid: float | None = None,
    ask: float | None = None,
):
    tick = {
        "instrument_token": token,
        "last_price": price,
        "timestamp": f"2026-06-30T09:15:{second:02d}+00:00",
        "exchange_timestamp": f"2026-06-30T09:15:{second:02d}+00:00",
    }
    if volume is not None:
        tick["volume_traded_today"] = volume
    if bid is not None and ask is not None:
        tick["depth"] = {
            "buy": [{"price": bid, "quantity": 100}],
            "sell": [{"price": ask, "quantity": 100}],
        }
    return tick


@pytest.mark.asyncio
async def test_spot_and_future_protected_context_under_backlog(monkeypatch):
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    monkeypatch.setattr(mdm, "_tick_drain_batch_size", 2)
    monkeypatch.setattr(mdm, "_tick_drain_budget_s", 0.000001)
    mdm.set_event_loop(asyncio.get_running_loop())

    assert mdm._tick_priority("NSE:NIFTY") == (2, "spot_future_context")
    assert mdm._tick_priority("NFO:NIFTY26JUNFUT") == (2, "spot_future_context")

    for tick in [
        _ws_tick(3, 24000, 1),
        _ws_tick(3, 24020, 2),
        _ws_tick(3, 23990, 3),
        _ws_tick(3, 24010, 4),
        _ws_tick(4, 24100, 1, 1000),
        _ws_tick(4, 24130, 2, 1050),
        _ws_tick(4, 24080, 3, 1075),
        _ws_tick(4, 24120, 4, 1100),
    ]:
        mdm._enqueue_tick_threadsafe(tick)
    await mdm.drain_pending_ticks(timeout=3.0)

    spot = mdm._engines["NSE:NIFTY"].current_candle
    fut = mdm._engines["NFO:NIFTY26JUNFUT"].current_candle
    assert spot["open"] == 24000
    assert spot["high"] == 24020
    assert spot["low"] == 23990
    assert spot["close"] == 24010
    assert fut["open"] == 24100
    assert fut["high"] == 24130
    assert fut["low"] == 24080
    assert fut["close"] == 24120
    assert fut["volume"] == 100
    latest = mdm.get_latest_tick("NFO:NIFTY26JUNFUT")
    assert latest["volume_cumulative"] == 1100
    stats = mdm.get_tick_pressure_stats()
    assert stats["unexplained_loss"] == 0
    assert stats["max_active_drains"] == 1
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_open_position_stop_loss_crossing_tick_is_not_silently_lost(monkeypatch):
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm.set_open_position_symbols([symbol])
    monkeypatch.setattr(mdm, "_tick_drain_batch_size", 2)
    monkeypatch.setattr(mdm, "_tick_drain_budget_s", 0.000001)
    seen_prices: list[float] = []
    mdm.subscribe(symbol, lambda tick: seen_prices.append(float(tick["ltp"])))
    mdm.set_event_loop(asyncio.get_running_loop())

    for i, price in enumerate([101.0, 99.0, 94.5, 98.0], start=1):
        mdm._enqueue_tick_threadsafe(
            _ws_tick(1, price, i, bid=price - 0.1, ask=price + 0.1)
        )
    await mdm.drain_pending_ticks(timeout=3.0)

    assert 94.5 in seen_prices
    assert min(seen_prices) == 94.5
    stats = mdm.get_tick_pressure_stats()
    assert stats["unexplained_loss"] == 0
    assert stats["max_active_drains"] == 1
    await _stop_mdm(mdm)


def test_old_basket_symbol_removed_from_watchdog_critical_set():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    old = "NFO:NIFTY26JUN25000CE"
    mdm._active_subscribed_symbols.add(old)
    mdm._tracked_symbols.add(old)
    mdm._symbols_with_tick.add(old)
    mdm._last_valid_live_tick_mono[old] = 1.0

    mdm.reconcile_active_subscriptions({1, 2, 3, 4})

    assert old not in mdm._required_live_symbols()
    assert old not in mdm._active_subscribed_symbols
    assert old not in mdm._tracked_symbols
    assert old not in mdm._symbols_with_tick


def test_open_position_symbol_remains_required_after_basket_drift():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    old = "NFO:NIFTY26JUN25000CE"
    mdm.set_open_position_symbols([old])
    mdm._active_subscribed_symbols.add(old)
    mdm._tracked_symbols.add(old)
    mdm._symbols_with_tick.add(old)

    mdm.reconcile_active_subscriptions({1, 2, 3, 4})

    assert old in mdm._required_live_symbols()
    assert old in mdm._active_subscribed_symbols
    assert old in mdm._tracked_symbols


def test_one_stale_noncritical_option_does_not_restart_full_ws(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    stale = "NFO:NIFTY26JUN24000CE"
    now = time.monotonic()
    mdm._symbols_with_tick.update(mdm._required_live_symbols())
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)),
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("global restart should be suppressed"),
    )

    mdm._check_zombie_ticks()

    assert rest_requests == [(stale, "ws_symbol_stale_recovery")]


def test_spot_and_futures_stale_use_symbol_recovery_when_transport_healthy(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    required = mdm._required_live_symbols()
    mdm._symbols_with_tick.update(required)
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now - 120.0
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUNFUT"] = now - 120.0
    mdm._required_symbol_since_mono["NSE:NIFTY"] = now - 120.0
    mdm._required_symbol_since_mono["NFO:NIFTY26JUNFUT"] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests: list[tuple[str, str]] = []
    resubscribed: list[bool] = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)) or True,
    )
    monkeypatch.setattr(
        mdm, "_reconcile_ws_subscriptions", lambda: resubscribed.append(True)
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("healthy transport must not restart globally"),
    )

    mdm._check_zombie_ticks()

    assert {symbol for symbol, _ in rest_requests} == {"NSE:NIFTY"}
    assert resubscribed == [True]


def test_heartbeat_stale_triggers_single_global_restart(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    required = mdm._required_live_symbols()
    mdm._symbols_with_tick.update(required)
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now - 120.0
        mdm._required_symbol_since_mono[sym] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now - 120.0
    restarted: list[bool] = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: False)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restarted.append(True)
    )

    mdm._check_zombie_ticks()

    assert restarted == [True]


def test_rest_fallback_does_not_mark_ws_tick_freshness():
    mdm = MarketDataManager(kite=None)
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._ingest_normalized_tick(
        {"symbol": symbol, "ltp": 10.0, "timestamp": time.time(), "source": "rest"}
    )

    assert mdm.time_since_last_any_tick(symbol) is not None
    assert mdm.time_since_last_live_ws_tick(symbol) is None


def test_valid_ws_tick_updates_canonical_live_timestamp():
    mdm = MarketDataManager(kite=None)
    symbol = "NFO:NIFTY26JUN24000CE"
    token = 24000
    assert mdm.request_token_subscription(token, symbol=symbol)
    mdm._ingest_normalized_tick(
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": 10.0,
            "timestamp": time.time(),
            "source": "ws",
        }
    )

    assert mdm.time_since_last_live_ws_tick(symbol) is not None
    assert mdm.time_since_last_live_ws_tick(symbol) < 1.0


def test_time_since_last_live_ws_tick_returns_none_without_ws_tick():
    mdm = MarketDataManager(kite=None)
    assert mdm.time_since_last_live_ws_tick("NFO:NIFTY26JUN24000CE") is None


def test_required_symbol_without_current_generation_tick_is_not_fresh(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    missing = "NFO:NIFTY26JUN24000CE"
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required - {missing}:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._desired_tokens.add(1)
    mdm._dispatched_subscriptions.add(1)
    mdm._confirmed_subscriptions.add(1)
    mdm._required_symbol_since_mono[missing] = now - 120.0
    mdm._required_symbol_missing_grace_sec = 1.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)),
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("never-ticked one option must not restart globally"),
    )

    readiness = mdm.classify_live_tick_readiness(missing, 1, max_age_s=60.0)
    assert mdm.time_since_last_live_ws_tick(missing) is None
    assert readiness["tick_age_s"] is None
    assert readiness["current_generation_tick_received"] is False
    assert readiness["current_generation_tick_received"] is False
    assert readiness["reason"] == "current_generation_tick_pending"

    mdm._check_zombie_ticks()

    assert rest_requests == [(missing, "ws_symbol_stale_recovery")]


def test_basket_reentry_same_token_requires_new_current_generation_tick():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    symbol = "NFO:NIFTY26JUN24000CE"
    token = 1
    mdm._begin_subscription_generation_locked(
        symbol, token, reason="test_initial_entry"
    )
    mdm._desired_tokens.add(token)
    mdm._dispatched_subscriptions.add(token)
    mdm._confirmed_subscriptions.add(token)
    mdm._ingest_normalized_tick(
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": 10.0,
            "timestamp": time.time(),
            "source": "ws",
        }
    )
    old_generation = mdm._symbol_subscription_generation[symbol]
    assert mdm.classify_live_tick_readiness(symbol, token, max_age_s=60.0)["ready"]

    mdm.set_active_contract_basket(
        {
            "all_tokens": [2, 3, 4],
            "token_by_symbol": {
                "NFO:NIFTY26JUN24000PE": 2,
                "NSE:NIFTY": 3,
                "NFO:NIFTY26JUNFUT": 4,
            },
            "spot_symbol": "NSE:NIFTY",
            "spot_token": 3,
            "futures_symbol": "NFO:NIFTY26JUNFUT",
            "selected_pe": "NFO:NIFTY26JUN24000PE",
            "option_symbols": ["NFO:NIFTY26JUN24000PE"],
        }
    )
    mdm.reconcile_active_subscriptions({2, 3, 4})
    assert symbol not in mdm._required_live_symbols()
    assert mdm.time_since_last_live_ws_tick(symbol) is None

    assert mdm.request_token_subscription(token, symbol=symbol)
    mdm._dispatched_subscriptions.add(token)
    mdm._confirmed_subscriptions.add(token)
    reentered = mdm.classify_live_tick_readiness(symbol, token, max_age_s=60.0)
    assert mdm._symbol_subscription_generation[symbol] > old_generation
    assert reentered["ready"] is False
    assert reentered["tick_age_s"] is None
    assert reentered["current_generation_tick_received"] is False
    assert reentered["reason"] == "current_generation_tick_pending"

    mdm._symbol_first_tick_generation[symbol] = old_generation
    mdm._last_valid_live_tick_mono[symbol] = time.monotonic()
    old_tick = mdm.classify_live_tick_readiness(symbol, token, max_age_s=60.0)
    assert old_tick["ready"] is False
    assert old_tick["reason"] == "subscription_generation_mismatch"


@pytest.mark.asyncio
async def test_stale_scheduled_drain_with_done_task_is_repaired_once(monkeypatch):
    mdm = _make_mdm()
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)
    done_task = loop.create_task(asyncio.sleep(0))
    await done_task
    mdm._tick_drain_task = done_task
    mdm._tick_drain_scheduled = True
    mdm._tick_drain_callbacks_scheduled = 2
    mdm._tick_drain_callbacks_completed = 1
    _set_pending_far(mdm)
    mdm._schedule_tick_drain_locked(loop)
    mdm._schedule_tick_drain_locked(loop)
    await asyncio.sleep(0)

    assert mdm.get_tick_pressure_stats()["callbacks_scheduled"] == 3
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_cancelled_scheduled_drain_with_pending_is_repaired_once():
    mdm = _make_mdm()
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)
    cancelled_task = loop.create_task(asyncio.sleep(1))
    cancelled_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_task
    mdm._tick_drain_task = cancelled_task
    mdm._tick_drain_scheduled = True
    _set_pending_far(mdm)
    mdm._schedule_tick_drain_locked(loop)
    mdm._schedule_tick_drain_locked(loop)
    await asyncio.sleep(0)

    assert mdm.get_tick_pressure_stats()["callbacks_scheduled"] == 1
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_transient_scheduled_active_zero_with_live_task_not_rescheduled():
    mdm = _make_mdm()
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)
    live_task = loop.create_task(asyncio.sleep(0.05))
    mdm._tick_drain_task = live_task
    mdm._tick_drain_scheduled = True
    _set_pending_far(mdm)
    mdm._schedule_tick_drain_locked(loop)

    assert mdm.get_tick_pressure_stats()["callbacks_scheduled"] == 0
    live_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await live_task
    await _stop_mdm(mdm)


def test_required_symbol_without_first_ws_tick_gets_symbol_recovery(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    missing = "NFO:NIFTY26JUN24000CE"
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required - {missing}:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._desired_tokens.add(1)
    mdm._dispatched_subscriptions.add(1)
    mdm._confirmed_subscriptions.add(1)
    mdm._required_symbol_since_mono[missing] = now - 120.0
    mdm._required_symbol_missing_grace_sec = 1.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)),
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("missing one option must not restart globally"),
    )

    mdm._check_zombie_ticks()

    assert rest_requests == [(missing, "ws_symbol_stale_recovery")]


def test_symbol_recovery_exceeded_alone_does_not_force_global_restart(monkeypatch):
    """Regression: a single stuck symbol subscription (e.g. the active
    future repeatedly failing verification) must not escalate to a global
    WS restart while the transport itself is healthy and heartbeat fresh.
    Only genuine transport evidence (heartbeat stale / socket unhealthy /
    classify_transport_backlog transport_silent) may trigger a restart.
    """
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    future = mdm.get_active_nifty_future_symbol_cached()
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[future] = now - 120.0
    mdm._required_symbol_since_mono[future] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "request_fallback_refresh", lambda symbol, reason: True)
    monkeypatch.setattr(
        mdm,
        "verify_symbol_subscription_recovery",
        lambda symbol: {
            "ok": False,
            "attempts": 5,
            "attempt_started_mono": now - 120.0,
        },
    )
    monkeypatch.setattr(mdm, "_ws_recovery_timeout_sec", 5.0)
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail(
            "isolated symbol_recovery_exceeded must not force a global restart"
            " while transport is healthy"
        ),
    )

    mdm._check_zombie_ticks()


def test_two_stale_options_with_fresh_context_do_not_restart_full_ws(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUN24000CE"] = now - 120.0
    mdm._required_symbol_since_mono["NFO:NIFTY26JUN24000CE"] = now - 120.0
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUN24000PE"] = now - 120.0
    mdm._required_symbol_since_mono["NFO:NIFTY26JUN24000PE"] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)),
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("two stale options alone must not restart globally"),
    )

    mdm._check_zombie_ticks()

    assert sorted(symbol for symbol, _reason in rest_requests) == [
        "NFO:NIFTY26JUN24000CE",
        "NFO:NIFTY26JUN24000PE",
    ]


def test_record_ws_arrival_fast_does_not_mark_live_ws_freshness():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    symbol = "NFO:NIFTY26JUN24000CE"

    mdm._record_ws_arrival_fast(
        symbol=symbol,
        token=1,
        ltp=100.0,
        raw_tick={"instrument_token": 1, "last_price": 100.0, "timestamp": time.time()},
    )

    assert mdm.time_since_last_any_tick(symbol) is not None
    assert mdm.time_since_last_live_ws_tick(symbol) is None


def test_active_bracket_symbol_remains_required_before_position_reconcile():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    bracket_symbol = "NFO:NIFTY26JUN25000CE"

    mdm.set_active_bracket_symbols([bracket_symbol])

    assert bracket_symbol in mdm._required_live_symbols()


def test_disconnected_ws_still_diagnoses_and_restarts_for_stale_context(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now - 120.0
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUNFUT"] = now - 120.0
    mdm._required_symbol_since_mono["NSE:NIFTY"] = now - 120.0
    mdm._required_symbol_since_mono["NFO:NIFTY26JUNFUT"] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    restarted = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: False)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: False)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restarted.append(True)
    )

    mdm._check_zombie_ticks()

    assert restarted == [True]


def test_subscription_divergence_needs_grace_and_symbol_recovery(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    stale = "NFO:NIFTY26JUN24000CE"
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._desired_tokens = {1, 2, 3, 4}
    mdm._confirmed_subscriptions = {2, 3, 4}
    mdm._subscription_divergence_since_mono = now - 120.0
    mdm._required_symbol_missing_grace_sec = 1.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    rest_requests = []
    restarted = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)),
    )
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restarted.append(True)
    )

    mdm._check_zombie_ticks()

    assert rest_requests == [(stale, "ws_symbol_stale_recovery")]
    assert restarted == []

    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._last_symbol_level_recovery_mono = now
    mdm._check_zombie_ticks()

    assert restarted == []


def test_one_stale_active_future_uses_symbol_recovery_not_global_restart(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    subscribe_calls = []

    class FakeWS:
        def __init__(self):
            self.tokens = set(mapping)

        def set_tokens(self, tokens):
            new_tokens = set(tokens)
            changed = new_tokens != self.tokens
            self.tokens = new_tokens
            return changed

        def subscribe(self, tokens):
            subscribe_calls.append(list(tokens))

        def is_connected(self):
            return True

    mdm._ws = FakeWS()
    now = time.monotonic()
    required = mdm._required_live_symbols()
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    stale_future = "NFO:NIFTY26JUNFUT"
    mdm._last_valid_live_tick_mono[stale_future] = now - 120.0
    mdm._required_symbol_since_mono[stale_future] = now - 120.0
    mdm._desired_tokens = set(mapping)
    mdm._dispatched_subscriptions = set(mapping)
    mdm._confirmed_subscriptions = set(mapping)
    for token, symbol in mapping.items():
        if symbol != stale_future:
            mdm._last_raw_ws_receive_by_token[token] = {
                "received_mono": now,
                "subscription_generation": mdm._symbol_subscription_generation.get(
                    symbol, mdm._subscription_generation
                ),
            }
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    restarted = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restarted.append(True)
    )

    state = mdm.classify_transport_backlog()
    mdm._check_zombie_ticks()

    assert state["transport_classification"] == "symbol_subscription_stale"
    assert restarted == []
    assert subscribe_calls == [[4]]


def test_symbol_recovery_forces_actual_resubscribe_for_dispatched_future():
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    future_token = 4
    future_symbol = mapping[future_token]
    subscribe_calls = []

    class FakeWS:
        def __init__(self):
            self.tokens = {future_token}

        def set_tokens(self, tokens):
            assert set(tokens) == {future_token}
            return False

        def subscribe(self, tokens):
            subscribe_calls.append(list(tokens))

        def is_connected(self):
            return True

    mdm._ws = FakeWS()
    mdm._desired_tokens = {future_token}
    mdm._dispatched_subscriptions = {future_token}
    mdm._confirmed_subscriptions = {future_token}
    mdm._pending_subscription_tokens = {future_token}
    mdm._pending_subscriptions = {future_token}

    result = mdm._attempt_symbol_subscription_recovery(
        future_symbol, reason="symbol_subscription_stale"
    )

    assert result["attempted"] is True
    assert subscribe_calls == [[future_token]]
    assert future_token in mdm._desired_tokens
    assert future_token not in mdm._confirmed_subscriptions
    assert future_token not in mdm._pending_subscription_tokens
    assert future_token not in mdm._pending_subscriptions
    assert future_token in mdm._dispatched_subscriptions


def test_stale_entire_universe_triggers_global_recovery(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now - 120.0
        mdm._required_symbol_since_mono[sym] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now - 120.0
    restarted = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: False)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restarted.append(True)
    )

    state = mdm.classify_transport_backlog()
    mdm._check_zombie_ticks()

    assert state["transport_classification"] == "transport_silent"
    assert restarted == [True]


def test_fresh_heartbeat_does_not_mask_complete_market_data_silence(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now - 120.0
        mdm._required_symbol_since_mono[sym] = now - 120.0
    mdm._desired_tokens = {1, 2, 3, 4}
    mdm._dispatched_subscriptions = {1, 2, 3, 4}
    mdm._confirmed_subscriptions = {1, 2, 3, 4}
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now - 120.0
    restart_calls = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm, "_trigger_zombie_ws_restart", lambda: restart_calls.append(True)
    )

    state = mdm.classify_transport_backlog()
    mdm._check_zombie_ticks()

    assert state["transport_classification"] == "transport_silent"
    assert state["global_restart_eligible"] is True
    assert restart_calls == [True]


def test_global_restart_requests_are_idempotent(monkeypatch):
    mdm = MarketDataManager(kite=None)
    calls = []
    mdm._ws = type("WS", (), {"force_reconnect": lambda self: calls.append(True)})()
    mdm._desired_tokens = {1}
    mdm._symbol_by_token[1] = "NFO:NIFTY26JUNFUT"
    mdm._token_to_symbol[1] = "NFO:NIFTY26JUNFUT"
    mdm._zombie_last_restart_attempt_at = 0.0
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_reconcile_ws_subscriptions", lambda: None)

    mdm._trigger_zombie_ws_restart()
    mdm._trigger_zombie_ws_restart()
    suppressed = mdm._global_restart_suppression_reason(time.monotonic())

    assert calls == [True]
    assert suppressed in {"inflight", "verification_window", "cooldown"}

    mdm._ws_restart_inflight = False
    mdm._ws_restart_state = "idle"
    mdm._ws_restart_deadline_mono = None
    mdm._zombie_last_restart_attempt_at = time.monotonic() - 60.0
    mdm._trigger_zombie_ws_restart()
    assert calls == [True, True]


def test_symbol_recovery_requires_new_expected_generation_tick(monkeypatch):
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    symbol = "NFO:NIFTY26JUNFUT"
    token = 4
    mdm._desired_tokens.add(token)
    mdm._dispatched_subscriptions.add(token)
    monkeypatch.setattr(mdm, "_reconcile_ws_subscriptions", lambda: None)

    attempt = mdm._attempt_symbol_subscription_recovery(
        symbol, reason="symbol_subscription_stale"
    )
    assert attempt["attempted"] is True
    generation = attempt["expected_subscription_generation"]
    started = attempt["attempt_started_mono"]

    mdm._emit_tick(
        symbol, {"instrument_token": 999, "last_price": 1, "timestamp": 1}, source="ws"
    )
    assert mdm.verify_symbol_subscription_recovery(symbol)["ok"] is False
    mdm._symbol_first_tick_generation[symbol] = generation - 1
    mdm._last_valid_live_tick_mono[symbol] = started + 1.0
    mdm._last_tick_ts[symbol] = time.time()
    assert mdm.verify_symbol_subscription_recovery(symbol)["ok"] is False
    mdm._symbol_first_tick_generation[symbol] = generation
    mdm._last_valid_live_tick_mono[symbol] = started - 1.0
    assert mdm.verify_symbol_subscription_recovery(symbol)["ok"] is False

    mdm._emit_tick(
        symbol,
        {"instrument_token": token, "last_price": 2, "timestamp": time.time()},
        source="ws",
    )
    assert mdm.verify_symbol_subscription_recovery(symbol)["ok"] is True
    assert symbol not in mdm._symbol_recovery_attempt_state

    second = mdm._attempt_symbol_subscription_recovery(
        symbol,
        reason="symbol_subscription_stale",
        now_mono=time.monotonic() + mdm._ws_recovery_timeout_sec + 1.0,
    )

    assert second["attempted"] is True
    assert second["attempts"] == 1


def test_pipeline_overload_enters_recovers_with_hysteresis() -> None:
    """PR-1 item E: canonical overload state. Enters on pending backlog OR
    oldest-pending age; recovers only when BOTH are below exit thresholds
    (hysteresis). New entries consult MarketDataManager.pipeline_overloaded
    via the runner signal-prep guard; exits never pass through that guard."""
    import collections
    import logging
    import threading
    import time as time_mod

    from nifty_scalper_bot.data.market_data_manager import MarketDataManager

    mdm = MarketDataManager.__new__(MarketDataManager)
    mdm._logger = logging.getLogger("test")
    mdm._pending_tick_lock = threading.Lock()
    mdm._pending_tick_queues = collections.defaultdict(collections.deque)
    mdm._pending_far_ticks = {}
    mdm._overload_enter_pending = 5
    mdm._overload_exit_pending = 2
    mdm._overload_enter_oldest_ms = 2000.0
    mdm._overload_exit_oldest_ms = 800.0
    mdm._pipeline_overloaded = False
    mdm._overload_since_mono = None
    mdm._pending_tick_count = 0
    mdm._pending_tick_oldest_heap = []
    mdm._pending_tick_heap_seq = 0
    mdm._pending_heap_compactions_total = 0

    now = time_mod.monotonic()
    for i in range(6):
        _set_pending_queue(mdm, f"s{i}", {"_mdm_enqueued_mono": now})
    with mdm._pending_tick_lock:
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is True

    for i in range(3):  # partially drained: still above exit bound
        mdm._pending_tick_queues.pop(f"s{i}")
        mdm._pending_decrement_locked(1)
    with mdm._pending_tick_lock:
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is True, "hysteresis must hold"

    for i in range(3, 5):
        mdm._pending_tick_queues.pop(f"s{i}")
        mdm._pending_decrement_locked(1)
    with mdm._pending_tick_lock:
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is False

    # Oldest-age evidence alone triggers even with tiny backlog.
    _set_pending_queue(mdm, "x", {"_mdm_enqueued_mono": time_mod.monotonic() - 3.0})
    with mdm._pending_tick_lock:
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is True


def test_runner_signal_prep_blocks_on_overload_before_unarmed_guard() -> None:
    """The overload guard sits at the same choke point as the unarmed guard,
    BEFORE _schedule_signal_preparation, and exits (bracket paths) never
    reference it."""
    import inspect

    from nifty_scalper_bot.strategies.runner import StrategyRunner
    from nifty_scalper_bot.execution import bracket_core

    src = inspect.getsource(StrategyRunner)
    i_over = src.index("RUNNER_SIGNAL_PREP_BLOCKED_OVERLOAD")
    i_unarmed = src.index("RUNNER_SIGNAL_PREP_BLOCKED_UNARMED")
    i_sched = src.index("scheduled, prepare_reason = self._schedule_signal_preparation")
    assert i_over < i_unarmed < i_sched
    assert "pipeline_overloaded" not in inspect.getsource(bracket_core)


def test_tick_pressure_stats_report_pruned_o1_pending_state() -> None:
    mdm = _make_mdm()
    loop = asyncio.new_event_loop()
    try:
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 1, "last_price": 100, "timestamp": 1}, loop
        )
        stats = mdm.get_tick_pressure_stats()
        assert stats["pending_tick_count"] == 1
        assert stats["active_queue_count"] == 1
        assert stats["retained_empty_queue_count"] == 0
        assert stats["oldest_pending_age_ms"] >= 0
        popped = mdm._pop_pending_tick_batch()
        assert len(popped) == 1
        stats = mdm.get_tick_pressure_stats()
        assert stats["pending_tick_count"] == 0
        assert stats["active_queue_count"] == 0
        assert stats["retained_empty_queue_count"] == 0
    finally:
        loop.close()


def test_transport_classifier_distinguishes_processing_backlog_from_silence() -> None:
    import time as time_mod

    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    now = time_mod.monotonic()
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._last_raw_ws_receive_mono = now
    mdm._desired_tokens.add(1)
    mdm._token_by_symbol[symbol] = 1
    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now,
        "subscription_generation": mdm._subscription_generation,
    }
    mdm._last_valid_live_tick_mono[symbol] = now - 30.0
    mdm._pending_tick_count = 2
    mdm._pipeline_overloaded = True

    state = mdm.classify_transport_backlog(symbol)

    assert state["transport_classification"] == "processing_backlog"
    assert state["global_restart_eligible"] is False
    assert state["pipeline_overloaded"] is True

    mdm._last_raw_ws_receive_mono = now - 30.0
    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now - 30.0,
        "subscription_generation": mdm._subscription_generation,
    }
    state = mdm.classify_transport_backlog(symbol)
    assert state["transport_classification"] == "transport_silent"
    assert state["global_restart_eligible"] is True


class _NoValuesDict(dict):
    def values(self):  # pragma: no cover - failure path if production scans
        raise AssertionError("pending count must not scan queue values")


def test_pending_count_zero_one_and_many_keys_do_not_scan_values() -> None:
    mdm = _make_mdm()
    mdm._pending_tick_queues = _NoValuesDict({f"s{i}": [] for i in range(10_000)})
    mdm._pending_far_ticks = {}
    mdm._pending_tick_count = 0
    assert mdm._pending_count_locked() == 0
    mdm._pending_tick_count = 1
    assert mdm._pending_count_locked() == 1


def test_pending_counter_exact_across_healthy_fifo_pop_requeue_and_drop() -> None:
    mdm = _make_mdm()
    loop = asyncio.new_event_loop()
    try:
        far = "NFO:NIFTY26JUN26000CE"
        mdm._symbol_by_token[2] = far
        mdm._symbol_to_token[far] = 2
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 2, "last_price": 1, "timestamp": 1}, loop
        )
        assert mdm._pending_count_locked() == 1
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 2, "last_price": 2, "timestamp": 2}, loop
        )
        assert mdm._pending_count_locked() == 2
        popped = mdm._pop_pending_tick_batch()
        assert [tick["last_price"] for tick in popped] == [1, 2]
        assert mdm._pending_count_locked() == 0
        mdm._requeue_unprocessed_ticks(popped)
        assert mdm._pending_count_locked() == 2
        assert mdm._tick_coalesced_total == 0
        assert [tick["last_price"] for tick in mdm._pending_tick_queues[far]] == [
            1,
            2,
        ]
        mdm._pending_decrement_locked(99)
        assert mdm._pending_count_locked() == 0
    finally:
        loop.close()


@pytest.mark.parametrize(
    ("queue_limit", "expected_prices", "coalesced"),
    [(1_000, [1, 2], 0), (1, [2], 1)],
)
def test_far_requeue_preserves_receipts_with_headroom_and_accounts_pressure(
    queue_limit: int, expected_prices: list[int], coalesced: int
) -> None:
    mdm = _make_mdm()
    mdm._tick_queue_maxsize = queue_limit
    loop = asyncio.new_event_loop()
    try:
        far = "NFO:NIFTY26JUN26000CE"
        mdm._symbol_by_token[2] = far
        mdm._symbol_to_token[far] = 2
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 2, "last_price": 1, "timestamp": 1}, loop
        )
        popped = mdm._pop_pending_tick_batch()
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 2, "last_price": 2, "timestamp": 2}, loop
        )
        mdm._requeue_unprocessed_ticks(popped)
        stats = mdm.get_tick_pressure_stats()
        assert stats["pending_tick_count"] == len(expected_prices)
        assert stats["coalesced_total"] == coalesced
        assert stats["unexplained_loss"] == 0
        if coalesced:
            assert id(popped[0]) not in mdm._candle_tick_reserved_ids
        assert [
            tick["last_price"] for tick in mdm._pop_pending_tick_batch()
        ] == expected_prices
    finally:
        loop.close()


def test_far_overflow_preserves_order_and_promoted_symbol_priority() -> None:
    mdm = _make_mdm()
    mdm._tick_drain_invocation_max_ticks = 2
    far = "NFO:NIFTY26JUN26000CE"
    unrelated = "NFO:NIFTY26JUN26100CE"
    mdm._symbol_by_token.update({2: far, 3: unrelated})
    mdm._symbol_to_token.update({far: 2, unrelated: 3})
    loop = asyncio.new_event_loop()
    try:
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 3, "last_price": 99, "timestamp": 1}, loop
        )
        for price in (1, 2, 3, 4):
            mdm._enqueue_latest_tick_for_drain(
                {"instrument_token": 2, "last_price": price, "timestamp": price},
                loop,
            )
        assert mdm._tick_coalesced_total == 1
        mdm.set_open_position_symbols([far])
        mdm._enqueue_latest_tick_for_drain(
            {"instrument_token": 2, "last_price": 5, "timestamp": 5}, loop
        )
        assert [tick["last_price"] for tick in mdm._pop_pending_tick_batch()] == [
            1,
            2,
            4,
            5,
            99,
        ]
    finally:
        loop.close()


def test_pending_heap_compacts_after_repeated_far_replacements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mdm = _make_mdm()
    far = "NFO:NIFTY26JUN26000CE"
    now = 4_000.0
    with mdm._pending_tick_lock:
        mdm._pending_far_ticks[far] = {"_mdm_enqueued_mono": now, "symbol": far}
        mdm._pending_tick_count = 1
        for i in range(2_000):
            mdm._pending_tick_heap_seq += 1
            mdm._pending_tick_oldest_heap.append(
                (now - i - 1, mdm._pending_tick_heap_seq, far)
            )
        mdm._maybe_compact_pending_heap_locked()
    # Measure which tick survived compaction, not how long CI took to run.
    monkeypatch.setattr(
        market_data_module,
        "time",
        SimpleNamespace(monotonic=lambda: now + 0.25),
    )
    stats = mdm.get_tick_pressure_stats()
    assert stats["pending_tick_count"] == 1
    assert stats["pending_heap_size"] == 1
    assert stats["pending_heap_compactions_total"] > 0
    assert stats["oldest_pending_age_ms"] == 250.0


def test_global_classifier_uses_required_context_not_fresh_irrelevant_option() -> None:
    now = time.monotonic()
    mdm = _make_mdm()
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._last_raw_ws_receive_mono = now
    mdm._symbol_to_token["NSE:NIFTY"] = 256265
    mdm._token_by_symbol["NSE:NIFTY"] = 256265
    mdm._symbol_to_token["NFO:NIFTY26JUNFUT"] = 2
    mdm._token_by_symbol["NFO:NIFTY26JUNFUT"] = 2
    mdm._desired_tokens.update({256265, 2})
    mdm._last_raw_ws_receive_by_symbol["NSE:NIFTY"] = {
        "received_mono": now,
        "subscription_generation": mdm._subscription_generation,
    }
    mdm._last_raw_ws_receive_by_symbol["NFO:NIFTY26JUNFUT"] = {
        "received_mono": now,
        "subscription_generation": mdm._subscription_generation,
    }
    mdm._required_live_symbols = lambda: {"NSE:NIFTY", "NFO:NIFTY26JUNFUT"}
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now - 30
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUNFUT"] = now - 30
    mdm._last_valid_live_tick_mono["NFO:IRRELEVANT26JUN26000CE"] = now
    mdm._pending_tick_count = 10
    mdm._pipeline_overloaded = True

    state = mdm.classify_transport_backlog()

    assert state["transport_classification"] == "processing_backlog"
    assert state["global_restart_eligible"] is False
    assert set(state["required_symbols_stale"]) >= {"NSE:NIFTY", "NFO:NIFTY26JUNFUT"}
    assert state["raw_transport_fresh"] is True


def test_global_classifier_requires_current_generation_raw_evidence() -> None:
    now = time.monotonic()
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._required_live_symbols = lambda: {symbol}
    mdm._desired_tokens.add(1)
    mdm._token_by_symbol[symbol] = 1
    mdm._symbol_to_token[symbol] = 1
    mdm._last_raw_ws_receive_mono = now
    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now,
        "subscription_generation": 1,
    }
    mdm._last_valid_live_tick_mono[symbol] = now - 30
    mdm._symbol_subscription_generation[symbol] = 2
    mdm._symbol_first_tick_generation[symbol] = 1
    mdm._subscription_generation = 2
    mdm._pending_tick_count = 1

    state = mdm.classify_transport_backlog()

    assert state["transport_classification"] == "symbol_subscription_stale"
    assert state["required_current_generation_raw_receive_fresh"] is False


def test_global_classifier_recovers_to_transport_healthy() -> None:
    now = time.monotonic()
    mdm = _make_mdm()
    symbol = "NSE:NIFTY"
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._required_live_symbols = lambda: {symbol}
    mdm._last_raw_ws_receive_mono = now
    mdm._last_valid_live_tick_mono[symbol] = now
    mdm._pending_tick_count = 0
    mdm._pipeline_overloaded = False

    state = mdm.classify_transport_backlog()

    assert state["transport_classification"] == "transport_healthy"
    assert state["global_restart_eligible"] is False


def test_raw_ws_ingress_malformed_symbol_cannot_break_diagnostics(monkeypatch) -> None:
    mdm = _make_mdm()
    original = mdm._canonical_symbol

    def raising_canonical(symbol: str) -> str:
        if symbol == "%%%BAD%%%":
            raise ValueError("malformed symbol")
        return original(symbol)

    monkeypatch.setattr(mdm, "_canonical_symbol", raising_canonical)
    now = time.monotonic()

    mdm._record_raw_ws_receive(
        {"symbol": "%%%BAD%%%", "instrument_token": 1, "last_price": 100}, now
    )
    key, _priority, _bucket, reason = mdm._resolve_tick_key_and_priority(
        {"symbol": "%%%BAD%%%", "instrument_token": 1, "last_price": 100}
    )

    assert key is None
    assert reason == "bad_symbol"
    assert mdm._last_raw_ws_receive_mono == now
    assert mdm._last_raw_ws_receive_by_token[1]["received_mono"] == now
    assert "%%%BAD%%%" not in mdm._last_raw_ws_receive_by_symbol


def test_current_generation_raw_receive_requires_matching_generation() -> None:
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    now = time.monotonic()
    mdm._desired_tokens.add(1)
    mdm._token_by_symbol[symbol] = 1
    mdm._symbol_subscription_generation[symbol] = 2
    mdm._subscription_generation = 2

    assert mdm._required_current_generation_raw_fresh([symbol], now, 10.0) is False

    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now,
        "subscription_generation": 1,
    }
    assert mdm._required_current_generation_raw_fresh([symbol], now, 10.0) is False

    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now,
        "subscription_generation": 2,
    }
    assert mdm._required_current_generation_raw_fresh([symbol], now, 10.0) is True


def test_global_classifier_does_not_treat_irrelevant_socket_traffic_as_backlog() -> (
    None
):
    now = time.monotonic()
    mdm = _make_mdm()
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._required_live_symbols = lambda: {"NSE:NIFTY"}
    mdm._token_by_symbol["NSE:NIFTY"] = 256265
    mdm._symbol_to_token["NSE:NIFTY"] = 256265
    mdm._desired_tokens.add(256265)
    mdm._symbol_subscription_generation["NSE:NIFTY"] = 3
    mdm._subscription_generation = 3
    mdm._last_raw_ws_receive_mono = now
    mdm._last_raw_ws_receive_by_token[1] = {
        "received_mono": now,
        "subscription_generation": 3,
    }
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now - 30
    mdm._last_valid_live_tick_mono["NFO:IRRELEVANT26JUN26000CE"] = now
    mdm._pending_tick_count = 10
    mdm._pipeline_overloaded = True

    state = mdm.classify_transport_backlog()

    assert state["transport_classification"] == "symbol_subscription_stale"
    assert state["global_restart_eligible"] is False
    assert state["raw_transport_fresh"] is True
    assert state["required_current_generation_raw_receive_fresh"] is False


def test_pending_current_required_work_can_explain_required_backlog() -> None:
    now = time.monotonic()
    mdm = _make_mdm()
    mdm._zombie_tick_threshold_sec = 10.0
    mdm._required_live_symbols = lambda: {"NSE:NIFTY"}
    mdm._symbol_subscription_generation["NSE:NIFTY"] = 4
    mdm._subscription_generation = 4
    mdm._last_raw_ws_receive_mono = now
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now - 30
    with mdm._pending_tick_lock:
        _set_pending_queue(
            mdm,
            "NSE:NIFTY",
            {
                "symbol": "NSE:NIFTY",
                "last_price": 100,
                "_mdm_enqueued_mono": now,
                "_mdm_subscription_generation": 4,
            },
        )
    mdm._pipeline_overloaded = True

    state = mdm.classify_transport_backlog()

    assert state["transport_classification"] == "processing_backlog"
    assert state["pending_required_current_generation"] is True
    assert state["global_restart_eligible"] is False


def test_oldest_pending_age_repairs_empty_heap_once() -> None:
    mdm = _make_mdm()
    now = time.monotonic() - 0.25
    with mdm._pending_tick_lock:
        mdm._pending_tick_queues["NSE:NIFTY"].append(
            {"symbol": "NSE:NIFTY", "_mdm_enqueued_mono": now}
        )
        mdm._pending_tick_count = 1
        mdm._pending_tick_oldest_heap.clear()
        first = mdm._oldest_pending_age_ms_locked()
        second = mdm._oldest_pending_age_ms_locked()

    assert first >= 0
    assert second >= 0
    assert mdm._pending_heap_repairs_total == 1
    assert mdm._pending_tick_oldest_heap


@pytest.mark.asyncio
async def test_high_rate_burst_preserves_heartbeat_and_single_drain(monkeypatch):
    mdm = _make_mdm()
    processed: list[int] = []
    monkeypatch.setattr(
        mdm, "_process_queued_tick", lambda raw: processed.append(raw["last_price"])
    )
    loop = asyncio.get_running_loop()
    mdm.set_event_loop(loop)
    heartbeat = 0
    running = True

    async def beat():
        nonlocal heartbeat
        while running:
            heartbeat += 1
            await asyncio.sleep(0)

    task = asyncio.create_task(beat())

    def submit():
        for i in range(20_000):
            mdm._enqueue_tick_threadsafe(
                {"instrument_token": 1, "last_price": i, "timestamp": i}
            )

    thread = threading.Thread(target=submit)
    thread.start()
    while thread.is_alive():
        await asyncio.sleep(0)
    thread.join()
    await mdm.drain_pending_ticks(timeout=3.0)
    running = False
    await task

    stats = mdm.get_tick_pressure_stats()
    assert heartbeat > 0
    assert stats["max_active_drains"] == 1
    assert processed[-1] == 19_999
    assert stats["unexplained_loss"] == 0
    await _stop_mdm(mdm)


def test_symbol_recovery_attempts_are_cooldown_bounded(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    stale = "NFO:NIFTY26JUN24000CE"
    now = time.monotonic()
    required = mdm._required_live_symbols()
    mdm._symbols_with_tick.update(required)
    for sym in required:
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._symbol_recovery_cooldown_s = 30.0
    requests: list[str] = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: requests.append(symbol) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("healthy transport must not restart globally"),
    )

    for _ in range(20):
        mdm._check_zombie_ticks()

    assert requests == [stale]


def test_trading_feed_health_exposes_required_symbol_recovery():
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    mdm.set_readiness_requirements(
        spot_symbol="NSE:NIFTY",
        futures_symbol="NFO:NIFTY26JUNFUT",
        atm_ce_symbol="NFO:NIFTY26JUN24000CE",
        atm_pe_symbol="NFO:NIFTY26JUN24000PE",
        option_symbols=[
            "NFO:NIFTY26JUN24000CE",
            "NFO:NIFTY26JUN24000PE",
        ],
    )

    health = mdm.trading_feed_health(max_age_ms=60_000)

    assert health["required_symbol_recovery_active"] is True
    assert set(health["stale_required_symbols"]) == mdm._required_live_symbols()
    assert health["trading_feed_healthy"] is False


def test_fresh_heartbeat_with_event_loop_lag_uses_symbol_recovery(monkeypatch, caplog):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    mdm._last_ws_tick_mono = now
    mdm._event_loop_lag_seconds = 0.75
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("event-loop lag alone must not restart WS globally"),
    )

    with caplog.at_level("WARNING"):
        mdm._check_zombie_ticks()

    assert rest_requests == [(stale, "ws_symbol_stale_recovery")]
    recoveries = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "WS_SYMBOL_STALE_RECOVERY"
    ]
    assert recoveries
    assert recoveries[-1].connected is True
    assert recoveries[-1].ws_healthy is False
    assert recoveries[-1].heartbeat_stale is False
    assert recoveries[-1].processing_backlog is False


def test_fresh_heartbeat_with_accepted_tick_gap_uses_symbol_recovery(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    mdm._last_ws_tick_mono = now - 3.0
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("accepted tick gap alone must not restart globally"),
    )

    assert mdm._is_ws_healthy() is False
    mdm._check_zombie_ticks()

    assert rest_requests == [(stale, "ws_symbol_stale_recovery")]


def test_newly_required_old_generation_tick_receives_activation_grace(
    monkeypatch, caplog
):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
        mdm._required_symbol_since_mono[sym] = now - 120.0
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now
    mdm._required_symbol_missing_grace_sec = 5.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append(symbol) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("activation grace must not globally restart"),
    )

    with caplog.at_level("CRITICAL"):
        mdm._check_zombie_ticks()

    assert rest_requests == []
    assert stale not in [
        sym
        for record in caplog.records
        if getattr(record, "event", None) == "mdm_zombie_tick_detected"
        for sym in getattr(record, "symbols", [])
    ]


def test_newly_required_old_generation_tick_recovers_after_grace(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
        mdm._required_symbol_since_mono[sym] = now - 120.0
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 2.0
    mdm._required_symbol_missing_grace_sec = 1.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    rest_requests = []
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: rest_requests.append((symbol, reason)) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("healthy transport should recover symbol after grace"),
    )

    mdm._check_zombie_ticks()

    assert rest_requests == [(stale, "ws_symbol_stale_recovery")]


def test_processing_backlog_classification_never_global_restarts(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 120.0
    mdm._required_symbol_since_mono[stale] = now - 120.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "classify_transport_backlog",
        lambda: {
            "transport_classification": "processing_backlog",
            "global_restart_eligible": False,
            "raw_receive_age_s": 0.01,
            "processed_tick_age_s": 120.0,
        },
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("processing backlog must not restart globally"),
    )

    mdm._check_zombie_ticks()


def test_dynamic_basket_old_ticks_do_not_churn_generation_during_grace(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    option_symbols = [f"NFO:NIFTY26JUN{24000 + i * 50}CE" for i in range(8)]
    token_by_symbol = {symbol: 100 + i for i, symbol in enumerate(option_symbols)}
    token_by_symbol.update({"NSE:NIFTY": 3, "NFO:NIFTY26JUNFUT": 4})
    for symbol, token in token_by_symbol.items():
        mdm._symbol_by_token[token] = symbol
        mdm._token_to_symbol[token] = symbol
        mdm._symbol_to_token[symbol] = token
        mdm._token_by_symbol[symbol] = token
    now = time.monotonic()
    mdm.set_active_contract_basket(
        {
            "all_tokens": list(token_by_symbol.values()),
            "token_by_symbol": token_by_symbol,
            "spot_symbol": "NSE:NIFTY",
            "spot_token": 3,
            "futures_symbol": "NFO:NIFTY26JUNFUT",
            "selected_ce": option_symbols[0],
            "selected_pe": option_symbols[1],
            "option_symbols": option_symbols,
        }
    )
    for symbol in option_symbols:
        token = token_by_symbol[symbol]
        mdm._symbol_to_token[symbol] = token
        mdm._token_by_symbol[symbol] = token
        mdm._begin_subscription_generation_locked(
            symbol, token, reason="test_dynamic_basket_activation"
        )
        mdm._desired_tokens.add(token)
        mdm._dispatched_subscriptions.add(token)
        mdm._last_valid_live_tick_mono[symbol] = now - 120.0
        mdm._required_symbol_since_mono[symbol] = now
    mdm._last_valid_live_tick_mono["NSE:NIFTY"] = now
    mdm._last_valid_live_tick_mono["NFO:NIFTY26JUNFUT"] = now
    mdm._required_symbol_missing_grace_sec = 5.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    generation_before = mdm._subscription_generation
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: pytest.fail(
            "new basket should remain in activation grace"
        ),
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("dynamic activation grace must not restart globally"),
    )

    mdm._check_zombie_ticks()
    for symbol in option_symbols[:3]:
        mdm._ingest_normalized_tick(
            {
                "symbol": symbol,
                "instrument_token": token_by_symbol[symbol],
                "ltp": 10.0,
                "timestamp": time.time(),
                "source": "ws",
            }
        )

    assert mdm._subscription_generation == generation_before
    assert (
        mdm.classify_live_tick_readiness(
            option_symbols[0], token_by_symbol[option_symbols[0]], max_age_s=60.0
        )["ready"]
        is True
    )
    assert (
        mdm.classify_live_tick_readiness(
            option_symbols[-1], token_by_symbol[option_symbols[-1]], max_age_s=60.0
        )["ready"]
        is False
    )


def test_slow_tick_subscriber_is_identified_without_tick_accounting_loss(caplog):
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._desired_tokens.add(1)
    mdm._active_subscribed_symbols.add(symbol)
    mdm._symbol_subscription_generation[symbol] = mdm._subscription_generation
    mdm._event_loop_thread_id = threading.get_ident()
    calls: list[dict] = []

    class SlowSubscriber:
        def on_tick(self, tick: dict) -> None:
            time.sleep(0.15)
            calls.append(tick)

    subscriber = SlowSubscriber()
    mdm.subscribe(symbol, subscriber.on_tick)

    with caplog.at_level("WARNING"):
        mdm._process_queued_tick(_ws_tick(1, 100.0, 1, volume=10, bid=99.5, ask=100.5))

    assert len(calls) == 1
    assert mdm.get_tick_pressure_stats()["max_active_drains"] == 0
    records = [
        r for r in caplog.records if getattr(r, "event", "") == "TICK_STAGE_SLOW"
    ]
    assert any(
        getattr(r, "stage", None) == "tick_subscriber_callback"
        and getattr(r, "callback", "").endswith("SlowSubscriber.on_tick")
        and getattr(r, "duration_ms", 0.0) >= 100.0
        for r in records
    )
    assert any(getattr(r, "stage", None) == "one_tick" for r in records)


def test_slow_tick_telemetry_aggregates_symbols_and_preserves_worst_sample(caplog):
    mdm = _make_mdm()

    with caplog.at_level("WARNING"):
        mdm._log_slow_tick_stage(
            stage="one_tick",
            symbol="NFO:NIFTY26JUN24000CE",
            duration_ms=120.0,
            source="ws",
        )
        mdm._log_slow_tick_stage(
            stage="one_tick",
            symbol="NFO:NIFTY26JUN24100CE",
            duration_ms=240.0,
            source="ws",
        )

    records = [
        record
        for record in caplog.records
        if getattr(record, "event", "") == "TICK_STAGE_SLOW"
        and getattr(record, "stage", None) == "one_tick"
    ]
    assert len(records) == 1

    stage_stats = mdm.get_tick_pressure_stats()["slow_tick_stages"]["one_tick"]
    assert stage_stats == {
        "count": 2,
        "max_duration_ms": 240.0,
        "worst_symbol": "NFO:NIFTY26JUN24100CE",
    }


@pytest.mark.asyncio
async def test_slow_subscriber_exception_isolated_and_drain_continues(caplog):
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._desired_tokens.add(1)
    mdm._active_subscribed_symbols.add(symbol)
    mdm._symbol_subscription_generation[symbol] = mdm._subscription_generation
    mdm._cached_selected_option_symbols = {symbol}
    mdm._priority_context_cached_at = time.monotonic()
    mdm.set_event_loop(asyncio.get_running_loop())
    seen: list[float] = []

    def delayed_failure(_tick: dict) -> None:
        time.sleep(0.06)
        raise RuntimeError("subscriber boom")

    def observer(tick: dict) -> None:
        seen.append(float(tick["last_price"]))

    mdm.subscribe(symbol, delayed_failure)
    mdm.subscribe(symbol, observer)

    with caplog.at_level("WARNING"):
        mdm._enqueue_latest_tick_for_drain(
            _ws_tick(1, 100.0, 1, volume=10, bid=99.5, ask=100.5),
            asyncio.get_running_loop(),
        )
        mdm._enqueue_latest_tick_for_drain(
            _ws_tick(1, 101.0, 2, volume=11, bid=100.5, ask=101.5),
            asyncio.get_running_loop(),
        )
        await mdm.drain_pending_ticks(timeout=2.0)

    assert seen == [100.0, 101.0]
    stats = mdm.get_tick_pressure_stats()
    assert stats["pending_tick_count"] == 0
    assert stats["max_active_drains"] == 1
    assert any("Tick callback failed" in r.getMessage() for r in caplog.records)
    slow_records = [
        record
        for record in caplog.records
        if getattr(record, "event", "") == "TICK_STAGE_SLOW"
        and getattr(record, "stage", None) == "tick_subscriber_callback"
    ]
    assert any(
        getattr(record, "callback", "").endswith("delayed_failure")
        and getattr(record, "duration_ms", 0.0) >= 50.0
        for record in slow_records
    )
    await _stop_mdm(mdm)


def test_full_one_tick_timing_covers_early_normalization_return(monkeypatch, caplog):
    mdm = _make_mdm()
    mdm._event_loop_thread_id = threading.get_ident()

    def slow_drop(_raw: dict):
        time.sleep(0.11)
        return None

    monkeypatch.setattr(mdm, "_normalize_ws_tick", slow_drop)

    symbol = "NFO:NIFTY26JUN24100PE"

    with caplog.at_level("WARNING"):
        mdm._process_queued_tick({"symbol": symbol, "source": "ws"})

    assert any(
        getattr(r, "event", "") == "TICK_STAGE_SLOW"
        and getattr(r, "stage", None) == "one_tick"
        and getattr(r, "symbol", None) == symbol
        for r in caplog.records
    )


def test_slow_closed_bar_subscriber_that_raises_is_identified(caplog):
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"

    def delayed_bar_failure(_bar: dict) -> None:
        time.sleep(0.06)
        raise RuntimeError("bar subscriber boom")

    mdm.subscribe_bars(delayed_bar_failure)
    bar = {
        "symbol": symbol,
        "timestamp": "2026-06-30T09:16:00+00:00",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 10,
        "source": "ws_candle",
    }

    with caplog.at_level("WARNING"):
        mdm._publish_closed_bar(bar)

    assert any("BAR_SUBSCRIBER_FAILED" in r.getMessage() for r in caplog.records)
    slow_records = [
        record
        for record in caplog.records
        if getattr(record, "event", "") == "TICK_STAGE_SLOW"
        and getattr(record, "stage", None) == "closed_bar_subscriber_callback"
    ]
    assert any(
        getattr(record, "callback", "").endswith("delayed_bar_failure")
        and getattr(record, "duration_ms", 0.0) >= 50.0
        for record in slow_records
    )


def test_drain_invocation_returns_within_budget_under_continuous_inflow() -> None:
    """Regression: one drain invocation must not monopolise the event loop.

    The per-batch budget only yields with `await asyncio.sleep(0)`, which
    re-queues the drain immediately. Under continuous inflow the pending queue
    is never empty, so without a total-invocation budget the task never
    returns and starves timer-driven loop work (observed in production as
    EVENT_LOOP_LAG_HIGH up to ~2.3s while a drain was active).
    """
    import gc

    # Reclaim cycles from previous fixtures before timing the real cold worker.
    # Keep GC enabled and include executor startup in the original wall limit.
    gc.collect()
    mdm = _make_mdm()
    mdm._tick_drain_invocation_budget_s = 0.02
    mdm._tick_drain_budget_s = 0.001

    processed = {"n": 0}

    def _slow_tick(raw):
        processed["n"] += 1
        time.sleep(0.002)

    mdm._process_queued_tick = _slow_tick

    # Refill the queue on every pop so the batch is never empty -- exactly the
    # continuous-inflow condition that previously made the drain run forever.
    real_pop = mdm._pop_pending_tick_batch

    def _always_more():
        batch = real_pop()
        if not batch:
            return [
                {
                    "symbol": "NFO:NIFTY26JUN24000CE",
                    "last_price": 1.0,
                    "_mdm_enqueued_mono": time.monotonic(),
                }
                for _ in range(5)
            ]
        return batch

    mdm._pop_pending_tick_batch = _always_more

    async def _run():
        started = time.monotonic()
        await mdm._drain_latest_ticks()
        return time.monotonic() - started

    with mdm._tick_executor:
        elapsed = asyncio.run(_run())

    # The continuously refilled drain must finish exactly one invocation.
    assert mdm._tick_drain_callbacks_completed == 1
    assert 0 < processed["n"] <= mdm._tick_drain_invocation_max_ticks
    assert elapsed < 0.5, f"drain monopolised the loop for {elapsed:.3f}s"


def test_market_open_transition_restarts_required_symbol_grace(monkeypatch):
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    stale = "NFO:NIFTY26JUN24000CE"
    for sym in mdm._required_live_symbols():
        mdm._required_symbol_since_mono[sym] = now - 600.0
        mdm._last_valid_live_tick_mono[sym] = now
    mdm._last_valid_live_tick_mono[stale] = now - 600.0
    mdm._required_symbol_missing_grace_sec = 15.0
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    requests: list[str] = []
    market_open = {"value": False}
    monkeypatch.setattr(market_hours, "is_market_open", lambda: market_open["value"])
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: requests.append(symbol) or True,
    )

    mdm._check_zombie_ticks()  # establishes PREOPEN/CLOSED state
    market_open["value"] = True
    mdm._check_zombie_ticks()

    assert requests == []
    assert time.monotonic() - mdm._required_symbol_since_mono[stale] < 1.0


def test_optional_context_option_is_not_recovery_critical():
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    selected_ce = "NFO:NIFTY26JUN24000CE"
    selected_pe = "NFO:NIFTY26JUN24000PE"
    optional_ce = "NFO:NIFTY26JUN25000CE"
    mdm.set_active_contract_basket(
        {
            "all_tokens": list(mapping),
            "token_by_symbol": {symbol: token for token, symbol in mapping.items()},
            "spot_symbol": "NSE:NIFTY",
            "futures_symbol": "NFO:NIFTY26JUNFUT",
            "selected_ce": selected_ce,
            "selected_pe": selected_pe,
            "option_symbols": [selected_ce, selected_pe, optional_ce],
        }
    )

    required = mdm._required_live_symbols()

    assert "NFO:NIFTY26JUNFUT" in required
    assert selected_ce in required
    assert selected_pe in required
    assert optional_ce not in required


def test_replay_capture_skips_repeated_basket_serialization(monkeypatch) -> None:
    """Every tick is archived, but an unchanged version needs no basket encoding."""
    from nifty_scalper_bot.data import market_data_manager as mdm_module

    mdm = MarketDataManager.__new__(MarketDataManager)
    mdm._replay_capture_lock = threading.Lock()
    mdm._replay_snapshot_key = None
    mdm._lock = threading.RLock()
    mdm._subscription_generation = 7
    mdm._symbol_token_generation = {"NFO:NIFTY26O1322500CE": (42, 7)}
    mdm._desired_tokens = {42}
    mdm._symbol_to_token = {"NFO:NIFTY26O1322500CE": 42}
    mdm._token_by_symbol = {}
    mdm._active_contract_basket = {
        "basket_version": "v1",
        "option_symbols": ["NFO:NIFTY26O1322500CE"],
        "token_by_symbol": {"NFO:NIFTY26O1322500CE": 42},
    }
    mdm.replay_metadata_provider = lambda: {"release": "test"}
    histories: dict = {}
    mdm.get_ohlc_bars = lambda sym, *, limit: histories.get(sym, [])
    events: list[str] = []
    snapshots: list[dict] = []

    class _Archive:
        def record(self, kind, payload, _at):
            events.append(kind)
            if kind == "snapshot":
                snapshots.append(payload)

    mdm._replay_archive = _Archive()
    monkeypatch.setenv("REPLAY_CAPTURE_ENABLED", "true")
    monkeypatch.setattr(mdm_module, "get_market_session_state", lambda _now: "open")
    mdm._capture_replay_tick({"symbol": "NFO:NIFTY26O1322500CE"})
    assert events == ["snapshot", "tick"]
    assert snapshots[0]["history"]["NSE:NIFTY"] == []
    assert snapshots[0]["subscription_generations"] == {
        "NFO:NIFTY26O1322500CE": [42, 7]
    }

    # A successful history import changes the revision, not the basket.
    histories["NSE:NIFTY"] = [{"close": 25000.0}]
    mdm._replay_history_revision = 1
    mdm._capture_replay_tick({"symbol": "NFO:NIFTY26O1322500CE"})
    assert events == ["snapshot", "tick", "snapshot", "tick"]
    assert snapshots[1]["history"]["NSE:NIFTY"] == [{"close": 25000.0}]

    # Reconnect evidence must be captured even when the basket is unchanged.
    mdm._subscription_generation = 8
    mdm._symbol_token_generation["NFO:NIFTY26O1322500CE"] = (42, 8)
    mdm._capture_replay_tick({"symbol": "NFO:NIFTY26O1322500CE"})
    assert events == ["snapshot", "tick", "snapshot", "tick", "snapshot", "tick"]
    assert snapshots[2]["subscription_generations"] == {
        "NFO:NIFTY26O1322500CE": [42, 8]
    }

    def _unexpected_serialize(_value):
        raise AssertionError("identical basket must not be reserialized")

    monkeypatch.setattr(mdm_module, "to_json_safe", _unexpected_serialize)
    mdm._capture_replay_tick({"symbol": "NFO:NIFTY26O1322500CE"})
    assert events == [
        "snapshot",
        "tick",
        "snapshot",
        "tick",
        "snapshot",
        "tick",
        "tick",
    ]

    # Off-session observations must not append to the just-closed tape.
    monkeypatch.setattr(mdm_module, "get_market_session_state", lambda _now: "closed")
    mdm._capture_replay_tick({"symbol": "NFO:NIFTY26O1322500CE"})
    assert events == [
        "snapshot",
        "tick",
        "snapshot",
        "tick",
        "snapshot",
        "tick",
        "tick",
    ]


@pytest.mark.asyncio
async def test_drain_telemetry_identifies_awaited_worker_turnaround(
    monkeypatch, caplog
):
    """A slow off-thread tick is not evidence of event-loop starvation."""
    mdm = _make_mdm()
    mdm.set_event_loop(asyncio.get_running_loop())
    monkeypatch.setattr(mdm, "_process_queued_tick", lambda _raw: time.sleep(0.12))

    with caplog.at_level("WARNING"):
        mdm._enqueue_tick_threadsafe(
            {"instrument_token": 1, "last_price": 100, "timestamp": 1}
        )
        await mdm.drain_pending_ticks(timeout=2.0)

    records = [
        record
        for record in caplog.records
        if getattr(record, "event", "") == "TICK_STAGE_SLOW"
        and getattr(record, "stage", "") == "drain_invocation"
    ]
    assert records
    sample = records[-1]
    assert sample.awaited_worker_ms >= 100.0
    assert sample.ticks_processed == 1
    assert sample.loop_overhead_ms < sample.duration_ms
    assert "awaited_worker_ms=" in sample.getMessage()
    assert mdm.get_tick_pressure_stats()["dropped_total"] == 0
    await _stop_mdm(mdm)


def test_missing_required_option_first_tick_reasserts_ws_once(monkeypatch) -> None:
    """REST fallback alone must not leave a missing WS subscription indefinitely."""
    from nifty_scalper_bot.utils import market_hours

    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    missing = "NFO:NIFTY26JUN24000PE"
    for symbol in mdm._required_live_symbols():
        mdm._required_symbol_since_mono[symbol] = now - 180.0
        if symbol != missing:
            mdm._symbols_with_tick.add(symbol)
            mdm._last_valid_live_tick_mono[symbol] = now
    mdm._zombie_tick_threshold_sec = 60.0
    mdm._last_hb_mono = now
    mdm._last_raw_ws_receive_mono = now
    mdm._last_ws_tick_mono = now
    monkeypatch.setattr(market_hours, "is_market_open", lambda: True)
    monkeypatch.setattr(mdm, "_monitor_spot_ws_health", lambda: None)
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: True)
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)
    sent: list[str] = []
    fallback: list[str] = []
    monkeypatch.setattr(
        mdm, "_reconcile_ws_subscriptions", lambda: sent.append(missing)
    )
    monkeypatch.setattr(
        mdm,
        "request_fallback_refresh",
        lambda symbol, reason: fallback.append(symbol) or True,
    )
    monkeypatch.setattr(
        mdm,
        "_trigger_zombie_ws_restart",
        lambda: pytest.fail("healthy transport must not restart globally"),
    )

    mdm._check_zombie_ticks()
    assert sent == [missing]
    assert fallback == [missing]
    assert mdm._symbol_recovery_attempt_state[missing]["attempts"] == 1
    assert (
        mdm.classify_live_tick_readiness(
            missing, mdm.current_live_token(missing), max_age_s=60
        )["ready"]
        is False
    )

    # Simulate the recovery cooldown elapsing without a first WS tick.
    mdm._symbol_recovery_last_attempt_mono.clear()
    mdm._check_zombie_ticks()
    assert sent == [missing]
    assert fallback == [missing, missing]


def test_ws_recovery_requires_all_critical_generation_receipts_not_unrelated_options(
    monkeypatch,
):
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    now = time.monotonic()
    mdm._ws_restart_generation = 7
    mdm._ws_restart_state = "waiting_for_first_ticks"
    mdm._ws_restart_inflight = True
    mdm._ws_restart_started_at = now - 2.0
    mdm._ws_restart_deadline_mono = now + 4.0
    mdm._ws_recovery_timeout_sec = 15.0
    mdm._ws_restart_affected = {symbol: token for token, symbol in mapping.items()}
    mdm._ws_restart_unresolved_tokens = set()
    critical = mdm._required_live_symbols()
    mdm._ws_restart_diagnostics = {"required_symbols": sorted(critical)}
    mdm._desired_tokens = set(mapping)
    mdm._dispatched_subscriptions = set(mapping)
    mdm._confirmed_subscriptions = set(mapping)
    mdm._symbol_subscription_generation.update(
        {symbol: 7 for symbol in mdm._ws_restart_affected}
    )
    mdm._symbol_first_tick_generation.update(
        {symbol: 7 for symbol in mdm._ws_restart_affected}
    )
    mdm._last_valid_live_tick_mono.update(
        {symbol: now - 0.2 for symbol in mdm._ws_restart_affected}
    )
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)

    selected_pe = "NFO:NIFTY26JUN24000PE"
    mdm._symbol_first_tick_generation[selected_pe] = 6
    pending = mdm.verify_websocket_recovery(now_mono=now)
    assert pending["ok"] is False
    assert pending["state"] == "waiting_for_first_ticks"
    assert pending["missing_current_generation_ticks"] == [selected_pe]

    mdm._symbol_first_tick_generation[selected_pe] = 7
    noncritical = "NFO:NIFTY26JUN25000CE"
    mdm._symbol_first_tick_generation.pop(noncritical)
    verified = mdm.verify_websocket_recovery(now_mono=now)
    assert verified["ok"] is True
    assert verified["state"] == "recovered"
    assert noncritical not in verified["required_symbols_proof"]


def test_ws_recovery_rejects_stale_or_wrong_token_critical_receipt(monkeypatch):
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    symbol = "NFO:NIFTY26JUNFUT"
    now = time.monotonic()
    mdm._ws_restart_state = "waiting_for_first_ticks"
    mdm._ws_restart_inflight = True
    mdm._ws_restart_started_at = now - 2
    mdm._ws_restart_deadline_mono = now + 10
    mdm._ws_restart_affected = {symbol: 4}
    mdm._ws_restart_unresolved_tokens = set()
    mdm._ws_restart_diagnostics = {"required_symbols": [symbol]}
    mdm._desired_tokens = {4}
    mdm._dispatched_subscriptions = {4}
    mdm._confirmed_subscriptions = {4}
    mdm._symbol_subscription_generation[symbol] = 7
    mdm._symbol_first_tick_generation[symbol] = 7
    mdm._last_valid_live_tick_mono[symbol] = now - 60
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)

    assert mdm.verify_websocket_recovery(now_mono=now)["ok"] is False
    mdm._last_valid_live_tick_mono[symbol] = now
    mdm._symbol_to_token[symbol] = 999
    mdm._token_by_symbol[symbol] = 999
    assert mdm.verify_websocket_recovery(now_mono=now)["ok"] is False


def test_tick_latency_percentiles_include_fast_ticks_and_are_bounded():
    mdm = MarketDataManager(kite=None)
    for n in range(600):
        mdm._record_tick_latency("one_tick", float(n))
    measurements = mdm.get_tick_pressure_stats()["tick_latency_percentiles"]["one_tick"]
    assert measurements["samples"] == 512
    assert measurements["p50_ms"] == 343.0
    assert measurements["p95_ms"] == 574.0
    assert measurements["p99_ms"] == 594.0
    assert measurements["max_ms"] == 599.0
    mdm._record_tick_latency("one_tick", float("nan"))
    assert mdm._tick_latency_percentiles()["one_tick"] == measurements


def test_ws_recovery_missing_required_subscription_is_not_false_success(monkeypatch):
    mdm = MarketDataManager(kite=None)
    _wire_symbols(mdm)
    now = time.monotonic()
    future = "NFO:NIFTY26JUNFUT"
    selected_ce = "NFO:NIFTY26JUN24000CE"
    mdm._ws_restart_inflight = True
    mdm._ws_restart_state = "waiting_for_first_ticks"
    mdm._ws_restart_started_at = now - 1
    mdm._ws_restart_deadline_mono = now + 4
    mdm._ws_restart_diagnostics = {"required_symbols": [future, selected_ce]}
    mdm._ws_restart_affected = {future: 4}
    mdm._ws_restart_unresolved_tokens = set()
    mdm._desired_tokens = {4}
    mdm._dispatched_subscriptions = {4}
    mdm._confirmed_subscriptions = {4}
    mdm._symbol_subscription_generation[future] = 7
    mdm._symbol_first_tick_generation[future] = 7
    mdm._last_valid_live_tick_mono[future] = now
    monkeypatch.setattr(mdm, "_is_ws_connected", lambda: True)

    result = mdm.verify_websocket_recovery(now_mono=now)

    assert result["ok"] is False
    assert result["missing_current_generation_ticks"] == [selected_ce]
    assert result["state"] == "waiting_for_first_ticks"


def test_datahub_protects_held_option_across_atm_basket_rotation() -> None:
    """Held 25700 CE remains required after the selected ATM rolls to 25750."""
    from nifty_scalper_bot.data.data_hub import DataHub

    mdm = MarketDataManager(kite=None)
    hub = object.__new__(DataHub)
    hub._mdm = mdm
    held = "NFO:NIFTY26NOV25700CE"
    next_atm = "NFO:NIFTY26NOV25750CE"
    mdm._active_contract_basket = {"selected_ce": held}
    hub.set_active_bracket_symbols([held])
    assert held in mdm._required_live_symbols()

    mdm._active_contract_basket = {"selected_ce": next_atm}
    assert {held, next_atm} <= mdm._required_live_symbols()
    hub.set_active_bracket_symbols([])
    assert held not in mdm._required_live_symbols()


def test_reconcile_active_basket_never_unsubscribes_live_bracket_token() -> None:
    """Broker-held 25700 CE remains subscribed when ATM selects 25750 CE."""
    mdm = MarketDataManager(kite=None)
    held = "NFO:NIFTY26NOV25700CE"
    new_atm = "NFO:NIFTY26NOV25750CE"
    held_token, new_token = 1001, 1002
    for sym, token in ((held, held_token), (new_atm, new_token)):
        mdm._token_by_symbol[sym] = token
        mdm._symbol_to_token[sym] = token
        mdm._symbol_by_token[token] = sym
    mdm._desired_tokens = {held_token}

    class RecordingWS:
        def __init__(self):
            self.tokens = {held_token}
            self.calls = []

        def tokens_snapshot(self):
            return set(self.tokens)

        def set_tokens(self, tokens):
            self.tokens = set(tokens)
            self.calls.append(set(tokens))
            return True

    ws = RecordingWS()
    mdm._ws = ws
    mdm.set_active_bracket_symbols([held])
    result = mdm.reconcile_active_subscriptions({new_token})
    assert result["protected_tokens_retained"] == 1
    assert ws.calls[-1] == {held_token, new_token}
    assert mdm._desired_tokens == {held_token, new_token}

    # A real, broker-confirmed closure releases the protection owner.
    mdm.set_active_bracket_symbols([])
    second = mdm.reconcile_active_subscriptions({new_token})
    assert second["protected_tokens_retained"] == 0
    assert ws.calls[-1] == {new_token}
    assert held_token not in mdm._desired_tokens


def test_open_position_also_survives_basket_subscription_replacement() -> None:
    mdm = MarketDataManager(kite=None)
    held = "NFO:NIFTY26NOV25700CE"
    mdm._token_by_symbol[held] = 1001
    mdm._symbol_to_token[held] = 1001
    mdm._symbol_by_token[1001] = held
    mdm.set_open_position_symbols([held])
    result = mdm.reconcile_active_subscriptions({1002})
    assert result["protected_tokens_retained"] == 1
    assert mdm._desired_tokens == {1001, 1002}


def test_fast_arrival_rejects_retired_option_before_cache_publication() -> None:
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    symbol = mapping[1]
    cached = {"symbol": symbol, "ltp": 105.0, "source_timestamp_valid": True}
    mdm._tick_cache[symbol] = dict(cached)
    mdm._latest_ticks[symbol] = dict(cached)
    mdm._last_tick_time[symbol] = 123.0
    mdm._desired_tokens.discard(1)

    mdm._record_ws_arrival_fast(
        symbol=symbol,
        token=1,
        ltp=90.0,
        raw_tick={"instrument_token": 1, "last_price": 90.0},
    )

    actual = mdm.get_latest_tick(symbol)
    assert actual is not None
    assert actual["ltp"] == cached["ltp"]
    assert actual["source_timestamp_valid"] is True
    assert mdm._last_tick_time[symbol] == 123.0
    assert mdm.current_live_token(symbol) == 1


def test_fast_arrival_rejects_stale_symbol_token_mapping() -> None:
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    symbol = mapping[1]
    mdm._symbol_to_token[symbol] = 2
    mdm._token_by_symbol[symbol] = 2

    mdm._record_ws_arrival_fast(
        symbol=symbol,
        token=1,
        ltp=90.0,
        raw_tick={"instrument_token": 1, "last_price": 90.0},
    )

    assert mdm.get_latest_tick(symbol) is None
    assert mdm.current_live_token(symbol) == 2


def test_fast_arrival_cannot_invent_exchange_time_or_downgrade_verified_book() -> None:
    mdm = MarketDataManager(kite=None)
    mapping = _wire_symbols(mdm)
    symbol = mapping[1]
    mdm._record_ws_arrival_fast(
        symbol=symbol,
        token=1,
        ltp=100.0,
        raw_tick={"instrument_token": 1, "last_price": 100.0},
    )
    provisional = mdm.get_latest_tick(symbol)
    assert provisional is not None
    assert provisional["source_timestamp_valid"] is False
    assert provisional["timestamp_source"] == "received_at_fallback"
    # The read facade may further downgrade an unverified receipt to synthetic.
    assert provisional["timestamp_quality"] in {"unknown", "synthetic"}

    verified = {
        "symbol": symbol,
        "ltp": 105.0,
        "source_timestamp_valid": True,
        "timestamp_source": "exchange_timestamp",
    }
    mdm._tick_cache[symbol] = dict(verified)
    mdm._latest_ticks[symbol] = dict(verified)
    original_receipt = mdm._last_tick_time[symbol]
    mdm._record_ws_arrival_fast(
        symbol=symbol,
        token=1,
        ltp=99.0,
        raw_tick={"instrument_token": 1, "last_price": 99.0},
    )

    actual = mdm.get_latest_tick(symbol)
    assert actual is not None
    assert actual["ltp"] == verified["ltp"]
    assert actual["source_timestamp_valid"] is True
    assert mdm._last_tick_time[symbol] == original_receipt


@pytest.mark.asyncio
async def test_bounded_worker_batch_avoids_per_tick_dispatch(monkeypatch):
    mdm = _make_mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm.set_open_position_symbols([symbol])
    monkeypatch.setattr(mdm, "_tick_drain_budget_s", 1.0)
    monkeypatch.setattr(mdm, "_tick_drain_invocation_max_ticks", 3)
    seen: list[int] = []
    monkeypatch.setattr(
        mdm, "_process_queued_tick", lambda raw: seen.append(raw["last_price"])
    )
    mdm.set_event_loop(asyncio.get_running_loop())
    for i in range(9):
        mdm._enqueue_tick_threadsafe(
            {"instrument_token": 1, "last_price": i, "timestamp": i}
        )
    await mdm.drain_pending_ticks(timeout=3.0)

    assert seen == list(range(9))
    stats = mdm.get_tick_pressure_stats()
    assert stats["tick_latency_percentiles"]["worker_dispatch_wait"]["samples"] == 3
    assert stats["unexplained_loss"] == 0
    assert stats["max_active_drains"] == 1
    await _stop_mdm(mdm)


@pytest.mark.asyncio
async def test_async_stop_does_not_create_drain_from_already_queued_callback():
    mdm = _make_mdm()
    mdm._replay_archive = None
    loop = asyncio.get_running_loop()
    mdm._enqueue_latest_tick_for_drain(
        {"instrument_token": 1, "last_price": 100, "timestamp": 1}, loop
    )
    assert mdm._tick_drain_start_pending
    # Do not yield between enqueuing the callback and shutting down.
    assert mdm._tick_drain_task is None
    await mdm.async_stop()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task = mdm._tick_drain_task
    if task is not None:
        result = await asyncio.gather(task, return_exceptions=True)
        pytest.fail(f"shutdown created a late drain task: {result}")
    assert not mdm._tick_drain_start_pending
    assert not mdm._tick_drain_scheduled
