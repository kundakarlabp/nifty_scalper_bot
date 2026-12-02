from __future__ import annotations

import asyncio
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager

SYMBOL = "NSE:NIFTY"
OTHER_SYMBOL = "NSE:BANKNIFTY"


def _tick(identifier: str, symbol: str, minute: int | str) -> dict:
    timestamp = (
        minute
        if isinstance(minute, str)
        else datetime(2026, 1, 1, 9, minute, tzinfo=timezone.utc)
    )
    return {"id": identifier, "symbol": symbol, "timestamp": timestamp}


def _storage_mdm() -> MarketDataManager:
    mdm = MarketDataManager.__new__(MarketDataManager)
    mdm._logger = SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    mdm._lock = threading.RLock()
    mdm._cache_len = 100
    mdm._ohlc = defaultdict(lambda: deque(maxlen=100))
    mdm._engines = {}
    mdm._candle_metrics = defaultdict(float)
    mdm._candle_queue_watermarks = {}
    mdm._last_history_import_result = None
    mdm._last_historical_ts = {}
    mdm._tick_queue = asyncio.Queue(maxsize=100)
    mdm._bar_symbol_key = lambda s: str(s)
    mdm._canonical_symbol = lambda s: str(s)
    return mdm


async def _run_consumer_until_join(mdm: MarketDataManager) -> None:
    consumer = asyncio.create_task(mdm._consume_ticks())
    await asyncio.wait_for(mdm._tick_queue.join(), timeout=1.0)
    consumer.cancel()
    await asyncio.gather(consumer, return_exceptions=True)


@pytest.mark.asyncio
async def test_consumer_discards_stale_ticks_and_preserves_retained_order() -> None:
    mdm = _storage_mdm()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 16, tzinfo=timezone.utc)
    )
    processed: list[str] = []
    mdm._process_queued_tick = lambda raw: processed.append(raw["id"])

    for tick in [
        _tick("stale", SYMBOL, 15),
        _tick("equal", SYMBOL, 16),
        _tick("newer-1", SYMBOL, 17),
        _tick("newer-2", SYMBOL, 18),
    ]:
        mdm._tick_queue.put_nowait(tick)

    assert mdm._tick_queue._unfinished_tasks == mdm._tick_queue.qsize()
    await _run_consumer_until_join(mdm)

    assert processed == ["newer-1", "newer-2"]
    assert mdm._candle_metrics["queued_ticks_purged_after_hydration"] == 2
    assert mdm._tick_queue._unfinished_tasks == mdm._tick_queue.qsize() == 0


@pytest.mark.asyncio
async def test_queue_join_completes_after_retained_ticks_are_consumed() -> None:
    mdm = _storage_mdm()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    )
    processed: list[str] = []
    mdm._process_queued_tick = lambda raw: processed.append(raw["id"])

    for minute in (16, 17, 18):
        mdm._tick_queue.put_nowait(_tick(f"newer-{minute}", SYMBOL, minute))

    await _run_consumer_until_join(mdm)

    assert processed == ["newer-16", "newer-17", "newer-18"]
    assert mdm._tick_queue._unfinished_tasks == 0


@pytest.mark.asyncio
async def test_concurrent_producer_has_no_tick_loss_or_reorder() -> None:
    mdm = _storage_mdm()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    )
    processed: list[str] = []
    mdm._process_queued_tick = lambda raw: processed.append(raw["id"])

    mdm._tick_queue.put_nowait(_tick("same-symbol-new", SYMBOL, 16))
    mdm._tick_queue.put_nowait(_tick("other-stale-minute", OTHER_SYMBOL, 14))

    consumer = asyncio.create_task(mdm._consume_ticks())
    await asyncio.sleep(0)
    mdm._tick_queue.put_nowait(_tick("producer-new", SYMBOL, 17))
    await asyncio.wait_for(mdm._tick_queue.join(), timeout=1.0)
    consumer.cancel()
    await asyncio.gather(consumer, return_exceptions=True)

    assert processed == ["same-symbol-new", "other-stale-minute", "producer-new"]
    assert mdm._tick_queue._unfinished_tasks == mdm._tick_queue.qsize() == 0


@pytest.mark.asyncio
async def test_invalid_timestamp_tick_follows_consumer_policy_not_watermark_purge() -> (
    None
):
    mdm = _storage_mdm()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    )
    processed: list[str] = []
    mdm._process_queued_tick = lambda raw: processed.append(raw["id"])
    mdm._tick_queue.put_nowait(_tick("invalid-ts", SYMBOL, "not-a-timestamp"))

    await _run_consumer_until_join(mdm)

    assert processed == ["invalid-ts"]
    assert mdm._candle_metrics["queued_ticks_purged_after_hydration"] == 0


def test_sync_drain_applies_watermark_and_balances_task_done() -> None:
    mdm = _storage_mdm()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 16, tzinfo=timezone.utc)
    )
    processed: list[str] = []
    mdm._process_queued_tick = lambda raw: processed.append(raw["id"])
    for tick in [
        _tick("stale", SYMBOL, 15),
        _tick("equal", SYMBOL, 16),
        _tick("newer", SYMBOL, 17),
    ]:
        mdm._tick_queue.put_nowait(tick)

    mdm._drain_tick_queue_sync()

    assert processed == ["newer"]
    assert mdm._candle_metrics["queued_ticks_purged_after_hydration"] == 2
    assert mdm._tick_queue._unfinished_tasks == 0


def test_sync_drain_task_done_runs_when_processing_raises() -> None:
    mdm = _storage_mdm()
    mdm._tick_queue.put_nowait(_tick("newer", SYMBOL, 17))

    def boom(_raw: dict) -> None:
        raise RuntimeError("boom")

    mdm._process_queued_tick = boom
    with pytest.raises(RuntimeError):
        mdm._drain_tick_queue_sync()
    assert mdm._tick_queue._unfinished_tasks == 0


def test_watermark_updates_metrics_under_lock_without_lost_retained_count() -> None:
    mdm = _storage_mdm()
    engine = mdm.get_candle_engine(SYMBOL)
    engine.import_history(
        pd.DataFrame(
            [
                {
                    "timestamp": datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc),
                    "open": 1.0,
                    "high": 1.0,
                    "low": 1.0,
                    "close": 1.0,
                    "volume": 1,
                }
            ]
        )
    )
    mdm._tick_queue.put_nowait(_tick("queued", SYMBOL, 16))

    mdm._record_queue_watermark_after_hydration(SYMBOL)
    mdm._record_queue_watermark_after_hydration(SYMBOL)

    assert mdm._candle_queue_watermarks[SYMBOL] == pd.Timestamp(
        datetime(2026, 1, 1, 9, 15, tzinfo=timezone.utc)
    )
    assert mdm._candle_metrics["queued_ticks_retained_after_hydration"] == 2


def test_watermark_read_is_symbol_specific_and_canonicalized() -> None:
    mdm = _storage_mdm()
    mdm._canonical_symbol = lambda s: s.upper()
    mdm._candle_queue_watermarks[SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 16, tzinfo=timezone.utc)
    )
    mdm._candle_queue_watermarks[OTHER_SYMBOL] = pd.Timestamp(
        datetime(2026, 1, 1, 9, 10, tzinfo=timezone.utc)
    )

    assert mdm._queued_tick_at_or_before_watermark(_tick("a", SYMBOL.lower(), 16))
    assert not mdm._queued_tick_at_or_before_watermark(_tick("b", OTHER_SYMBOL, 16))


@pytest.mark.asyncio
async def test_stop_settles_running_tick_tasks_without_pending_task_warning() -> None:
    mdm = MarketDataManager(broker=None, websocket=None, settings={})
    loop = asyncio.get_running_loop()
    mdm._started = True

    async def wait_forever() -> None:
        await asyncio.Event().wait()

    mdm._tick_drain_task = loop.create_task(wait_forever())
    mdm._tick_consumer_task = loop.create_task(wait_forever())

    mdm.stop()
    await asyncio.sleep(0)

    assert mdm._tick_drain_task is None
    assert mdm._tick_consumer_task is None


@pytest.mark.asyncio
async def test_async_stop_awaits_tick_tasks_and_clears_references(tmp_path) -> None:
    from nifty_scalper_bot.storage.replay_archive import ReplayArchive, load_session

    mdm = MarketDataManager(broker=None, websocket=None, settings={})
    archive = ReplayArchive(tmp_path)
    mdm._replay_archive = archive
    observed = datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {}, observed)
    archive.record("tick", {"symbol": SYMBOL, "ltp": 25000}, observed)
    loop = asyncio.get_running_loop()
    mdm._started = True
    task_exits: list[str] = []

    async def wait_forever(name: str) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            task_exits.append(name)

    drain_task = loop.create_task(wait_forever("drain"))
    consumer_task = loop.create_task(wait_forever("consumer"))
    mdm._tick_drain_task = drain_task
    mdm._tick_consumer_task = consumer_task
    await asyncio.sleep(0)

    await mdm.async_stop()

    assert sorted(task_exits) == ["consumer", "drain"]
    assert not archive._thread.is_alive()
    assert archive.stats()["pending"] == 0
    assert [row["kind"] for row in load_session(tmp_path / "2026-12-01.jsonl")] == [
        "snapshot",
        "tick",
    ]
    assert drain_task.done()
    assert consumer_task.done()
    assert mdm._tick_drain_task is None
    assert mdm._tick_consumer_task is None


@pytest.mark.asyncio
async def test_async_stop_is_idempotent_and_leaves_no_pending_mdm_task() -> None:
    mdm = MarketDataManager(broker=None, websocket=None, settings={})
    loop = asyncio.get_running_loop()
    mdm._started = True

    async def wait_forever() -> None:
        await asyncio.Event().wait()

    drain_task = loop.create_task(wait_forever())
    consumer_task = loop.create_task(wait_forever())
    mdm._tick_drain_task = drain_task
    mdm._tick_consumer_task = consumer_task

    await mdm.async_stop()
    await mdm.async_stop()
    await asyncio.sleep(0)

    assert drain_task.done()
    assert consumer_task.done()
    assert not [task for task in (drain_task, consumer_task) if not task.done()]


@pytest.mark.asyncio
async def test_async_stop_does_not_block_or_close_running_loop() -> None:
    mdm = MarketDataManager(broker=None, websocket=None, settings={})
    loop = asyncio.get_running_loop()
    mdm._started = True

    async def wait_forever() -> None:
        await asyncio.Event().wait()

    mdm._tick_drain_task = loop.create_task(wait_forever())
    mdm._tick_consumer_task = loop.create_task(wait_forever())

    await asyncio.wait_for(mdm.async_stop(), timeout=1.0)

    assert loop.is_running()
    assert not loop.is_closed()


@pytest.mark.asyncio
async def test_async_stop_produces_no_mdm_task_destroyed_pending_warning() -> None:
    mdm = MarketDataManager(broker=None, websocket=None, settings={})
    loop = asyncio.get_running_loop()
    mdm._started = True
    contexts: list[dict] = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))

    async def wait_forever() -> None:
        await asyncio.Event().wait()

    mdm._tick_drain_task = loop.create_task(wait_forever())
    mdm._tick_consumer_task = loop.create_task(wait_forever())
    mdm._candle_flush_task = loop.create_task(wait_forever())
    try:
        await mdm.async_stop()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert mdm._candle_flush_task is None
    assert not [
        context
        for context in contexts
        if "Task was destroyed but it is pending" in str(context.get("message"))
    ]
