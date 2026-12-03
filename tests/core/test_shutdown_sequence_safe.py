import asyncio
import threading
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.core.app import _reconcile_state, shutdown_sequence


class Dummy:
    def stop(self):
        return None


class Ctx:
    strategy_runner = Dummy()
    order_manager = Dummy()
    market_data_manager = Dummy()
    position_manager = Dummy()
    persistent_state = Dummy()
    config = type("Cfg", (), {"close_positions_on_shutdown": False})()
    streamer = Dummy()


@pytest.mark.asyncio
async def test_shutdown_sequence_no_proc():
    ctx = Ctx()
    await shutdown_sequence(ctx)


@pytest.mark.asyncio
async def test_shutdown_sequence_awaits_market_data_manager_async_stop_first():
    calls = []

    class MDM:
        async def async_stop(self):
            calls.append("async_stop")

        def stop(self):
            calls.append("stop")

    ctx = Ctx()
    ctx.market_data_manager = MDM()

    await shutdown_sequence(ctx)

    assert calls == ["async_stop"]


@pytest.mark.asyncio
async def test_shutdown_stops_rearm_and_position_reconciliation_before_runner():
    ctx = Ctx()
    calls = []
    started = asyncio.Event()

    async def periodic(name):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            calls.append(name)

    class Runner:
        def stop(self):
            calls.append("runner")

    ctx.strategy_runner = Runner()
    ctx.live_readiness_rearm_task = asyncio.create_task(periodic("rearm"))
    ctx.position_reconciliation_task = asyncio.create_task(periodic("reconcile"))
    tasks = (ctx.live_readiness_rearm_task, ctx.position_reconciliation_task)
    try:
        await started.wait()
        await shutdown_sequence(ctx)
        assert calls == ["rearm", "reconcile", "runner"]
        assert all(task.cancelled() for task in tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_reconciliation_waits_for_its_sync_worker():
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def get_positions():
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=5):
            raise TimeoutError("test worker was not released")
        return []

    ctx = SimpleNamespace(
        broker_client=SimpleNamespace(get_positions=get_positions),
        order_manager=None,
        position_manager=SimpleNamespace(synchronize_with_broker=lambda _rows: None),
    )
    task = asyncio.create_task(_reconcile_state(ctx, source="test"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        outcome = await asyncio.gather(task, return_exceptions=True)
    assert isinstance(outcome[0], asyncio.CancelledError)
