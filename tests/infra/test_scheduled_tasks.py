from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any

import pytest

from nifty_scalper_bot.infra.scheduled_tasks import (
    get_trade_replication_status,
    run_archive_rotation,
    run_periodic_task,
    start_background_tasks,
    start_trade_replication_task,
)


class _DummyLogger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, dict[str, object]]] = []

    def info(self, message: str, *, extra: dict[str, object]) -> None:
        self.messages.append((message, extra))


class _DummyOrderManager:
    def __init__(self, history_path: Any | None) -> None:
        self._history_persist_path = history_path

    def persist_history_batch(self) -> None:  # pragma: no cover - simple stub
        return None


@pytest.mark.asyncio
async def test_run_periodic_task_executes_async_callable() -> None:
    call_count = 0

    async def task_fn() -> None:
        nonlocal call_count
        call_count += 1

    task = asyncio.create_task(run_periodic_task(task_fn, 0.0, "unit"))
    await asyncio.sleep(0.01)
    assert call_count >= 1
    task.cancel()
    await task


@pytest.mark.asyncio
async def test_run_periodic_task_executes_sync_callable() -> None:
    call_count = 0

    def task_fn() -> None:
        nonlocal call_count
        call_count += 1

    task = asyncio.create_task(run_periodic_task(task_fn, 0.0, "unit-sync"))
    await asyncio.sleep(0.01)
    assert call_count >= 1
    task.cancel()
    await task


@pytest.mark.asyncio
async def test_run_archive_rotation_handles_missing_path(tmp_path: Any) -> None:
    order_manager = _DummyOrderManager(history_path=None)
    await run_archive_rotation(order_manager, max_age_days=1)


@pytest.mark.asyncio
async def test_run_archive_rotation_invokes_rotate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    recorded: dict[str, Any] = {}

    def fake_rotate(path: Any, max_age_days: int) -> None:
        recorded["path"] = path
        recorded["max_age_days"] = max_age_days

    monkeypatch.setattr(
        "nifty_scalper_bot.infra.scheduled_tasks.rotate_order_history_archive",
        fake_rotate,
    )

    history_path = tmp_path / "orders.jsonl"
    manager = _DummyOrderManager(history_path=history_path)
    await run_archive_rotation(manager, max_age_days=12)

    assert recorded == {"path": history_path, "max_age_days": 12}


def test_start_background_tasks_creates_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[Any] = []

    class _FakeTask:
        def __init__(self, coro: Awaitable[Any]) -> None:
            self.coro = coro

    def fake_create_task(coro: Awaitable[Any]) -> _FakeTask:
        task = _FakeTask(coro)
        created.append(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", fake_create_task)

    history_path = "memory"
    manager = _DummyOrderManager(history_path=history_path)
    logger = _DummyLogger()

    tasks = start_background_tasks(manager, logger)

    assert len(tasks) == 2
    assert created == tasks
    assert logger.messages[-1][0] == "Scheduled maintenance tasks created"
    assert logger.messages[-1][1]["count"] == 2


def test_start_trade_replication_task_is_independent_of_execution_stack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    created: list[Any] = []

    class _FakeTask:
        def __init__(self, coro: Awaitable[Any]) -> None:
            self.coro = coro
            self.callbacks: list[Any] = []

        def add_done_callback(self, callback: Any) -> None:
            self.callbacks.append(callback)

    class _Replicator:
        def replicate_once(self) -> dict[str, int]:
            return {"events": 0, "ledger": 0, "checkpoint": 0}

    def fake_create_task(coro: Awaitable[Any]) -> _FakeTask:
        task = _FakeTask(coro)
        created.append(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", fake_create_task)
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.scheduled_tasks.build_supabase_trade_replicator",
        lambda _path: _Replicator(),
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.scheduled_tasks.replication_interval_seconds",
        lambda: 30.0,
    )

    task = start_trade_replication_task(tmp_path / "trades.db")

    assert task is created[0]
    assert len(created) == 1


@pytest.mark.asyncio
async def test_run_periodic_task_logs_task_name_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, tuple[Any, ...]]] = []

    class _Logger:
        def debug(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def info(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def error(self, message: str, *args: Any, **_kwargs: Any) -> None:
            messages.append((message, args))

    monkeypatch.setattr("nifty_scalper_bot.infra.scheduled_tasks.LOGGER", _Logger())

    def fail() -> None:
        raise RuntimeError("remote unavailable")

    task = asyncio.create_task(run_periodic_task(fail, 0.0, "replicate_trade"))
    await asyncio.sleep(0.01)
    task.cancel()
    await task

    assert messages[-1][0] == "Periodic task failed name=%s error=%s"
    assert messages[-1][1][0] == "replicate_trade"
    assert str(messages[-1][1][1]) == "remote unavailable"


@pytest.mark.asyncio
async def test_periodic_task_can_run_immediately_before_sleep() -> None:
    calls = 0

    def task_fn() -> None:
        nonlocal calls
        calls += 1

    task = asyncio.create_task(
        run_periodic_task(task_fn, 60.0, "immediate", run_immediately=True)
    )
    await asyncio.sleep(0.01)
    assert calls == 1
    task.cancel()
    await task


def test_trade_replication_disabled_status_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    monkeypatch.setattr(
        "nifty_scalper_bot.infra.scheduled_tasks.build_supabase_trade_replicator",
        lambda _path: None,
    )

    assert start_trade_replication_task(tmp_path / "trades.db") is None
    status = get_trade_replication_status()
    assert status["enabled"] is False
    assert status["task_state"] == "disabled"
    assert status["last_error"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "window,idle,expected_calls", [(False, True, 0), (True, False, 0), (True, True, 2)]
)
async def test_replay_compactor_coordinates_both_streams_with_research(
    monkeypatch,
    tmp_path,
    window,
    idle,
    expected_calls,
):
    from contextlib import contextmanager

    from nifty_scalper_bot.config import paths
    from nifty_scalper_bot.infra import scheduled_tasks
    from nifty_scalper_bot.ops import research_jobs
    from nifty_scalper_bot.storage import replay_compaction

    monkeypatch.setenv("REPLAY_ARCHIVE_COMPACTION_ENABLED", "true")
    monkeypatch.delenv("REPLAY_GDRIVE_REMOTE", raising=False)
    monkeypatch.setattr(paths, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(replay_compaction, "compaction_window_open", lambda: window)
    calls = []
    guarded = False

    @contextmanager
    def guard(_root):
        nonlocal guarded
        guarded = idle
        try:
            yield idle
        finally:
            guarded = False

    def compact(directory, *, raw_ingress=False):
        assert guarded
        calls.append((directory, raw_ingress))
        return []

    async def run_once(task_fn, **_kwargs):
        await task_fn()

    monkeypatch.setattr(research_jobs, "archive_maintenance_guard", guard)
    monkeypatch.setattr(replay_compaction, "compact_prior_sessions", compact)
    monkeypatch.setattr(scheduled_tasks, "run_periodic_task", run_once)
    task = scheduled_tasks.start_replay_compaction_task()
    assert task is not None
    await task
    assert len(calls) == expected_calls
    if expected_calls:
        assert calls == [
            (tmp_path / "replay_archive", False),
            (tmp_path / "replay_raw_ingress", True),
        ]
