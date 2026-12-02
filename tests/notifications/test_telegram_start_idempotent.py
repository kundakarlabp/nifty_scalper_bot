"""TelegramBot.start() must be idempotent so it can be started early (before the
data-hydration pipeline) and the later in-pipeline call becomes a safe no-op.
This underpins the fix that makes operator commands live regardless of market
data readiness. Async so it executes under the repo conftest hook.
"""

from __future__ import annotations

import pytest

from nifty_scalper_bot.notifications.telegram_controller import TelegramBot, TelegramDeps


async def test_start_is_idempotent_when_already_started() -> None:
    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)
    # Simulate a successful first start without touching the network.
    bot._started = True
    bot._running = True

    register_calls = {"n": 0}
    original = bot._register_handlers

    def _counting_register() -> None:
        register_calls["n"] += 1
        return original()

    bot._register_handlers = _counting_register  # type: ignore[method-assign]

    # A second start() (the later in-pipeline call) must no-op: no handler
    # re-registration, no polling attempt, no exception.
    await bot.start()
    assert register_calls["n"] == 0
    assert bot._started is True


async def test_handlers_registered_flag_guards_double_registration() -> None:
    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)
    # _register_handlers must be safe to call twice (guard on _handlers_registered).
    assert bot._handlers_registered is False
    bot._register_handlers()
    assert bot._handlers_registered is True
    # second call is a no-op (would raise if it tried to re-add on a real app twice)
    bot._register_handlers()
    assert bot._handlers_registered is True


async def test_start_clears_webhook_and_drops_pending_before_polling() -> None:
    # Regression: operator commands were unresponsive because start_polling ran
    # without first clearing a possible webhook / stale backlog, causing a 409
    # Conflict on getUpdates. start() must delete the webhook (drop_pending=True)
    # and start polling with drop_pending_updates=True.
    from unittest.mock import AsyncMock, MagicMock

    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)

    app = MagicMock()
    app.initialize = AsyncMock()
    app.start = AsyncMock()
    app.bot.delete_webhook = AsyncMock()
    app.updater = MagicMock()
    app.updater.start_polling = AsyncMock()
    bot.application = app
    bot._register_handlers = lambda: None  # type: ignore[method-assign]
    bot._safe_send = AsyncMock()  # type: ignore[method-assign]
    bot._ensure_alert_worker = lambda: None  # type: ignore[method-assign]
    bot._bg_task_started = True  # skip heartbeat task creation

    await bot.start()

    app.bot.delete_webhook.assert_awaited_once_with(drop_pending_updates=True)
    app.updater.start_polling.assert_awaited_once_with(drop_pending_updates=True)


async def test_dispatch_alert_timeout_is_quiet_not_error(caplog) -> None:
    # A transient timeout while sending a best-effort alert must be logged quietly
    # (debug), not as a scary ❌ ERROR. Alerts are best-effort; a timeout just means
    # the message didn't go out.
    import logging
    from unittest.mock import AsyncMock, MagicMock

    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)
    app = MagicMock()
    app.bot = MagicMock()
    bot._app = app
    bot._telegram_hold_until = None
    bot._telegram_last_dispatch_at = None

    messenger = MagicMock()
    messenger.send_text = AsyncMock(side_effect=TimeoutError("Timed out"))
    bot._ensure_messenger = lambda *_a, **_k: messenger

    with caplog.at_level(logging.DEBUG):
        await bot._dispatch_alert("hello", "info")

    msgs = [r.getMessage() for r in caplog.records]
    assert not any("Failure in _dispatch_alert send" in m for m in msgs), "timeout must not log as ERROR"
    assert any("transient failure" in m for m in msgs), "timeout should log a quiet transient line"


async def test_ptb_error_handler_classifies_conflict() -> None:
    # The error handler must surface a 409 polling conflict explicitly (the #1
    # cause of "Telegram not responding"), not let it vanish into PTB's generic
    # "Exception happened while polling" with no cause.
    import logging
    from types import SimpleNamespace

    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)

    records: list[tuple[int, str]] = []

    class _Cap(logging.Handler):
        def emit(self, r: logging.LogRecord) -> None:
            records.append((r.levelno, r.getMessage()))

    h = _Cap()
    root = logging.getLogger("nifty_scalper_bot.notifications.telegram_controller")
    root.addHandler(h)
    try:
        ctx = SimpleNamespace(error=Exception("Conflict: terminated by other getUpdates request"))
        await bot._on_ptb_error(None, ctx)
    finally:
        root.removeHandler(h)

    assert any("TELEGRAM_POLLING_CONFLICT" in m for _lv, m in records), \
        "409 conflict must be logged explicitly so the duplicate-poller cause is visible"


async def test_start_retries_on_transient_timeout(monkeypatch) -> None:
    # A TimedOut during startup must NOT leave Telegram dead for the session; it
    # should schedule a background retry (commands recover on their own).
    from unittest.mock import AsyncMock, MagicMock
    from telegram.error import TimedOut
    import asyncio

    deps = TelegramDeps(token="dummy", chat_id=1, app_version="t")
    bot = TelegramBot(deps)
    app = MagicMock()
    app.initialize = AsyncMock(side_effect=TimedOut("Timed out"))  # fail at init
    app.running = False
    app.updater.running = False
    app.shutdown = AsyncMock()
    app.add_error_handler = MagicMock()
    bot.application = app
    bot._register_handlers = lambda: None  # type: ignore[method-assign]

    scheduled = {"n": 0}
    real_create_task = asyncio.create_task
    def _spy(coro, **k):
        if k.get("name") == "telegram-start-retry":
            scheduled["n"] += 1
            coro.close()  # don't actually run the retry
            return MagicMock()
        return real_create_task(coro, **k)
    monkeypatch.setattr(asyncio, "create_task", _spy)

    await bot.start()
    assert scheduled["n"] == 1, "transient timeout must schedule a retry, not give up"
    assert bot._started is False  # reset so the retry can re-enter


async def test_updater_stops_before_telegram_app_shutdown(monkeypatch) -> None:
    """Stop long polling before application shutdown; do not stop it twice."""
    from unittest.mock import AsyncMock

    from nifty_scalper_bot.notifications import telegram_controller

    deps = TelegramDeps(token="dummy", chat_id=12345, app_version="test")
    bot = TelegramBot(deps)
    bot._running = True
    bot._started = True
    events: list[str] = []

    async def stop_updater() -> None:
        events.append("updater")

    async def shutdown_bot() -> None:
        events.append("shutdown")

    bot.application.updater.stop = AsyncMock(side_effect=stop_updater)
    bot.application.stop = AsyncMock()
    bot.application.shutdown = AsyncMock()
    bot.shutdown = AsyncMock(side_effect=shutdown_bot)
    monkeypatch.setattr(
        telegram_controller, "release_polling_owner", lambda **_kwargs: None
    )

    await bot.stop()

    assert events == ["updater", "shutdown"]
    bot.application.stop.assert_not_awaited()
    bot.application.shutdown.assert_not_awaited()
    assert bot._started is False


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_start_retry_unwinds_partially_started_application(
    monkeypatch, cleanup_fails
) -> None:
    """A polling timeout must not leave the Application running into retry."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from telegram.error import TimedOut

    from nifty_scalper_bot.notifications import telegram_controller

    bot = TelegramBot(TelegramDeps(token="dummy", chat_id=12345, app_version="test"))
    events: list[str] = []
    updater = SimpleNamespace(running=False)
    app = SimpleNamespace(running=False, updater=updater, handlers={})

    async def start_app() -> None:
        if app.running:
            raise RuntimeError("Application is already running")
        app.running = True
        events.append("app-start")

    async def start_polling(**_kwargs) -> None:
        updater.running = True
        events.append("poll-start")
        if events.count("poll-start") == 1:
            raise TimedOut("polling startup timed out")

    async def stop_polling() -> None:
        assert updater.running and app.running
        events.append("poll-stop")
        if cleanup_fails:
            raise RuntimeError("polling teardown uncertain")
        updater.running = False

    async def stop_app() -> None:
        assert not updater.running and app.running
        app.running = False
        events.append("app-stop")

    async def shutdown_app() -> None:
        assert not updater.running and not app.running
        events.append("app-shutdown")

    updater.start_polling = AsyncMock(side_effect=start_polling)
    updater.stop = AsyncMock(side_effect=stop_polling)
    app.initialize = AsyncMock()
    app.start = AsyncMock(side_effect=start_app)
    app.stop = AsyncMock(side_effect=stop_app)
    app.shutdown = AsyncMock(side_effect=shutdown_app)
    app.bot = SimpleNamespace(delete_webhook=AsyncMock())
    app.add_error_handler = Mock()
    bot.application = app
    monkeypatch.setattr(bot, "_register_handlers", lambda: None)
    monkeypatch.setattr(bot, "_safe_send", AsyncMock())
    monkeypatch.setattr(bot, "_ensure_alert_worker", lambda: None)
    bot._bg_task_started = True

    monkeypatch.setattr(telegram_controller, "claim_polling_owner", lambda **_: True)
    monkeypatch.setattr(
        telegram_controller,
        "release_polling_owner",
        lambda **_: events.append("release"),
    )
    original_create_task = asyncio.create_task

    def record_retry(coro, **kwargs):
        if kwargs.get("name") == "telegram-start-retry":
            coro.close()
            events.append("retry")
            return Mock()
        return original_create_task(coro, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", record_retry)
    await bot.start()

    if cleanup_fails:
        assert events == ["app-start", "poll-start", "poll-stop"]
        assert app.running and updater.running and bot._running
        await bot.start()
        assert events == ["app-start", "poll-start", "poll-stop"]
        return

    assert events == [
        "app-start",
        "poll-start",
        "poll-stop",
        "app-stop",
        "app-shutdown",
        "release",
        "retry",
    ]
    assert not bot._started and not bot._running
    await bot.start()
    assert events[-2:] == ["app-start", "poll-start"]
    assert app.running and updater.running and bot._started
    assert bot._start_retry_attempt == 0
