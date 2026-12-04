"""Retired KiteTicker callbacks must not corrupt the active transport generation."""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import Mock

import pytest

from nifty_scalper_bot.streaming.websocket_manager import (
    ConnectionState,
    WebSocketManager,
)


def test_retired_ticker_callbacks_cannot_disconnect_or_feed_active_session() -> None:
    delivered = []
    manager = WebSocketManager(
        api_key="dummy",
        access_token="dummy",
        on_tick=lambda tick: delivered.append(tick),
    )
    active = object()
    retired = object()
    reconnects = []
    manager._ticker = active
    manager._connected.set()
    manager._state = ConnectionState.CONNECTED
    manager._stream_health = "healthy"
    manager._last_pong_mono = 123.0
    manager._schedule_reconnect = lambda reason: reconnects.append(reason)

    manager._on_ticks(retired, [{"instrument_token": 123}])
    manager._on_pong(retired)
    manager._on_error(retired, 1006, "late old socket")
    manager._on_close(retired, 1006, "late old socket")
    manager._on_connect(retired, {})

    assert delivered == []
    assert reconnects == []
    assert manager._connected.is_set()
    assert manager._state is ConnectionState.CONNECTED
    assert manager._stream_health == "healthy"
    assert manager._last_pong_mono == 123.0


def test_current_ticker_close_still_disarms_and_schedules_reconnect() -> None:
    manager = WebSocketManager(api_key="dummy", access_token="dummy")
    active = object()
    manager._ticker = active
    manager._connected.set()
    manager._state = ConnectionState.CONNECTED
    manager._is_within_trading_window = lambda: True
    reconnects = []
    manager._schedule_reconnect = lambda reason: reconnects.append(reason)

    manager._on_close(active, 1006, "closing_handshake_timeout")

    assert not manager._connected.is_set()
    assert manager._state is ConnectionState.DISCONNECTED
    assert manager._stream_health == "degraded"
    assert reconnects == ["close:1006"]


def test_expected_shutdown_1006_does_not_raise_alarm_or_reconnect() -> None:
    """A systemd-controlled stop is not a live-feed outage."""
    manager = WebSocketManager(api_key="dummy", access_token="dummy")
    active = object()
    manager._ticker = active
    manager._connected.set()
    manager._state = ConnectionState.CONNECTED
    manager._manual_disconnect = True
    manager._shutdown = True
    reconnects = []
    errors = []
    manager._schedule_reconnect = lambda reason: reconnects.append(reason)
    manager._on_error_callback = lambda error: errors.append(error)

    manager._on_error(active, 1006, "closing_handshake_timeout")
    manager._on_close(active, 1006, "closing_handshake_timeout")

    assert not manager._connected.is_set()
    assert manager._state is ConnectionState.DISCONNECTED
    assert manager._stream_health == "idle"
    assert reconnects == []
    assert errors == []


def test_live_1006_still_notifies_error_and_reconnects() -> None:
    """Never suppress unexpected faults outside deliberate shutdown."""
    manager = WebSocketManager(api_key="dummy", access_token="dummy")
    active = object()
    manager._ticker = active
    manager._connected.set()
    manager._state = ConnectionState.CONNECTED
    manager._shutdown = False
    manager._manual_disconnect = False
    reconnects = []
    errors = []
    manager._schedule_reconnect = lambda reason: reconnects.append(reason)
    manager._on_error_callback = lambda error: errors.append(str(error))

    manager._on_error(active, 1006, "unexpected_disconnect")

    assert manager._stream_health == "degraded"
    assert reconnects == ["error:1006"]
    assert len(errors) == 1
    assert "unexpected_disconnect" in errors[0]


def test_kite_order_updates_are_serial_and_do_not_block_tick_thread() -> None:
    manager = WebSocketManager(api_key="dummy", access_token="dummy")
    active = type("Ticker", (), {})()
    manager._ticker = active
    received: list[str] = []
    completed = threading.Event()

    def on_order(update: dict[str, str]) -> None:
        received.append(update["order_id"])
        if len(received) == 2:
            completed.set()

    manager.set_order_update_callback(on_order)
    manager._bind_handlers(active)
    assert active.on_order_update is not None

    active.on_order_update(active, {"order_id": "broker-1", "status": "OPEN"})
    active.on_order_update(active, {"order_id": "broker-2", "status": "COMPLETE"})
    assert completed.wait(timeout=2)
    assert received == ["broker-1", "broker-2"]

    executor = manager._order_update_executor
    assert executor is not None
    executor.shutdown(wait=True)


def test_kite_order_updates_from_retired_session_and_invalid_ids_are_ignored() -> None:
    manager = WebSocketManager(api_key="dummy", access_token="dummy")
    active = object()
    manager._ticker = active
    received: list[dict[str, str]] = []
    manager.set_order_update_callback(received.append)

    manager._on_order_update(object(), {"order_id": "old", "status": "COMPLETE"})
    manager._on_order_update(active, {"status": "COMPLETE"})
    manager._on_order_update(active, "invalid")
    assert received == []
    assert manager._order_update_executor is None


@pytest.mark.parametrize("retirement", ["stopping", "detached"])
@pytest.mark.parametrize("callback", ["connect", "ticks", "pong"])
def test_retired_ticker_cannot_reopen_market_data(
    retirement: str, callback: str
) -> None:
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    manager._ticker = ticker
    mdm = Mock()
    manager._market_data_manager = mdm
    if retirement == "stopping":
        manager.stop()
    else:
        manager._ticker = None

    if callback == "connect":
        manager._on_connect(ticker, {})
    elif callback == "ticks":
        manager._on_ticks(ticker, [{"instrument_token": 100, "last_price": 200.0}])
    else:
        manager._on_pong(ticker)

    assert not manager.is_connected()
    ticker.subscribe.assert_not_called()
    mdm.process_ticks.assert_not_called()
    mdm.update_authoritative_ticks.assert_not_called()


def test_market_data_dispatch_cannot_restore_transport_after_stop() -> None:
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session")
    manager._ticker = ticker
    mdm = Mock()
    mdm.process_ticks.side_effect = lambda _: manager.stop()
    manager._market_data_manager = mdm

    manager._on_ticks(ticker, [{"instrument_token": 100, "last_price": 200.0}])

    mdm.process_ticks.assert_called_once()
    mdm.update_authoritative_ticks.assert_not_called()
    assert not manager.is_connected()


def test_current_ticker_still_delivers_market_data() -> None:
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session")
    manager._ticker = ticker
    mdm = Mock()
    manager._market_data_manager = mdm
    ticks = [{"instrument_token": 100, "last_price": 200.0}]

    manager._on_ticks(ticker, ticks)

    mdm.process_ticks.assert_called_once_with(ticks)
    mdm.update_authoritative_ticks.assert_called_once_with(ticks)
    assert manager.is_connected()


@pytest.mark.asyncio
@pytest.mark.parametrize("received_tick", [False, True])
async def test_watchdog_disconnects_silent_subscribed_stream(
    monkeypatch: pytest.MonkeyPatch, received_tick: bool
) -> None:
    manager = WebSocketManager(
        "key",
        "token",
        tokens=[100],
        heartbeat_interval_seconds=0.001,
        heartbeat_timeout_seconds=60.0,
        stale_threshold_seconds=1.0,
        trading_window_enabled=False,
    )
    ticker = Mock()
    manager._ticker = ticker
    manager._connected.set()
    manager._state = ConnectionState.CONNECTED
    manager._connect_started_mono = time.monotonic() - 5.0
    manager._last_tick_mono = manager._connect_started_mono if received_tick else 0.0
    manager._last_pong_mono = time.monotonic()
    reconnects: list[str] = []

    def schedule(reason: str) -> None:
        reconnects.append(reason)
        manager._shutdown = True

    monkeypatch.setattr(manager, "_schedule_reconnect", schedule)

    await asyncio.wait_for(manager._watchdog_loop(), timeout=1.0)

    assert reconnects == ["watchdog_tick_stale"]
    assert not manager.is_connected()
    assert manager._stream_health == "degraded"

    manager._shutdown = False
    manager._on_pong(ticker)

    assert not manager.is_connected()
    assert manager._stream_health == "degraded"


@pytest.mark.asyncio
async def test_replacing_ticker_invalidates_previous_session_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = WebSocketManager("key", "token", tokens=[100])
    manager._last_tick_mono = time.monotonic()
    manager._last_pong_mono = time.monotonic()
    ticker = Mock()
    monkeypatch.setattr(manager, "_build_ticker", lambda: ticker)

    await manager._replace_ticker()

    assert manager._last_tick_mono == 0.0
    assert manager._last_pong_mono == 0.0
