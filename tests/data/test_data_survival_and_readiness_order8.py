"""Order 8 regressions: data survival, reconnect cleanup, 0DTE Greeks, WS freshness."""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager
from nifty_scalper_bot.streaming.websocket_manager import (
    ConnectionState,
    WebSocketManager,
)

SYMBOL = "NFO:NIFTY26DEC25000CE"


def test_health_monitor_runtime_error_does_not_exit_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mdm = MarketDataManager(broker=None, websocket=None)
    calls = {"check": 0, "exit": 0}

    def _boom() -> None:
        calls["check"] += 1
        mdm._health_monitor_stop.set()
        raise RuntimeError("transient health monitor failure")

    def _wait(timeout: float) -> bool:
        return calls["check"] > 0

    monkeypatch.setattr(mdm, "_check_zombie_ticks", _boom)
    monkeypatch.setattr(mdm._health_monitor_stop, "wait", _wait)
    monkeypatch.setattr(
        os, "_exit", lambda _code: calls.__setitem__("exit", calls["exit"] + 1)
    )

    mdm._health_monitor_loop()

    assert calls["check"] == 1
    assert calls["exit"] == 0


def test_scout_poller_auth_error_degrades_without_exiting_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = Mock()
    broker.quote_any.side_effect = RuntimeError("HTTP 403 Unauthorized: Access Denied")
    mdm = MarketDataManager(broker=broker, websocket=None)
    mdm._rest_poll_enabled = True
    exits: list[int] = []
    waits: list[float] = []

    monkeypatch.setattr(mdm, "_symbols_for_poll", lambda: [SYMBOL])
    monkeypatch.setattr(mdm, "_is_ws_healthy", lambda: False)
    monkeypatch.setattr(mdm, "refresh_margin_snapshot", lambda: None)
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))

    def _stop_after_first_wait(timeout: float) -> bool:
        waits.append(timeout)
        mdm._rest_poll_stop.set()
        return True

    monkeypatch.setattr(mdm._rest_poll_stop, "wait", _stop_after_first_wait)
    monkeypatch.setattr(
        "nifty_scalper_bot.utils.market_hours.is_market_open",
        lambda: True,
    )

    mdm._rest_poll_loop()

    assert exits == []
    assert mdm.quote_api_available() is False
    status = mdm.quote_api_status_snapshot()
    assert status["available"] is False
    assert "403" in str(status["error"])
    assert waits and waits[0] >= 5.0


def test_base_has_fresh_ws_ltp_fails_closed_without_valid_timestamp() -> None:
    mdm = MarketDataManager(broker=None, websocket=None)
    mdm._latest_ticks[SYMBOL] = {
        "source": "ws",
        "ltp": 100.0,
        "timestamp_quality": "exchange",
    }
    # Invoke class method directly to verify the base contract fails closed.
    assert (
        MarketDataManager.has_fresh_ws_ltp(mdm, [SYMBOL], max_age_seconds=5.0) is False
    )

    now = datetime.now(timezone.utc)
    mdm._latest_ticks[SYMBOL] = {
        "source": "ws",
        "ltp": 100.0,
        "exchange_timestamp": now,
        "timestamp_quality": "synthetic",
    }
    assert (
        MarketDataManager.has_fresh_ws_ltp(mdm, [SYMBOL], max_age_seconds=5.0) is False
    )


@pytest.mark.asyncio
async def test_ws_connect_once_close_failure_still_schedules_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    bad_ticker = Mock()
    bad_ticker.connect.side_effect = RuntimeError("handshake failed")
    bad_ticker.close.side_effect = RuntimeError("close failed")
    scheduled: list[str] = []

    monkeypatch.setattr(manager, "_build_ticker", lambda: bad_ticker)
    monkeypatch.setattr(
        manager, "_schedule_reconnect", lambda reason: scheduled.append(reason)
    )
    monkeypatch.setattr(manager, "_is_within_trading_window", lambda: True)

    await manager._connect_once(reason="test")

    assert manager._ticker is None
    assert scheduled == ["connect_failure"]


@pytest.mark.asyncio
async def test_ws_reconnect_loop_survives_ticker_close_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    bad_ticker = Mock()
    bad_ticker.close.side_effect = RuntimeError("stale socket close failed")
    manager._ticker = bad_ticker
    attempts: list[str] = []

    async def _fake_connect_once(reason: str = "manual") -> None:
        attempts.append(reason)
        manager._connected.set()

    monkeypatch.setattr(manager, "_is_within_trading_window", lambda: True)
    monkeypatch.setattr(manager, "_circuit_is_open", lambda: False)
    monkeypatch.setattr(manager, "_next_backoff_delay", lambda: 0.001)
    monkeypatch.setattr(manager, "_connect_once", _fake_connect_once)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _delay: real_sleep(0))

    await manager._reconnect_loop("test")

    assert manager._ticker is None
    assert attempts == ["reconnect"]


def test_ws_on_ticks_does_not_mark_healthy_when_dispatch_fails_or_empty() -> None:
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    manager._ticker = ticker
    manager._state = ConnectionState.RECONNECTING
    manager._stream_health = "degraded"
    manager._circuit.failures = 3
    mdm = Mock()
    mdm.process_ticks.side_effect = RuntimeError("queue overflow")
    manager._market_data_manager = mdm

    manager._on_ticks(ticker, [{"instrument_token": 100, "last_price": 200.0}])

    assert not manager.is_connected()
    assert manager._state == ConnectionState.RECONNECTING
    assert manager._stream_health == "degraded"
    assert manager._circuit.failures == 3

    mdm.process_ticks.side_effect = None
    manager._on_ticks(ticker, [])
    assert not manager.is_connected()
    assert manager._circuit.failures == 3


@pytest.mark.parametrize(
    "ticks",
    [
        [{}],
        ["invalid"],
        [{"instrument_token": 0, "last_price": 200.0}],
        [{"instrument_token": 100, "last_price": float("nan")}],
        [{"instrument_token": 100, "last_price": 0.0}],
    ],
)
def test_ws_invalid_batch_cannot_restore_health_or_stop_fallback(ticks: list) -> None:
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    manager._ticker = ticker
    manager._state = ConnectionState.RECONNECTING
    manager._stream_health = "degraded"
    manager._circuit.failures = 3
    manager._fallback_active = True
    manager._fallback_stop_callback = Mock()
    manager._market_data_manager = Mock()

    manager._on_ticks(ticker, ticks)

    assert not manager.is_connected()
    assert manager._stream_health == "degraded"
    assert manager._circuit.failures == 3
    assert manager._fallback_active
    manager._fallback_stop_callback.assert_not_called()


def test_app_health_session_refresh_uses_mdm_broker_or_om_broker() -> None:
    from nifty_scalper_bot.core import app as app_module

    called: list[str] = []

    class _FakeClient:
        def get_profile(self) -> dict[str, str]:
            called.append("ok")
            return {"user_id": "TEST"}

    class _FakeMDM:
        def __init__(self, broker: object | None) -> None:
            self._broker = broker

    class _FakeOM:
        def __init__(self, broker: object | None) -> None:
            self._broker = broker

    class _FakeRateLimiter:
        def snapshot(self) -> dict[str, dict[str, float]]:
            return {}

    ctx = Mock()
    ctx.market_data_manager = _FakeMDM(broker=None)
    ctx.order_manager = _FakeOM(broker=_FakeClient())
    orig_getter = app_module.get_latest_bot_context
    app_module.get_latest_bot_context = lambda: ctx
    try:
        guard = app_module.TradingSessionGuard(
            rate_limiter=_FakeRateLimiter(),
            risk_manager=Mock(is_halted=lambda: False),
            allow_out_of_hours=True,
        )
        guard._session_validated_at = datetime.now(timezone.utc) - timedelta(hours=30)
        result = guard.evaluate()
        assert called == ["ok"], f"Expected OM broker fallback refresh, got {result}"

        # Also verify mdm._broker takes priority when present.
        called.clear()
        ctx.market_data_manager = _FakeMDM(broker=_FakeClient())
        ctx.order_manager = _FakeOM(broker=None)
        guard._session_validated_at = datetime.now(timezone.utc) - timedelta(hours=30)
        if hasattr(guard, "_last_profile_refresh"):
            delattr(guard, "_last_profile_refresh")
        result2 = guard.evaluate()
        assert called == ["ok"], f"Expected MDM _broker refresh, got {result2}"
    finally:
        app_module.get_latest_bot_context = orig_getter
