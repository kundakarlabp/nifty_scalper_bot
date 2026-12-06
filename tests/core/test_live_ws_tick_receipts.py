from __future__ import annotations

from datetime import datetime, timezone
import time

import pytest

from nifty_scalper_bot.core.live_ws_tick_receipts import apply_patch
from nifty_scalper_bot.data.market_data_manager import MarketDataManager


class DummyBroker:
    pass


@pytest.fixture(autouse=True)
def _isolate_class_patch():
    """Do not leak the test-installed MDM adapter into unrelated test modules."""
    original_emit = MarketDataManager._emit_tick
    original_snapshot = MarketDataManager.get_symbol_snapshot
    marker_name = "_live_ws_tick_receipt_patch_installed"
    marker_present = hasattr(MarketDataManager, marker_name)
    marker_value = getattr(MarketDataManager, marker_name, None)
    try:
        yield
    finally:
        MarketDataManager._emit_tick = original_emit  # type: ignore[method-assign]
        MarketDataManager.get_symbol_snapshot = original_snapshot  # type: ignore[method-assign]
        if marker_present:
            setattr(MarketDataManager, marker_name, marker_value)
        elif hasattr(MarketDataManager, marker_name):
            delattr(MarketDataManager, marker_name)


def _seed_future_cache(mdm: MarketDataManager, symbol: str, token: int) -> None:
    future = datetime.now(timezone.utc).timestamp() + 60.0
    mdm._latest_ticks[mdm._canonical_symbol(symbol)] = {  # noqa: SLF001
        "symbol": symbol,
        "instrument_token": token,
        "ltp": 100.0,
        "timestamp": future,
        "exchange_timestamp": future,
        "source": "ws",
        "bid": 99.9,
        "ask": 100.1,
        "depth": {"buy": [{"price": 99.9}], "sell": [{"price": 100.1}]},
    }


def _activate_selected_pe(mdm: MarketDataManager, symbol: str) -> None:
    mdm._selected_pe_symbol = symbol  # noqa: SLF001
    mdm.subscribe(symbol, lambda _tick: None)


def _emit_live_tick(
    mdm: MarketDataManager,
    symbol: str,
    token: int,
    *,
    ltp: float,
    source: str = "ws",
    received_at: float | None = None,
) -> None:
    exchange_ts = datetime.now(timezone.utc).timestamp()
    mdm._emit_tick(  # noqa: SLF001
        symbol,
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": ltp,
            "bid": ltp - 0.1,
            "ask": ltp + 0.1,
            "timestamp": exchange_ts,
            "exchange_timestamp": exchange_ts,
            "received_at": received_at if received_at is not None else exchange_ts,
            "source": source,
            "depth": {
                "buy": [{"price": ltp - 0.1}],
                "sell": [{"price": ltp + 0.1}],
            },
        },
        source=source,
    )


def test_cache_rejected_current_generation_ws_ticks_count_for_live_execution() -> None:
    """#1157 fanout ticks must also satisfy the genuine live-tick execution gate."""
    apply_patch()
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000PE"
    token = 123
    mdm.register_symbol(symbol, token)
    _activate_selected_pe(mdm, symbol)
    _seed_future_cache(mdm, symbol, token)

    now = time.time()
    _emit_live_tick(mdm, symbol, token, ltp=101.0, received_at=now - 1.0)
    _emit_live_tick(mdm, symbol, token, ltp=101.5, received_at=now - 0.5)

    snapshot = mdm.get_symbol_snapshot(symbol)
    assert snapshot.real_ticks_last_60s == 2

    # Reconnect invalidates the receipt proof for the previous generation.
    with mdm._lock:
        mdm._begin_subscription_generation_locked(symbol, token, reason="test")
    assert mdm.get_symbol_snapshot(symbol).real_ticks_last_60s == 0


def test_poll_ticks_do_not_inflate_genuine_ws_receipt_count() -> None:
    """REST/poll freshness must not satisfy the LIVE real-WebSocket-tick proof."""
    apply_patch()
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000PE"
    token = 123
    mdm.register_symbol(symbol, token)

    _emit_live_tick(mdm, symbol, token, ltp=101.0, source="poll")
    _emit_live_tick(mdm, symbol, token, ltp=101.5, source="poll")

    snapshot = mdm.get_symbol_snapshot(symbol)
    assert snapshot.real_ticks_last_60s == 0


def test_live_ws_receipt_proof_expires_after_sixty_seconds() -> None:
    """Receipt proof is rolling, not a session-long latch."""
    apply_patch()
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000PE"
    token = 123
    mdm.register_symbol(symbol, token)
    _activate_selected_pe(mdm, symbol)
    _seed_future_cache(mdm, symbol, token)

    _emit_live_tick(mdm, symbol, token, ltp=101.0)
    receipts = mdm._live_ws_receipts_60s[mdm._canonical_symbol(symbol)]  # noqa: SLF001
    receipts.clear()
    receipts.extend([time.monotonic() - 61.0, time.monotonic() - 60.5])

    snapshot = mdm.get_symbol_snapshot(symbol)
    assert snapshot.real_ticks_last_60s == 0


def test_stored_ws_ticks_are_not_double_counted() -> None:
    """Normal stored WS history and receipt proof represent the same observations."""
    apply_patch()
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000PE"
    token = 123
    mdm.register_symbol(symbol, token)
    _activate_selected_pe(mdm, symbol)

    _emit_live_tick(mdm, symbol, token, ltp=101.0)
    _emit_live_tick(mdm, symbol, token, ltp=101.5)

    snapshot = mdm.get_symbol_snapshot(symbol)
    assert snapshot.real_ticks_last_60s == 2


def test_delayed_old_ws_receipt_does_not_renew_live_proof() -> None:
    """Processing a delayed packet cannot move its ingress receipt into the window."""
    apply_patch()
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000PE"
    token = 123
    mdm.register_symbol(symbol, token)
    _activate_selected_pe(mdm, symbol)
    _seed_future_cache(mdm, symbol, token)

    _emit_live_tick(mdm, symbol, token, ltp=101.0, received_at=time.time() - 61.0)
    assert mdm.get_symbol_snapshot(symbol).real_ticks_last_60s == 0
