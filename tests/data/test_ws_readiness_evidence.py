"""The live readiness bypass must require current WebSocket evidence."""

from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager

SYMBOL = "NFO:NIFTY26JUL25000CE"


@pytest.mark.parametrize(
    "source, prior_source, expected",
    [
        ("ws", None, True),
        ("rest_quote", "ws", False),
        ("poll", "ws", False),
        (None, "ws", False),
    ],
)
def test_depth_alias_cannot_prove_websocket_transport(source, prior_source, expected):
    mdm = MarketDataManager(broker=None, websocket=None)
    stamp = datetime.now(timezone.utc)
    mdm._latest_ticks[SYMBOL] = {
        "source": source,
        "timestamp_ms": stamp.timestamp() * 1000,
        "timestamp_quality": "exchange",
        "ltp": 100,
        "bid": 99.95,
        "ask": 100.05,
        "depth": {"buy": [{"price": 99.95}], "sell": [{"price": 100.05}]},
        "bid_ask_source": "market_depth",
    }
    mdm._last_tick_source[SYMBOL] = prior_source
    assert mdm.has_ws_tradable_quote([SYMBOL]) is expected


@pytest.mark.parametrize("encoding", ["datetime", "iso", "seconds", "milliseconds"])
@pytest.mark.parametrize("offset, expected", [(60, False), (-1, True), (-60, False)])
def test_ws_ltp_requires_nonfuture_fresh_broker_time(encoding, offset, expected):
    mdm = MarketDataManager(broker=None, websocket=None)
    stamp = datetime.now(timezone.utc) + timedelta(seconds=offset)
    encoded = {
        "datetime": stamp,
        "iso": stamp.isoformat(),
        "seconds": stamp.timestamp(),
        "milliseconds": stamp.timestamp() * 1000,
    }[encoding]
    mdm._latest_ticks[SYMBOL] = {
        "source": "ws",
        "exchange_timestamp": encoded,
        "timestamp_quality": "exchange",
        "ltp": 100,
    }
    assert mdm.has_fresh_ws_ltp([SYMBOL]) is expected


def test_receipt_time_and_future_mid_cannot_prove_fresh_executable_state():
    mdm = MarketDataManager(broker=None, websocket=None)
    now = datetime.now(timezone.utc)
    future_ms = (now + timedelta(minutes=1)).timestamp() * 1000
    mdm._latest_ticks[SYMBOL] = {
        "source": "ws",
        "timestamp": now,
        "timestamp_source": "received_at",
        "ltp": 100,
    }
    mdm._last_mid[SYMBOL] = (100.0, future_ms)
    mdm._last_quote_ts_ms[SYMBOL] = future_ms
    assert not mdm.has_fresh_ws_ltp([SYMBOL])
    assert mdm.cached_mid(SYMBOL) == (None, None)
    assert mdm.quote_age_ms(SYMBOL) == 1_000_000_000
