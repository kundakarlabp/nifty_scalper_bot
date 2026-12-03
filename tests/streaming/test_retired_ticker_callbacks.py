"""Regression coverage for callbacks left behind by retired KiteTicker sessions."""

from unittest.mock import Mock

import pytest

from nifty_scalper_bot.streaming.websocket_manager import WebSocketManager


@pytest.mark.parametrize("retirement", ["stopping", "detached", "replaced"])
@pytest.mark.parametrize("callback", ["connect", "ticks", "pong"])
def test_retired_ticker_cannot_reopen_market_data(retirement, callback):
    ticker = Mock()
    manager = WebSocketManager("test-key", "test-session", tokens=[100])
    manager._ticker = ticker
    mdm = Mock()
    manager._market_data_manager = mdm
    if retirement == "stopping":
        manager.stop()
    elif retirement == "detached":
        manager._ticker = None
    else:
        manager._ticker = Mock()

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


def test_market_data_dispatch_cannot_restore_transport_after_stop():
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


def test_current_ticker_still_delivers_market_data():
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
