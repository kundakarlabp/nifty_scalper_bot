from datetime import datetime, timezone

import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager
from nifty_scalper_bot.data.source import DataIntegrityError
from nifty_scalper_bot.data.validator import validate_tick


def test_duplicate_tick_is_dropped() -> None:
    manager = MarketDataManager()
    tick = {"timestamp": 100.0, "ltp": 200.0}
    assert manager._is_duplicate("NSE:NIFTY", tick) is False
    assert manager._is_duplicate("NSE:NIFTY", tick) is True


@pytest.mark.parametrize("bad_price", [float("inf"), float("nan")])
def test_nonfinite_websocket_price_leaves_candle_and_quote_unmodified(
    bad_price: float,
) -> None:
    symbol = "NFO:NIFTY26D0825650CE"
    manager = MarketDataManager()
    manager.register_symbol(symbol, 123)
    received: list[dict[str, object]] = []
    manager.subscribe(symbol, received.append)
    tick = {
        "instrument_token": 123,
        "exchange_timestamp": datetime(2026, 12, 2, 4, 0, 1, tzinfo=timezone.utc),
        "last_price": bad_price,
    }
    manager._process_queued_tick(tick)
    assert manager.get_quote(symbol) is None
    assert manager.get_candle_engine(symbol).current_candle is None

    manager._process_queued_tick({**tick, "last_price": 100.0})
    quote = manager.get_quote(symbol)
    candle = manager.get_candle_engine(symbol).current_candle
    assert quote is not None and quote["ltp"] == 100.0
    assert candle is not None and candle["high"] == 100.0


@pytest.mark.parametrize("bad_price", [float("inf"), float("nan"), "unusable"])
def test_strict_tick_validator_refuses_invalid_prices(bad_price: float | str) -> None:
    with pytest.raises(DataIntegrityError, match="Invalid price"):
        validate_tick(
            {
                "symbol": "NSE:NIFTY",
                "timestamp": datetime(2026, 12, 2, 4, 0, 1, tzinfo=timezone.utc),
                "ltp": bad_price,
            }
        )
