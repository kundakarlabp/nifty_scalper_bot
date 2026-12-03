from datetime import datetime, timezone
from time import time
from types import SimpleNamespace

import pytest

from nifty_scalper_bot.data.data_hub import DataHub
from nifty_scalper_bot.data.market_data_manager import MarketDataManager
from nifty_scalper_bot.data.source import DataIntegrityError
from nifty_scalper_bot.data.validator import validate_tick
from nifty_scalper_bot.execution.readiness import evaluate_quote_readiness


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


@pytest.mark.parametrize("bad_buy", [5, {"price": 98.0}, [17, {"price": 98.0}]])
def test_malformed_best_level_does_not_discard_ltp_or_prove_depth(
    bad_buy: object,
) -> None:
    symbol = "NFO:NIFTY26D0825650CE"
    manager = MarketDataManager()
    raw = {"ltp": 100.0, "depth": {"buy": bad_buy, "sell": [{"price": 102.0}]}}

    fields = manager._extract_depth_quote_fields(raw)
    assert fields["bid"] is None
    assert fields["ask"] == 102.0
    assert not fields["depth_available"]
    assert not fields["tradable_quote"]
    assert raw["depth"]["buy"] is bad_buy

    readiness = evaluate_quote_readiness(symbol, raw, require_fresh=False)
    assert readiness.ltp_ready
    assert not readiness.depth_available
    assert readiness.reason == "bid_ask_missing"


def test_valid_best_levels_still_prove_bid_ask() -> None:
    symbol = "NFO:NIFTY26D0825650CE"
    raw = {
        "ltp": 100.0,
        "depth": {"buy": [{"price": 98.0}], "sell": [{"price": 102.0}]},
    }
    readiness = evaluate_quote_readiness(symbol, raw, require_fresh=False)
    assert readiness.tradable_quote_ready
    assert readiness.depth_available
    assert readiness.bid == 98.0 and readiness.ask == 102.0


def test_suspended_context_does_not_bypass_cached_ltp_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = MarketDataManager()
    symbol = "NFO:NIFTY30DECFUT"
    monkeypatch.setattr(manager, "is_context_symbol_suspended", lambda _: True)
    manager._latest_ticks[symbol] = {"ltp": 100.0, "source": "rest_poll"}
    manager._last_tick_time[symbol] = time() - 120.0

    assert manager.get_cached_ltp(symbol) == 100.0
    assert manager.get_cached_ltp(symbol, max_age_seconds=10.0) is None
    assert manager.get_cached_ltp(symbol, require_ws=True) is None

    manager._latest_ticks[symbol]["source"] = "ws"
    manager._last_tick_time[symbol] = time()
    guarded_ltp = manager.get_cached_ltp(symbol, max_age_seconds=10.0, require_ws=True)
    assert guarded_ltp == 100.0


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        ({"timestamp_ms": 1_800_000_010_000}, "future_timestamp"),
        ({"timestamp": "not-a-timestamp"}, "timestamp_quality_unusable"),
        ({"timestamp_ms": float("inf")}, "timestamp_quality_unusable"),
        ({"timestamp_ms": 123}, "timestamp_quality_unusable"),
        ({"received_at": 1_800_000_000.0}, "timestamp_quality_unusable"),
    ],
)
def test_datahub_does_not_turn_bad_time_into_freshness(
    snapshot: dict[str, object], reason: str
) -> None:
    symbol = "NSE:NIFTY"
    quote = {"ltp": 100.0, "source": "ws", **snapshot}
    hub = DataHub(SimpleNamespace(get_latest_tick=lambda _: quote), clock=lambda: 1.8e9)
    try:
        fresh, details = hub.is_fresh(symbol)
        assert not fresh
        assert details["reason"] == reason
        assert hub.get_cached_ltp(symbol, max_age_seconds=10.0) is None
        observed = hub.get_quote(symbol, allow_pull=False)
        assert observed is not None
        assert observed.get("quote_identity_timestamp_rejected") is True
        assert "quote_age_ms" not in observed
    finally:
        hub.close()


def test_datahub_uses_the_configured_clock_for_valid_quote_age() -> None:
    symbol = "NSE:NIFTY"
    quote = {"ltp": 100.0, "source": "ws", "timestamp_ms": 1_799_999_999_900}
    hub = DataHub(SimpleNamespace(get_latest_tick=lambda _: quote), clock=lambda: 1.8e9)
    try:
        assert hub.is_fresh(symbol)[0]
        assert hub.get_cached_ltp(symbol, max_age_seconds=0.5) == 100.0
        assert hub.get_cached_ltp(symbol, max_age_seconds=0.05) is None
    finally:
        hub.close()
