from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import nifty_scalper_bot.data.data_hub as data_hub_module
from nifty_scalper_bot.data.data_hub import DataHub
from nifty_scalper_bot.data.market_data_manager import MarketDataManager


class DummyBroker:
    pass


def _unexpired_option_symbol(strike: int = 25000, side: str = "CE") -> str:
    """Build an NFO option symbol with an expiry that is always in the future.

    A previously hardcoded "NIFTY26AUG25000CE" fixture expired mid-run once
    the calendar passed 28-Aug-2026, silently disabling the IV-derivation
    path this test exercises (``_parse_option_symbol`` -> ``ttm_years <= 0``
    -> early return). Deriving the month/year from "now" keeps the contract
    perpetually unexpired.
    """
    expiry = datetime.now(timezone.utc) + timedelta(days=45)
    return f"NFO:NIFTY{expiry:%y%b}{strike}{side}".upper()


class _OptionMetadataResolver:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self._rows = rows

    def lookup(self, symbol: str) -> dict[str, Any] | None:
        row = self._rows.get(symbol)
        return dict(row) if row is not None else None


def _option_row(symbol: str, expiry: str, strike: float, side: str) -> dict[str, Any]:
    return {
        "tradingsymbol": symbol.split(":", 1)[-1],
        "name": "NIFTY",
        "expiry": expiry,
        "strike": strike,
        "instrument_type": side,
    }


def test_sync_callback_none_no_error() -> None:
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    seen: list[dict[str, Any]] = []

    def callback(tick: dict[str, Any]) -> None:
        seen.append(tick)
        return None

    mdm.subscribe("NSE:NIFTY", callback)
    mdm._emit_tick(
        "NSE:NIFTY", {"symbol": "NSE:NIFTY", "ltp": 10.0}, source="ws"
    )  # noqa: SLF001
    assert len(seen) == 1


def test_sync_callback_custom_awaitable_no_type_error() -> None:
    mdm = MarketDataManager(DummyBroker(), websocket=None)

    class CustomAwaitable:
        def __await__(self):
            if False:
                yield None
            return None

    def callback(_tick: dict[str, Any]) -> CustomAwaitable:
        return CustomAwaitable()

    mdm.subscribe("NSE:NIFTY", callback)
    mdm._emit_tick(
        "NSE:NIFTY", {"symbol": "NSE:NIFTY", "ltp": 10.0}, source="ws"
    )  # noqa: SLF001


def test_async_callback_scheduled_on_main_loop() -> None:
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    ran = {"ok": False}

    async def callback(_tick: dict[str, Any]) -> None:
        ran["ok"] = True

    async def runner() -> None:
        mdm.set_event_loop(asyncio.get_running_loop())
        mdm.subscribe("NSE:NIFTY", callback)
        mdm._emit_tick(
            "NSE:NIFTY", {"symbol": "NSE:NIFTY", "ltp": 11.0}, source="ws"
        )  # noqa: SLF001
        await asyncio.sleep(0.01)

    asyncio.run(runner())
    assert ran["ok"] is True


def test_datahub_ingest_tick_sync_returns_none() -> None:
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    hub = DataHub(mdm)
    result = hub.ingest_tick_sync({"symbol": "NSE:NIFTY", "ltp": 1.0})
    assert result is None


def test_tick_ingestion_defers_missing_option_analytics(monkeypatch) -> None:
    symbol = _unexpired_option_symbol()
    expiry = datetime.now(timezone.utc) + timedelta(days=45)
    resolver = _OptionMetadataResolver(
        {symbol: _option_row(symbol, expiry.date().isoformat(), 25_000.0, "CE")}
    )
    hub = DataHub(MarketDataManager(DummyBroker(), websocket=None), resolver)
    calls: list[float] = []
    monkeypatch.setattr(hub, "get_latest_price", lambda _symbol: 25_000.0)
    monkeypatch.setattr(
        data_hub_module,
        "implied_volatility",
        lambda **_kwargs: calls.append(1.0) or 0.2,
    )
    monkeypatch.setattr(
        data_hub_module,
        "black_scholes_greeks",
        lambda **_kwargs: {"delta": 0.5},
    )

    hub.ingest_tick_sync(
        {
            "symbol": symbol,
            "instrument_token": 123,
            "ltp": 100.0,
            "source": "ws",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    assert calls == []
    monkeypatch.setattr(hub, "get_quote", lambda _symbol: hub._quotes[symbol])
    assert hub.get_iv(symbol) == 0.2
    assert calls == [1.0]
    assert hub.get_greeks(symbol) == {"delta": 0.5}


def test_tick_ingestion_still_caches_broker_option_metrics(monkeypatch) -> None:
    hub = DataHub(MarketDataManager(DummyBroker(), websocket=None))
    symbol = "NFO:NIFTY26AUG25000CE"
    monkeypatch.setattr(
        data_hub_module,
        "implied_volatility",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must not derive")),
    )

    hub.ingest_tick_sync(
        {
            "symbol": symbol,
            "instrument_token": 123,
            "ltp": 100.0,
            "iv": 0.25,
            "greeks": {"delta": 0.6},
            "oi": 12_345,
            "source": "ws",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )

    assert hub.get_iv(symbol) == 0.25
    assert hub.get_greeks(symbol) == {"delta": 0.6}
    assert hub.get_oi(symbol) == 12_345


def test_datahub_repairs_stale_mdm_delegate_subscription() -> None:
    """Stale DataHub bookkeeping must not sever the live MDM -> DataHub bridge."""
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    hub = DataHub(mdm)
    symbol = "NFO:NIFTY26AUG25000CE"
    token = 123
    mdm.register_symbol(symbol, token)

    # Reproduce production drift: DataHub remembers a delegate subscription,
    # while the actual MDM callback set no longer contains DataHub.ingest_tick_sync.
    hub._mdm_subscribed_symbols.add(symbol)
    assert hub.ingest_tick_sync not in mdm._subscribers[mdm._canonical_symbol(symbol)]

    seen: list[dict[str, Any]] = []

    def runner_callback(tick: dict[str, Any]) -> None:
        seen.append(tick)

    hub.subscribe_ticks(symbol, runner_callback, token=token, force_live=True)

    assert hub.ingest_tick_sync in mdm._subscribers[mdm._canonical_symbol(symbol)]
    mdm._emit_tick(
        symbol,
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": 101.0,
            "bid": 100.9,
            "ask": 101.1,
        },
        source="ws",
    )
    assert seen
    assert seen[-1]["ltp"] == 101.0


def test_ws_tick_still_reaches_subscribers_when_cache_rejects_older_event() -> None:
    """Live WS ticks must reach DataHub even if MDM cache kept a newer timestamp.

    Startup replay can leave _latest_ticks with a wall-clock/synthetic event
    time ahead of subsequent exchange timestamps. Readiness still looks fresh
    via _last_valid_live_tick_mono, but the old `_store_tick` reject returned
    before subscriber fanout — the replay-vs-live divergence.
    """
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    symbol = "NFO:NIFTY26AUG25000CE"
    token = 123
    mdm.register_symbol(symbol, token)
    mdm._selected_ce_symbol = symbol
    seen: list[dict[str, Any]] = []

    def callback(tick: dict[str, Any]) -> None:
        seen.append(tick)

    mdm.subscribe(symbol, callback)
    future = datetime.now(timezone.utc).timestamp() + 60.0
    mdm._latest_ticks[mdm._canonical_symbol(symbol)] = {
        "symbol": symbol,
        "instrument_token": token,
        "ltp": 100.0,
        "timestamp": future,
        "exchange_timestamp": future,
        "source": "ws",
        "depth": {"buy": [{"price": 99.9}], "sell": [{"price": 100.1}]},
        "bid": 99.9,
        "ask": 100.1,
    }
    exchange_ts = datetime.now(timezone.utc).timestamp()
    mdm._emit_tick(
        symbol,
        {
            "symbol": symbol,
            "instrument_token": token,
            "ltp": 101.5,
            "bid": 101.4,
            "ask": 101.6,
            "timestamp": exchange_ts,
            "exchange_timestamp": exchange_ts,
            "source": "ws",
            "depth": {"buy": [{"price": 101.4}], "sell": [{"price": 101.6}]},
        },
        source="ws",
    )
    assert (
        seen
    ), "current-generation WS tick must fan out even if cache write is rejected"
    assert seen[-1]["ltp"] == 101.5
    assert mdm._mdm_selected_tick_count >= 1


def test_depth_refresh_reasserts_full_mode_without_rest_when_ws_recovery_dispatches(
    monkeypatch,
) -> None:
    symbol = "NFO:NIFTY26SEP23100CE"
    token = 123
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    mdm.register_symbol(symbol, token)
    mode_calls: list[list[int]] = []
    scheduled: list[str] = []
    mdm._ws = type(
        "_Ws",
        (),
        {
            "reassert_full_mode": lambda _self, tokens: (
                mode_calls.append(list(tokens)) or True
            )
        },
    )()
    monkeypatch.setattr(mdm, "_schedule_rest_refresh", scheduled.append)

    assert mdm.request_depth_refresh(symbol, reason="bracket_depth_stale") is True

    assert mode_calls == [[token]]
    assert scheduled == []


def test_depth_refresh_uses_rest_only_when_ws_full_reassertion_cannot_dispatch(
    monkeypatch,
) -> None:
    symbol = "NFO:NIFTY26SEP23100CE"
    token = 123
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    mdm.register_symbol(symbol, token)
    scheduled: list[str] = []
    mdm._ws = type(
        "_Ws",
        (),
        {"reassert_full_mode": lambda _self, _tokens: False},
    )()
    monkeypatch.setattr(mdm, "_schedule_rest_refresh", scheduled.append)

    assert mdm.request_depth_refresh(symbol, reason="bracket_depth_stale") is True

    assert scheduled == [symbol]


def test_same_timestamp_ws_full_depth_change_reaches_subscribers() -> None:
    symbol = "NFO:NIFTY26SEP23100CE"
    token = 123
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    mdm.register_symbol(symbol, token)
    seen: list[dict[str, Any]] = []

    def callback(tick: dict[str, Any]) -> None:
        seen.append(tick)

    mdm.subscribe(symbol, callback)
    exchange_timestamp = datetime.now(timezone.utc)
    base_tick = {
        "instrument_token": token,
        "last_price": 100.0,
        "volume_traded_today": 1_000,
        "exchange_timestamp": exchange_timestamp,
        "timestamp": exchange_timestamp,
        "depth": {
            "buy": [{"price": 99.90, "quantity": 65}],
            "sell": [{"price": 100.10, "quantity": 65}],
        },
    }
    mdm._process_queued_tick(dict(base_tick))

    changed_depth = {
        **base_tick,
        "depth": {
            "buy": [{"price": 99.95, "quantity": 130}],
            "sell": [{"price": 100.05, "quantity": 195}],
        },
    }
    mdm._process_queued_tick(changed_depth)

    assert len(seen) == 2
    assert seen[-1]["bid"] == 99.95
    assert seen[-1]["ask"] == 100.05
    assert seen[-1]["depth"]["buy"][0]["quantity"] == 130
    assert seen[-1]["depth"]["sell"][0]["quantity"] == 195


def test_same_timestamp_ws_open_interest_change_reaches_subscribers() -> None:
    symbol = "NFO:NIFTY26SEP23100CE"
    token = 123
    mdm = MarketDataManager(DummyBroker(), websocket=None)
    mdm.register_symbol(symbol, token)
    seen: list[dict[str, Any]] = []
    mdm.subscribe(symbol, seen.append)
    tick = {
        "instrument_token": token,
        "last_price": 100.0,
        "volume_traded": 1_000,
        "exchange_timestamp": datetime.now(timezone.utc),
        "depth": {
            "buy": [{"price": 99.9, "quantity": 65}],
            "sell": [{"price": 100.1, "quantity": 65}],
        },
        "oi": 10_000,
    }

    mdm._process_queued_tick(tick)
    mdm._process_queued_tick({**tick, "oi": 10_065})
    mdm._process_queued_tick({**tick, "oi": 10_065})

    assert [item["oi"] for item in seen] == [10_000, 10_065]
    assert [item["volume_delta"] for item in seen] == [0, 0]
    quote = mdm.get_quote(symbol)
    assert quote is not None and quote["oi"] == 10_065


def test_option_parser_uses_broker_expiry_for_weekly_and_monthly_symbols() -> None:
    weekly = "NFO:NIFTY26O0622700CE"
    monthly = "NFO:NIFTY26OCT22700PE"
    resolver = _OptionMetadataResolver(
        {
            weekly: _option_row(weekly, "2026-10-06", 22_700.0, "CE"),
            monthly: _option_row(monthly, "2026-10-27", 22_700.0, "PE"),
        }
    )
    hub = DataHub(MarketDataManager(DummyBroker(), websocket=None), resolver)

    weekly_parsed = hub._parse_option_symbol(weekly)
    monthly_parsed = hub._parse_option_symbol(monthly)

    assert weekly_parsed is not None
    assert weekly_parsed[1].isoformat() == "2026-10-06T15:30:00+05:30"
    assert weekly_parsed[2:] == (22_700.0, True)
    assert monthly_parsed is not None
    assert monthly_parsed[1].isoformat() == "2026-10-27T15:30:00+05:30"
    assert monthly_parsed[2:] == (22_700.0, False)


def test_option_parser_does_not_invent_expiry_without_metadata() -> None:
    hub = DataHub(MarketDataManager(DummyBroker(), websocket=None))
    assert hub._parse_option_symbol("NFO:NIFTY26OCT22700CE") is None
    assert hub._parse_option_symbol("NFO:NIFTY26O0622700CE") is None


def test_option_parser_accepts_canonical_resolver_wrapper() -> None:
    symbol = "NFO:NIFTY26O0622700CE"
    manager = _OptionMetadataResolver(
        {symbol: _option_row(symbol, "2026-10-06", 22_700.0, "CE")}
    )
    wrapper = type("_ResolverWrapper", (), {"_instrument_manager": manager})()
    hub = DataHub(MarketDataManager(DummyBroker(), websocket=None), wrapper)

    parsed = hub._parse_option_symbol(symbol)

    assert parsed is not None
    assert parsed[1].isoformat() == "2026-10-06T15:30:00+05:30"
