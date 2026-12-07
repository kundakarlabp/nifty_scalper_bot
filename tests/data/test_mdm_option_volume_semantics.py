from __future__ import annotations

from datetime import datetime, timezone

import pytest

from nifty_scalper_bot.data.market_data_manager import MarketDataManager


def _mdm() -> MarketDataManager:
    mdm = MarketDataManager(kite=None)
    sym = "NFO:NIFTY26JUN24000CE"
    mdm._symbol_by_token[1] = sym
    mdm._symbol_to_token[sym] = 1
    mdm._token_by_symbol[sym] = 1
    mdm._desired_tokens.add(1)
    return mdm


def _raw(cumulative: int | float | str, *, token: int = 1, ts: int = 1) -> dict:
    return {
        "symbol": "NFO:NIFTY26JUN24000CE",
        "instrument_token": token,
        "volume_traded_today": cumulative,
        "last_price": 100,
        "timestamp": datetime(2026, 1, 1, 9, 15, ts, tzinfo=timezone.utc),
    }


def test_option_volume_baseline_normal_delta_generation_reset_and_duplicate() -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    first = mdm._normalise_tick_volume_delta(symbol, _raw(1_000))
    second = mdm._normalise_tick_volume_delta(symbol, _raw(1_025, ts=2))
    duplicate = mdm._normalise_tick_volume_delta(symbol, _raw(1_025, ts=3))
    mdm._subscription_generation += 1
    mdm._symbol_subscription_generation[symbol] = mdm._subscription_generation
    reset = mdm._normalise_tick_volume_delta(symbol, _raw(5_000, ts=4))

    assert first["volume_transition"]["state"] == "baseline_initialized"
    assert first["volume_delta"] == 0
    assert second["volume_transition"]["state"] == "accepted"
    assert second["effective_volume_delta"] == 25
    assert duplicate["volume_transition"]["state"] == "duplicate"
    assert duplicate["volume_delta"] == 0
    assert reset["volume_transition"]["state"] == "baseline_initialized"
    assert reset["volume_delta"] == 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), "nan"])
def test_nonfinite_cumulative_volume_does_not_poison_baseline(
    invalid: float | str,
) -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._normalise_tick_volume_delta(symbol, _raw(1_000, ts=1))
    malformed = mdm._normalise_tick_volume_delta(symbol, _raw(invalid, ts=2))
    after = mdm._normalise_tick_volume_delta(symbol, _raw(1_025, ts=3))

    assert malformed["volume_transition"]["state"] == "invalid"
    assert malformed["volume_delta_untrusted"] is True
    assert malformed["volume_delta"] == 0
    assert after["volume_transition"]["state"] == "accepted"
    assert after["volume_delta"] == 25


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), "nan"])
def test_nonfinite_first_volume_does_not_initialize_baseline(
    invalid: float | str,
) -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    malformed = mdm._normalise_tick_volume_delta(symbol, _raw(invalid, ts=1))
    first = mdm._normalise_tick_volume_delta(symbol, _raw(1_000, ts=2))
    after = mdm._normalise_tick_volume_delta(symbol, _raw(1_025, ts=3))

    assert malformed["volume_transition"]["state"] == "invalid"
    assert malformed["volume_delta_untrusted"] is True
    assert first["volume_transition"]["state"] == "baseline_initialized"
    assert first["volume_delta"] == 0
    assert after["volume_delta"] == 25


def test_option_volume_rollback_and_large_monotonic_delta_preserve_integrity() -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._normalise_tick_volume_delta(symbol, _raw(1_000))
    rollback = mdm._normalise_tick_volume_delta(symbol, _raw(900, ts=2))
    large = mdm._normalise_tick_volume_delta(symbol, _raw(2_000_000, ts=3))
    after = mdm._normalise_tick_volume_delta(symbol, _raw(2_000_050, ts=4))

    assert rollback["volume_transition"]["state"] == "counter_rollback"
    assert rollback["volume_delta"] == 0
    assert rollback["volume_delta_untrusted"] is True
    assert large["volume_transition"]["state"] == "accepted"
    assert large["volume_delta_untrusted"] is False
    assert large["volume"] == 1_999_000
    assert large["volume_cumulative"] == 2_000_000
    assert after["volume_delta"] == 50
    assert after["volume"] == 50


def test_legacy_absolute_volume_threshold_cannot_quarantine_ordered_delta(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OPTION_MAX_REASONABLE_TICK_VOLUME_DELTA", "1")
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._normalise_tick_volume_delta(symbol, _raw(1_000))

    large = mdm._normalise_tick_volume_delta(symbol, _raw(2_000_000, ts=2))
    next_tick = mdm._normalise_tick_volume_delta(symbol, _raw(2_000_025, ts=3))

    assert large["volume_transition"]["state"] == "accepted"
    assert large["volume"] == 1_999_000
    assert large["volume_delta_untrusted"] is False
    assert next_tick["volume_transition"]["state"] == "accepted"
    assert next_tick["volume"] == 25


def test_raw_cumulative_never_becomes_completed_candle_volume() -> None:
    mdm = _mdm()
    processed = [
        mdm._normalise_tick_volume_delta("NFO:NIFTY26JUN24000CE", _raw(748_735_130)),
        mdm._normalise_tick_volume_delta(
            "NFO:NIFTY26JUN24000CE", _raw(748_735_155, ts=2)
        ),
    ]
    assert processed[0]["volume"] == 0
    assert processed[1]["volume"] == 25
    assert processed[1]["volume_cumulative"] == 748_735_155
    assert processed[1]["volume"] != processed[1]["volume_cumulative"]


def test_option_volume_out_of_order_tick_does_not_reset_baseline() -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._normalise_tick_volume_delta(symbol, _raw(1_000, ts=10))

    late = mdm._normalise_tick_volume_delta(symbol, _raw(900, ts=5))
    after = mdm._normalise_tick_volume_delta(symbol, _raw(1_020, ts=11))

    assert late["volume_transition"]["state"] == "out_of_order"
    assert late["volume_delta"] == 0
    assert late["volume_delta_untrusted"] is True
    assert after["volume_transition"]["state"] == "accepted"
    assert after["volume_delta"] == 20


@pytest.mark.parametrize("ordering_key", ["timestamp", "sequence"])
def test_duplicate_volume_advances_ordering_watermark(ordering_key: str) -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"

    def tick(cumulative: int, order: int) -> dict:
        raw = _raw(cumulative, ts=order)
        if ordering_key == "sequence":
            raw.pop("timestamp")
            raw["sequence"] = order
        return mdm._normalise_tick_volume_delta(symbol, raw)

    tick(1_000, 1)
    duplicate = tick(1_000, 3)
    late = tick(1_100, 2)
    after = tick(1_025, 4)

    assert duplicate["volume_transition"]["state"] == "duplicate"
    assert duplicate["volume_delta"] == 0
    assert late["volume_transition"]["state"] == "out_of_order"
    assert late["volume_delta"] == 0
    assert late["volume_delta_untrusted"] is True
    assert after["volume_transition"]["state"] == "accepted"
    assert after["volume_delta"] == 25


def test_counter_reset_requires_explicit_or_session_evidence() -> None:
    mdm = _mdm()
    symbol = "NFO:NIFTY26JUN24000CE"
    mdm._normalise_tick_volume_delta(symbol, _raw(10_000, ts=1))

    rollback = mdm._normalise_tick_volume_delta(symbol, _raw(100, ts=2))
    after_rollback = mdm._normalise_tick_volume_delta(symbol, _raw(10_025, ts=3))
    explicit_reset_raw = _raw(50, ts=4)
    explicit_reset_raw["counter_reset"] = True
    reset = mdm._normalise_tick_volume_delta(symbol, explicit_reset_raw)
    after_reset = mdm._normalise_tick_volume_delta(symbol, _raw(75, ts=5))

    assert rollback["volume_transition"]["state"] == "counter_rollback"
    assert rollback["volume_delta"] == 0
    assert after_rollback["volume_delta"] == 25
    assert reset["volume_transition"]["state"] == "counter_reset"
    assert reset["volume_delta"] == 0
    assert after_reset["volume_delta"] == 25


# ============ REST / pull transport volume contract ============
# Zerodha REST /quote returns `volume` / `volume_traded_today` as volume traded
# TODAY -- cumulative, not per-interval. _normalize_tick() previously mapped it
# straight to `volume` with no volume_cumulative / volume_delta /
# volume_delta_untrusted, so a cached REST quote reaching the runner looked
# like explicit interval volume (RUNNER_OPTION_VOLUME_CLAMPED volume=28574260).

_SYM = "NFO:NIFTY26JUN24000CE"


def test_normalize_tick_preserves_explicit_live_tick_direction() -> None:
    mdm = _mdm()
    out = mdm._normalize_tick(
        _SYM,
        {
            "last_price": 116.0,
            "bid": 115.95,
            "ask": 116.05,
            "depth": {
                "buy": [{"price": 115.95, "quantity": 1800}],
                "sell": [{"price": 116.05, "quantity": 500}],
            },
            "tick_direction": "up",
            "instrument_token": 1,
            "source": "websocket",
        },
    )

    assert out is not None
    assert out["tick_direction"] == "UP"
    assert out["tick_direction_source"] == "market_tick"

    live = mdm.normalize_live_tick(out, source="ws")
    assert live is not None
    assert live["tick_direction"] == "UP"
    assert live["tick_direction_source"] == "market_tick"


def test_rest_cumulative_volume_is_not_published_as_interval_volume() -> None:
    """A REST quote must be labelled cumulative, never interval."""
    mdm = _mdm()
    out = mdm._normalize_tick(
        _SYM,
        {"last_price": 45.0, "volume_traded_today": 28_574_260,
         "instrument_token": 1, "source": "rest"},
    )
    assert out is not None
    assert out.get("volume_cumulative") == 28_574_260.0
    # First observation establishes the baseline: delta 0, never the daily total.
    assert out.get("volume_delta") == 0.0
    assert out["volume_transition"]["state"] == "baseline_initialized"
    assert out.get("volume") != 28_574_260.0


def test_untagged_rest_volume_key_is_also_treated_as_cumulative() -> None:
    """Zerodha's `volume` on this transport is the daily total, not interval."""
    mdm = _mdm()
    raw = mdm._prepare_rest_tick(
        {"last_price": 45.0, "volume": 28_574_260, "instrument_token": 1},
        source="rest",
    )
    out = mdm._normalize_tick(_SYM, raw)
    assert out is not None
    assert out.get("volume_cumulative") == 28_574_260.0
    assert out.get("volume_delta") == 0.0
    assert out["volume_transition"]["state"] == "baseline_initialized"


def test_explicit_interval_delta_is_not_relabelled_as_cumulative() -> None:
    """REGRESSION TEST 1: a genuine interval delta must pass through intact."""
    mdm = _mdm()
    out = mdm._normalize_tick(
        _SYM,
        {
            "last_price": 45.0,
            "volume_delta": 1_250.0,
            "volume_cumulative": 28_574_260,
            "source": "ws",
        },
    )
    assert out is not None
    assert out.get("volume_delta") == 1_250.0
    assert out.get("volume") == 1_250.0
    # Cumulative is retained separately, not conflated with the delta.
    assert out.get("volume_cumulative") == 28_574_260.0
    assert out.get("volume_delta_untrusted") is not True


def test_effective_volume_delta_only_remains_interval_volume() -> None:
    """Compatibility: effective-only interval input must not become cumulative."""
    mdm = _mdm()
    prepared = mdm._prepare_rest_tick(
        {
            "last_price": 45.0,
            "volume": 28_574_260,
            "effective_volume_delta": 65.0,
            "instrument_token": 1,
        },
        source="rest",
    )
    out = mdm._normalize_tick(_SYM, prepared)

    assert out is not None
    assert out["volume"] == 65.0
    assert out["volume_delta"] == 65.0
    assert out["effective_volume_delta"] == 65.0
    assert out.get("volume_cumulative") != 28_574_260.0


def test_public_rest_ingress_publishes_incremental_delta() -> None:
    """REST ingress must preserve its derived delta through queue and storage."""
    mdm = _mdm()
    mdm._is_duplicate = lambda *_args, **_kwargs: False  # type: ignore[method-assign]

    def process_immediately(tick: dict) -> None:
        mdm._process_queued_tick(tick)

    mdm._enqueue_tick_threadsafe = process_immediately  # type: ignore[method-assign]

    mdm.ingest_rest_quote(
        _SYM,
        {
            "last_price": 45.0,
            "volume": 28_574_260,
            "instrument_token": 1,
            "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
        },
    )
    first = mdm.get_latest_tick(_SYM)

    mdm.ingest_rest_quote(
        _SYM,
        {
            "last_price": 45.2,
            "volume": 28_574_325,
            "instrument_token": 1,
            "timestamp": datetime(2026, 1, 1, 9, 15, 2, tzinfo=timezone.utc),
        },
    )
    second = mdm.get_latest_tick(_SYM)

    assert first is not None
    assert first["volume_delta"] == 0.0
    assert second is not None
    assert second["volume"] == 65.0
    assert second["volume_delta"] == 65.0
    assert second["volume_cumulative"] == 28_574_325.0


def _rest(mdm: MarketDataManager, cumulative: int) -> dict:
    """Drive the real REST ingress -> normalize path."""
    raw = mdm._prepare_rest_tick(
        {"last_price": 45.0, "volume": cumulative, "instrument_token": 1},
        source="rest",
    )
    return mdm._normalize_tick(_SYM, raw) or {}


def test_rest_cumulative_produces_real_incremental_delta() -> None:
    """END-TO-END: first REST observation 0, next a true incremental delta.

    Publishing volume_cumulative alone is NOT enough: that key is diagnostic
    only and _normalise_tick_volume_delta() never consumes it, so the baseline
    would never advance and every REST tick would publish delta 0.
    """
    mdm = _mdm()

    first = _rest(mdm, 28_574_260)
    assert first["volume_delta"] == 0.0
    assert first["volume_transition"]["state"] == "baseline_initialized"
    assert first["volume_cumulative"] == 28_574_260.0

    second = _rest(mdm, 28_574_325)
    assert second["volume_delta"] == 65.0
    assert second["effective_volume_delta"] == 65.0
    assert second["volume_transition"]["state"] == "accepted"
    assert second["volume_cumulative"] == 28_574_325.0
    # REST must not remain permanently untrusted once a baseline exists.
    assert second.get("volume_delta_untrusted") is not True


def test_ws_rest_ws_transition_shares_one_baseline() -> None:
    """WS -> REST fallback -> WS must share ONE baseline, no double counting."""
    mdm = _mdm()

    ws1 = mdm._normalize_tick(
        _SYM, {"last_price": 45.0, "volume_traded_today": 28_574_000,
               "instrument_token": 1, "source": "ws"}
    ) or {}
    assert ws1["volume_delta"] == 0.0            # initial baseline

    rest = _rest(mdm, 28_574_260)
    assert rest["volume_delta"] == 260.0         # 260 since the WS baseline
    assert rest["volume_transition"]["state"] == "accepted"

    ws2 = mdm._normalize_tick(
        _SYM, {"last_price": 45.2, "volume_traded_today": 28_574_560,
               "instrument_token": 1, "source": "ws"}
    ) or {}
    assert ws2["volume_delta"] == 300.0          # 300 since the REST hop
    assert ws2["volume_transition"]["state"] == "accepted"

    # One shared baseline: increments sum to the total span, no double count.
    assert (
        ws1["volume_delta"] + rest["volume_delta"] + ws2["volume_delta"]
        == 28_574_560 - 28_574_000
    )
    # And no delta was ever the cumulative daily total.
    for tick in (ws1, rest, ws2):
        assert tick["volume_delta"] != tick["volume_cumulative"]


def test_out_of_order_rest_does_not_move_baseline() -> None:
    """A stale REST quote must not corrupt or rewind the baseline."""
    mdm = _mdm()
    _rest(mdm, 28_574_260)
    _rest(mdm, 28_574_325)

    stale = _rest(mdm, 28_574_100)
    assert stale["volume_transition"]["state"] != "accepted"
    assert stale.get("effective_volume_delta") in (0, 0.0, None)

    # Baseline intact: a later legitimate value still measures from 28_574_325.
    resumed = _rest(mdm, 28_574_400)
    assert resumed["volume_delta"] == 75.0


def test_direct_rest_quote_plain_volume_uses_daily_cumulative_baseline() -> None:
    """An unprepared REST quote cannot masquerade as 28m interval trades."""
    mdm = _mdm()
    first = mdm._normalize_tick(
        _SYM, {"last_price": 45.0, "volume": 28_574_260, "source": "rest"}
    )
    second = mdm._normalize_tick(
        _SYM, {"last_price": 45.2, "volume": 28_574_325, "source": "rest"}
    )

    assert first is not None and second is not None
    assert first["volume_delta"] == 0
    assert first["volume_cumulative"] == 28_574_260
    assert second["volume_delta"] == 65
    assert second["volume_cumulative"] == 28_574_325


@pytest.mark.parametrize("explicit_effective", [False, True])
def test_unprepared_rest_queue_cannot_accumulate_daily_volume(
    explicit_effective: bool,
) -> None:
    mdm = _mdm()
    for second, cumulative in ((1, 28_574_260), (2, 28_574_325)):
        tick = {
            "symbol": _SYM,
            "instrument_token": 1,
            "last_price": 45.0,
            "source": "rest",
            "volume": cumulative,
            "timestamp": datetime(2026, 1, 1, 9, 15, second, tzinfo=timezone.utc),
        }
        if explicit_effective:
            tick["effective_volume_delta"] = 0 if second == 1 else 65
        mdm._process_queued_tick(tick)
    candle = mdm.get_candle_engine(_SYM).current_candle
    assert candle is not None
    assert candle["volume"] == 65.0


def test_explicit_zero_cumulative_counter_preserves_reset_evidence() -> None:
    mdm = _mdm()
    mdm._normalise_tick_volume_delta(_SYM, _raw(1_000))
    reset = mdm._normalise_tick_volume_delta(
        _SYM,
        {**_raw(0, ts=2), "volume_traded": 1_000, "counter_reset": True},
    )
    resumed = mdm._normalise_tick_volume_delta(_SYM, _raw(65, ts=3))

    assert reset["volume_transition"]["state"] == "counter_reset"
    assert reset["volume_delta"] == 0.0
    assert reset["volume_cumulative"] == 0.0
    assert resumed["volume_delta"] == 65.0


def test_price_only_tick_never_replays_previous_interval_volume() -> None:
    mdm = _mdm()
    prior = {"volume": 950, "volume_delta": 950}
    price_only = mdm._normalize_tick(
        _SYM, {"last_price": 45.2, "source": "ws"}, previous=prior
    )

    assert price_only is not None
    assert price_only.get("volume", 0) == 0
    assert price_only.get("volume_delta", 0) == 0


# Broker VWAP is quote metadata, not option/futures candle volume and not LTP.
@pytest.mark.parametrize(
    ("field", "price"),
    [
        ("average_price", 24021.25),
        ("average_traded_price", 24022.5),
        ("vwap", 24023.75),
    ],
)
def test_broker_vwap_survives_both_quote_normalizers(field: str, price: float) -> None:
    mdm = _mdm()
    sym = "NFO:NIFTY26JUN24000CE"
    raw = {
        "symbol": sym,
        "last_price": 24050.0,
        field: price,
        "instrument_token": 1,
        "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
        "source": "rest",
    }
    intermediate = mdm._normalize_tick(sym, raw)
    assert intermediate is not None
    assert intermediate["vwap"] == price
    assert intermediate["average_price"] == price
    assert intermediate["vwap_source_field"] == field

    published = mdm.normalize_live_tick(intermediate, source="rest")
    assert published is not None
    assert published["vwap"] == price
    assert published["average_price"] == price
    assert published["vwap_source_field"] == field
    assert published["ltp"] == 24050.0
    assert published["timestamp"] == raw["timestamp"]


def test_broker_websocket_average_traded_price_is_preserved() -> None:
    mdm = _mdm()
    sym = "NFO:NIFTY26JUN24000CE"
    tick = {
        "symbol": sym,
        "instrument_token": 1,
        "last_price": 120.0,
        "average_traded_price": 118.6,
        "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
    }
    published = mdm.normalize_live_tick(tick, source="ws")
    assert published is not None
    assert published["vwap"] == 118.6
    assert published["vwap_source_field"] == "average_traded_price"


@pytest.mark.parametrize(
    "invalid", [0.0, -1.0, float("nan"), float("inf"), "not-a-price"]
)
def test_invalid_broker_average_does_not_derive_vwap_from_ltp(invalid) -> None:
    mdm = _mdm()
    raw = {
        "symbol": "NFO:NIFTY26JUN24000CE",
        "last_price": 120.0,
        "close": 119.0,
        "average_price": invalid,
        "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
    }
    first = mdm._normalize_tick(raw["symbol"], raw)
    second = mdm.normalize_live_tick(raw, source="ws")
    assert first is not None and second is not None
    assert "vwap" not in first
    assert "vwap" not in second
    assert "average_price" not in first
    assert "average_price" not in second


def test_price_only_next_tick_does_not_replay_previous_broker_vwap() -> None:
    mdm = _mdm()
    raw = {
        "symbol": "NFO:NIFTY26JUN24000CE",
        "instrument_token": 1,
        "last_price": 120.0,
        "average_price": 118.0,
        "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
    }
    assert mdm.normalize_live_tick(raw, source="ws")["vwap"] == 118.0
    raw.pop("average_price")
    raw["last_price"] = 121.0
    later = mdm.normalize_live_tick(raw, source="ws")
    assert later is not None
    assert "vwap" not in later


def test_untraded_nifty_spot_quote_does_not_get_vwap() -> None:
    mdm = _mdm()
    raw = {
        "symbol": "NSE:NIFTY",
        "last_price": 24000.0,
        "average_price": 24010.0,
        "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
    }
    a = mdm._normalize_tick("NSE:NIFTY", raw)
    b = mdm.normalize_live_tick(raw)
    assert a is not None and b is not None
    assert "vwap" not in a and "vwap" not in b


def test_rest_quote_ingress_persists_real_broker_average_price() -> None:
    mdm = _mdm()
    mdm._is_duplicate = lambda *_args, **_kwargs: False  # type: ignore[method-assign]
    mdm._enqueue_tick_threadsafe = mdm._process_queued_tick  # type: ignore[method-assign]
    mdm.ingest_rest_quote(
        _SYM,
        {
            "last_price": 120.0,
            "average_price": 117.25,
            "volume": 12000,
            "instrument_token": 1,
            "timestamp": datetime(2026, 1, 1, 9, 15, 1, tzinfo=timezone.utc),
        },
    )
    quote = mdm.get_latest_tick(_SYM)
    assert quote is not None
    assert quote["vwap"] == 117.25
    assert quote["average_price"] == 117.25
    assert quote["vwap_source_field"] == "average_price"
    assert quote["volume_cumulative"] == 12000.0
    assert quote["volume_delta"] == 0


def test_fast_websocket_cache_normalizes_raw_kiteticker_average_price() -> None:
    """The cache is consumed before the queued tick normalization completes."""
    mdm = _mdm()
    mdm._record_ws_arrival_fast(
        symbol=_SYM,
        token=1,
        ltp=105.0,
        raw_tick={
            "instrument_token": 1,
            "last_price": 105.0,
            "average_traded_price": 102.25,
            "volume_traded": 10_000,
            "source": "ws",
            "mode": "full",
        },
    )
    quote = mdm.get_latest_tick(_SYM)
    assert quote is not None
    assert quote["vwap"] == 102.25
    assert quote["average_price"] == 102.25
    assert quote["vwap_source_field"] == "average_traded_price"
    assert quote["volume_traded"] == 10_000


def test_fast_websocket_cache_never_fabricates_zero_or_index_vwap() -> None:
    mdm = _mdm()
    mdm._record_ws_arrival_fast(
        symbol=_SYM,
        token=1,
        ltp=105.0,
        raw_tick={"last_price": 105.0, "average_traded_price": 0.0},
    )
    quote = mdm.get_latest_tick(_SYM)
    assert quote is not None
    assert "vwap" not in quote
    assert "average_price" not in quote

    mdm._record_ws_arrival_fast(
        symbol="NSE:NIFTY",
        token=256265,
        ltp=24120.0,
        raw_tick={"last_price": 24120.0, "average_traded_price": 24115.0},
    )
    spot = mdm.get_latest_tick("NSE:NIFTY")
    assert spot is not None
    assert "vwap" not in spot
    assert "average_price" not in spot
