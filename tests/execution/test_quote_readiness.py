from __future__ import annotations

from nifty_scalper_bot.execution.quote_readiness import (
    evaluate_execution_quote,
    resolve_real_tick_count,
    resolve_tick_age_ms,
)
from nifty_scalper_bot.execution.readiness import (
    evaluate_quote_readiness,
    resolve_quote_bid_ask_spread,
)


def test_missing_age_never_becomes_fresh_in_live_mode():
    result = evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        {"bid": 99.9, "ask": 100.1, "depth_available": True},
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=0.75,
        require_depth=True,
    )
    assert result.allowed is False
    assert result.reason == "tick_age_missing"


def test_tick_age_schema_is_canonical():
    assert resolve_tick_age_ms({"tick_age_ms": 125}) == 125
    assert resolve_tick_age_ms({"tick_age_s": 0.25}) == 250
    assert resolve_tick_age_ms({"quote_age_s": 0.25}) == 250
    assert resolve_tick_age_ms({"quote_age_ms": 125}) == 125
    assert resolve_tick_age_ms({"last_tick_age_s": 0.25}) == 250
    assert resolve_tick_age_ms({"market_data_age_ms": 125}) == 125


def test_quote_age_seconds_allows_live_orderflow_quote():
    result = evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        {
            "bid": 99.9,
            "ask": 100.1,
            "quote_age_s": 0.10,
            "depth_available": True,
            "tradable_quote": True,
        },
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=0.75,
        require_depth=True,
    )
    assert result.allowed is True
    assert result.reason == "ready"
    assert result.tick_age_ms == 100


def test_quote_age_seconds_allows_runtime_quote_readiness():
    result = evaluate_quote_readiness(
        "NFO:NIFTY26JUN24000CE",
        {
            "ltp": 100.0,
            "bid": 99.9,
            "ask": 100.1,
            "quote_age_s": 0.10,
            "depth_available": True,
            "tradable_quote": True,
        },
        require_fresh=True,
        max_age_s=2.5,
        max_spread_pct=0.75,
    )

    assert result.tradable_quote_ready is True
    assert result.reason == "ready"


def test_synthetic_timestamp_quality_blocks_live_quote_readiness():
    payload = {
        "bid": 99.9,
        "ask": 100.1,
        "tick_age_ms": 100,
        "depth_available": True,
        "tradable_quote": True,
        "timestamp_quality": "synthetic",
    }

    result = evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=0.75,
        require_depth=True,
    )
    bid, ask, spread, source = resolve_quote_bid_ask_spread(payload)

    assert result.allowed is False
    assert result.reason == "timestamp_quality_unusable"
    assert (bid, ask, spread, source) == (
        None,
        None,
        None,
        "timestamp_quality_unusable",
    )


def test_fresh_ms_quote_can_prove_one_recent_update():
    ticks, derived = resolve_real_tick_count(
        {"tick_age_ms": 100},
        tick_age_ms=100,
        max_age_ms=2500,
        has_bid_ask=True,
    )
    assert ticks == 1
    assert derived is True


def test_quote_age_seconds_does_not_invent_tick_count():
    ticks, derived = resolve_real_tick_count(
        {"quote_age_s": 0.1},
        tick_age_ms=100,
        max_age_ms=2500,
        has_bid_ask=True,
    )
    assert ticks == 0
    assert derived is False


def test_canonical_quote_age_converts_milliseconds_to_seconds():
    from nifty_scalper_bot.execution.readiness import resolve_quote_age_seconds

    assert resolve_quote_age_seconds({"quote_age_ms": 2500}) == 2.5


def test_canonical_quote_age_keeps_seconds_unchanged():
    from nifty_scalper_bot.execution.readiness import resolve_quote_age_seconds

    assert resolve_quote_age_seconds({"quote_age_s": 2.5}) == 2.5


def test_max_quote_age_seconds_blank_env_uses_legacy_ms(monkeypatch):
    from nifty_scalper_bot.execution.readiness import resolve_max_quote_age_seconds

    monkeypatch.setenv("TEST_MAX_AGE_SECONDS", "   ")
    monkeypatch.setenv("TEST_MAX_AGE_MS", "2500")

    assert (
        resolve_max_quote_age_seconds(
            "TEST_MAX_AGE_SECONDS", "TEST_MAX_AGE_MS", default_seconds=60.0
        )
        == 2.5
    )


def test_max_quote_age_seconds_empty_env_uses_legacy_ms(monkeypatch):
    from nifty_scalper_bot.execution.readiness import resolve_max_quote_age_seconds

    monkeypatch.setenv("TEST_MAX_AGE_SECONDS", "")
    monkeypatch.setenv("TEST_MAX_AGE_MS", "2500")

    assert (
        resolve_max_quote_age_seconds(
            "TEST_MAX_AGE_SECONDS", "TEST_MAX_AGE_MS", default_seconds=60.0
        )
        == 2.5
    )


def test_max_quote_age_seconds_valid_env_takes_precedence(monkeypatch):
    from nifty_scalper_bot.execution.readiness import resolve_max_quote_age_seconds

    monkeypatch.setenv("TEST_MAX_AGE_SECONDS", "5")
    monkeypatch.setenv("TEST_MAX_AGE_MS", "2500")

    assert (
        resolve_max_quote_age_seconds(
            "TEST_MAX_AGE_SECONDS", "TEST_MAX_AGE_MS", default_seconds=60.0
        )
        == 5.0
    )


def test_max_quote_age_seconds_invalid_non_empty_uses_default(monkeypatch):
    from nifty_scalper_bot.execution.readiness import resolve_max_quote_age_seconds

    monkeypatch.setenv("TEST_MAX_AGE_SECONDS", "bad # comment")
    monkeypatch.setenv("TEST_MAX_AGE_MS", "2500")

    assert (
        resolve_max_quote_age_seconds(
            "TEST_MAX_AGE_SECONDS", "TEST_MAX_AGE_MS", default_seconds=60.0
        )
        == 60.0
    )


def test_tick_age_prefers_real_quote_timestamp_over_stale_cached_age(monkeypatch):
    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    age_ms = resolve_tick_age_ms(
        {
            "tick_age_ms": 2_287_265.0,
            "last_tick_ts_ms": 1_799_999_999_500.0,
        }
    )

    assert age_ms == 500.0


def test_future_dated_broker_tick_cannot_prove_fresh_quote(monkeypatch):
    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    payload = {
        "last_tick_ts_ms": 1_800_000_000_500.0,
        "tick_age_ms": 100,
        "bid": 99.9,
        "ask": 100.1,
        "depth_available": True,
        "tradable_quote": True,
    }
    assert resolve_tick_age_ms(payload) is None
    result = evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=0.75,
        require_depth=True,
    )
    assert result.allowed is False
    assert result.reason == "tick_age_missing"


def test_nonfinite_option_bid_ask_cannot_prove_executable_quote():
    quote = {"bid": 99.9, "ask": 100.1, "ltp": 100.0, "tick_age_ms": 100}
    for field in ("bid", "ask"):
        for value in (float("inf"), float("-inf"), float("nan")):
            invalid = {**quote, field: value}
            bid, ask, _spread, _source = resolve_quote_bid_ask_spread(invalid)
            assert bid is None and ask is None
            assert (
                evaluate_quote_readiness(
                    "NFO:NIFTY26JUN24000CE",
                    invalid,
                    require_fresh=True,
                    max_age_s=2.5,
                    max_spread_pct=0.75,
                ).tradable_quote_ready
                is False
            )


def test_flagged_one_sided_depth_cannot_satisfy_full_book_requirement():
    payload = {
        "bid": 99.9,
        "ask": 100.1,
        "quote_age_s": 0.1,
        "depth_available": True,
        "tradable_quote": True,
        "depth": {
            "buy": [{"price": 99.9, "quantity": 65}],
            "sell": [],
        },
    }
    readiness = evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=1.0,
        require_depth=True,
    )
    assert readiness.allowed is False
    assert readiness.reason == "quote_depth_missing"
    assert readiness.depth_available is False


def test_receipt_only_timestamp_and_explicit_hard_veto_block_live_quote():
    payload = {
        "ltp": 100.0,
        "bid": 99.9,
        "ask": 100.1,
        "quote_age_s": 0.1,
        "tradable_quote": True,
        "timestamp_quality": "received_at",
    }
    symbol = "NFO:NIFTY26JUN24000CE"
    rejected = evaluate_execution_quote(
        symbol,
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=1.0,
        require_depth=False,
    )
    assert rejected.allowed is False
    assert rejected.reason == "timestamp_quality_unusable"

    payload["timestamp_quality"] = "exchange"
    payload["hard_readiness_eligible"] = False
    rejected = evaluate_execution_quote(
        symbol,
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=1.0,
        require_depth=False,
    )
    assert rejected.allowed is False
    assert rejected.reason == "quote_not_tradable"


def test_current_bid_ask_spread_overrides_stale_cached_spread_percentage():
    symbol = "NFO:NIFTY26JUN24000CE"
    payload = {
        "ltp": 100.0,
        "bid": 99.0,
        "ask": 101.0,
        "spread_pct": 0.1,
        "tick_age_ms": 100,
        "timestamp_quality": "exchange",
        "tradable_quote": True,
    }
    result = evaluate_execution_quote(
        symbol,
        payload,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=1.0,
        require_depth=False,
    )
    assert result.allowed is False
    assert result.reason == "spread_too_wide"
    assert result.spread_pct == 2.0


def test_runtime_and_execution_share_event_age_authority(monkeypatch):
    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    symbol = "NFO:NIFTY26JUN24000CE"
    quote = {
        "ltp": 100.0,
        "bid": 99.9,
        "ask": 100.1,
        "tradable_quote": True,
        "tick_age_ms": 100,
    }
    for key in ("last_tick_ts_ms", "timestamp_ms"):
        for stamp, allowed in (
            (1_800_000_000_500.0, False),
            (1_799_999_990_000.0, False),
            (1_799_999_999_500.0, True),
        ):
            payload = {**quote, key: stamp}
            runtime = evaluate_quote_readiness(symbol, payload, max_age_s=2.5)
            execution = evaluate_execution_quote(
                symbol,
                payload,
                live_mode=True,
                max_tick_age_ms=2500,
                max_spread_pct=1.0,
                require_depth=False,
            )
            assert runtime.tradable_quote_ready is allowed
            assert execution.allowed is allowed


def test_negative_age_is_not_fresh_market_evidence():
    assert resolve_tick_age_ms({"tick_age_ms": -100}) is None
    assert resolve_tick_age_ms({"quote_age_s": -0.1}) is None


def test_readonly_mapping_keeps_canonical_quote_age(monkeypatch):
    from types import MappingProxyType

    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    quote = MappingProxyType({"last_tick_ts_ms": 1_799_999_999_500.0})
    assert resolve_tick_age_ms(quote) == 500.0


def test_malformed_quote_age_cannot_be_rescued_by_a_fresh_alias(monkeypatch):
    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    quote = {
        "ltp": 100.0,
        "bid": 99.9,
        "ask": 100.1,
        "tradable_quote": True,
        "depth_available": True,
        "tick_age_ms": 100,
    }
    for field, value in (
        ("last_tick_ts_ms", True),
        ("last_tick_ts_ms", float("nan")),
        ("last_tick_ts_ms", "not-a-timestamp"),
        ("last_tick_ts_ms", 0),
        ("tick_age_ms", False),
        ("tick_age_ms", float("inf")),
        ("tick_age_ms", "invalid"),
    ):
        payload = {**quote, "quote_age_s": 0.1, field: value}
        assert resolve_tick_age_ms(payload) is None, (field, value)
        assert not evaluate_quote_readiness(
            "NFO:NIFTY26JUN24000CE", payload, max_age_s=2.5
        ).tradable_quote_ready
        assert not evaluate_execution_quote(
            "NFO:NIFTY26JUN24000CE",
            payload,
            live_mode=True,
            max_tick_age_ms=2500,
            max_spread_pct=0.75,
            require_depth=True,
        ).allowed


def test_boolean_price_cannot_prove_a_quote():
    quote = {
        "ltp": 1.0,
        "bid": True,
        "ask": 1.001,
        "tick_age_ms": 100,
        "tradable_quote": True,
        "depth_available": True,
    }
    assert not evaluate_quote_readiness(
        "NFO:NIFTY26JUN24000CE", quote, max_age_s=2.5
    ).tradable_quote_ready
    assert not evaluate_execution_quote(
        "NFO:NIFTY26JUN24000CE",
        quote,
        live_mode=True,
        max_tick_age_ms=2500,
        max_spread_pct=0.75,
        require_depth=True,
    ).allowed


def test_quote_age_accepts_zero_and_numeric_timestamp(monkeypatch):
    import nifty_scalper_bot.execution.readiness as readiness

    monkeypatch.setattr(readiness.time, "time", lambda: 1_800_000_000.0)
    assert resolve_tick_age_ms({"tick_age_ms": 0}) == 0
    assert resolve_tick_age_ms({"quote_age_s": "0.25"}) == 250
    assert resolve_tick_age_ms({"timestamp_ms": "1799999999500"}) == 500
