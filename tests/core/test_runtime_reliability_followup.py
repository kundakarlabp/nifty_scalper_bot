from __future__ import annotations

from datetime import datetime, timezone
import time
import types
from unittest.mock import MagicMock

from nifty_scalper_bot.core.app import _reconciliation_sleep_seconds
from nifty_scalper_bot.core.runtime_reliability_hardening import (
    _is_canonical_runtime_tick,
)
from nifty_scalper_bot.core.strategy_manager import (
    Signal,
    StrategyEvidence,
    StrategyManager,
)
from nifty_scalper_bot.data.data_hub import DataHub
from nifty_scalper_bot.data.market_data_manager import MarketDataManager
from nifty_scalper_bot.strategies.runner import StrategyRunner


def _wire_mdm() -> tuple[MarketDataManager, str, str]:
    mdm = MarketDataManager(kite=None)
    selected = "NFO:NIFTY26AUG24550CE"
    far = "NFO:NIFTY26AUG25000CE"
    mapping = {
        1: selected,
        2: "NFO:NIFTY26AUG24550PE",
        3: "NSE:NIFTY",
        4: "NFO:NIFTY26AUGFUT",
        5: far,
    }
    for token, symbol in mapping.items():
        mdm._symbol_by_token[token] = symbol
        mdm._token_to_symbol[token] = symbol
        mdm._symbol_to_token[symbol] = token
        mdm._token_by_symbol[symbol] = token
    mdm.set_active_contract_basket(
        {
            "all_tokens": [1, 2, 3, 4],
            "token_by_symbol": {
                selected: 1,
                "NFO:NIFTY26AUG24550PE": 2,
                "NSE:NIFTY": 3,
                "NFO:NIFTY26AUGFUT": 4,
            },
            "spot_symbol": "NSE:NIFTY",
            "spot_token": 3,
            "futures_symbol": "NFO:NIFTY26AUGFUT",
            "selected_ce": selected,
            "selected_pe": "NFO:NIFTY26AUG24550PE",
            "option_symbols": [selected, "NFO:NIFTY26AUG24550PE"],
        }
    )
    mdm._overload_enter_oldest_ms = 100.0
    mdm._overload_exit_oldest_ms = 40.0
    return mdm, selected, far


def _pending_tick(symbol: str, age_s: float = 1.0) -> dict[str, object]:
    return {
        "symbol": symbol,
        "last_price": 100.0,
        "_mdm_enqueued_mono": time.monotonic() - age_s,
    }


def test_stale_far_context_tick_does_not_disarm_healthy_entry_pipeline() -> None:
    mdm, _selected, far = _wire_mdm()
    tick = _pending_tick(far)
    with mdm._pending_tick_lock:
        mdm._pending_far_ticks[far] = tick
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, far)
        mdm._update_pipeline_overload_locked()

    assert mdm.pipeline_overloaded is False


def test_stale_selected_option_tick_still_trips_overload_fail_closed() -> None:
    mdm, selected, _far = _wire_mdm()
    tick = _pending_tick(selected)
    with mdm._pending_tick_lock:
        mdm._pending_tick_queues[selected].append(tick)
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, selected)
        mdm._update_pipeline_overload_locked()

    assert mdm.pipeline_overloaded is True


def test_large_far_context_backlog_still_trips_global_count_fail_closed() -> None:
    mdm, _selected, far = _wire_mdm()
    mdm._overload_enter_pending = 1
    tick = _pending_tick(far, age_s=0.01)
    with mdm._pending_tick_lock:
        mdm._pending_far_ticks[far] = tick
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, far)
        mdm._update_pipeline_overload_locked()

    assert mdm.pipeline_overloaded is True


def test_reconciliation_freshness_cap_remains_fail_closed(monkeypatch) -> None:
    """A 30 s max-age intentionally requires a <=15 s refresh while market is open."""
    monkeypatch.setenv("HEALTH_FLAT_RECONCILE_INTERVAL_SEC", "60")
    monkeypatch.setenv("POSITION_RECONCILE_MAX_AGE_SECONDS", "30")
    ctx = types.SimpleNamespace(
        position_reconciliation_failed=False,
        unresolved_reconciliation_symbols=set(),
        unprotected_broker_positions=set(),
        unprotected_broker_position=False,
        position_manager=types.SimpleNamespace(
            get_open_positions=lambda: [], get_pending_orders=lambda: []
        ),
    )

    assert _reconciliation_sleep_seconds(ctx, market_open=True) == 15.0


def _manager_probe() -> StrategyManager:
    manager = StrategyManager.__new__(StrategyManager)
    manager._last_no_signal_decision_by_symbol = {}
    return manager


def _invalid_orb_trigger() -> tuple[Signal, StrategyEvidence]:
    metadata = {
        "strategy": "ORBPro",
        "strategy_name": "ORBPro",
        "role": "trigger",
        "side": "CE",
        "trade_side": "CE",
        "contract_side": "CE",
        "setup_pass": False,
        "trigger_conditions_met": False,
        "trigger_block_reason": "orb_structural_contract_not_passed",
        "required_data_present": True,
        "stale_data_used": False,
        "is_selected_option": True,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "spread_pct": 0.2,
    }
    signal = Signal(
        action="BUY",
        symbol="NFO:NIFTY26AUG24550CE",
        quantity=65,
        confidence=1.0,
        reason="ORBPro",
        stop_loss=140.0,
        take_profit=150.0,
        metadata=metadata,
    )
    evidence = StrategyEvidence(
        strategy="ORBPro",
        side="CE",
        reasons=["orb_structural_contract_not_passed"],
        metadata=dict(metadata),
    )
    return signal, evidence


def test_orb_invalid_structural_setup_is_quarantined_from_live_manager(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    manager = _manager_probe()

    result = manager._combine_strategy_votes(
        symbol="NFO:NIFTY26AUG24550CE",
        signals=[_invalid_orb_trigger()],
        no_vote_reason_counts={"strategy_regime_ineligible": 1},
        strategy_reasons={"VWAPPro": "strategy_regime_ineligible"},
        indicators={
            "direction_bias": "CE",
            "underlying_direction_bias": "CE",
            "underlying_direction_state": "CONFIRMED_BULL",
            "context_fresh": True,
            "context_age_seconds": 0.1,
            "selected_ce": "NFO:NIFTY26AUG24550CE",
            "is_selected_option": True,
            "quote_depth_valid": True,
            "tradable_quote": True,
            "spread_pct": 0.2,
        },
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol["NFO:NIFTY26AUG24550CE"]
    assert decision.reason == "no_setup_valid_trigger"
    assert decision.blocked_at == "strategy_structural_contract"
    assert decision.strategy_reasons == {"VWAPPro": "strategy_regime_ineligible"}
    assert decision.no_vote_reason_counts == {"strategy_regime_ineligible": 1}


def test_pre_invocation_denial_uses_bounded_no_vote_sampler(monkeypatch) -> None:
    manager = StrategyManager([], None, None)
    sampler = MagicMock()
    monkeypatch.setitem(
        manager._record_strategy_no_vote_observability.__func__.__globals__,
        "record_strategy_rejection_sample",
        sampler,
    )
    symbol = "NFO:NIFTY26AUG24550CE"
    context = {"regime": "volatile", "regime_raw": "volatile"}
    manager._record_strategy_no_vote_observability(
        "VWAPPro", "strategy_regime_ineligible", symbol=symbol, indicators=context
    )
    sampler.assert_called_once_with(
        manager,
        strategy="VWAPPro",
        symbol=symbol,
        reason="strategy_regime_ineligible",
        indicators=context,
    )
    snapshot = manager.get_signal_observability_snapshot()
    assert snapshot["no_vote_reason_counts_by_strategy_total"] == {
        "VWAPPro": {"strategy_regime_ineligible": 1}
    }


def test_cpu_summary_counts_dynamic_active_options_when_whitelist_is_empty() -> None:
    runner = StrategyRunner.__new__(StrategyRunner)
    runner._cpu_opt_metrics = {}
    runner._eval_option_whitelist = set()
    runner._active_symbols = {
        "NSE:NIFTY",
        "NFO:NIFTY26AUGFUT",
        "NFO:NIFTY26AUG24550CE",
        "NFO:NIFTY26AUG24550PE",
    }
    runner._logger = MagicMock()
    runner._should_log_throttled = lambda *_args, **_kwargs: True

    runner._bump_cpu_metric("evaluated_symbols")

    _args, kwargs = runner._logger.info.call_args
    assert kwargs["extra"]["active_option_symbols_count"] == 2


def test_actual_mdm_subscriber_payload_matches_datahub_fastpath_contract() -> None:
    """Guard the predicate against drifting from the exact payload DataHub receives."""
    mdm, selected, _far = _wire_mdm()
    raw = {
        "instrument_token": 1,
        "last_price": 123.45,
        "exchange_timestamp": datetime.now(timezone.utc),
        "source": "ws",
        "depth": {
            "buy": [{"price": 123.40, "quantity": 65}],
            "sell": [{"price": 123.50, "quantity": 65}],
        },
    }

    normalized = mdm._normalize_ws_tick(raw)
    assert normalized is not None
    assert normalized["symbol"] == selected
    live = mdm.normalize_live_tick(normalized, source=str(normalized["source"]))
    assert live is not None

    delivered: list[dict[str, object]] = []
    mdm.subscribe(selected, delivered.append)
    mdm._emit_tick(selected, live, source=str(live.get("source") or "ws"))

    assert delivered
    payload = delivered[-1]
    assert payload["symbol"] == selected
    assert isinstance(payload.get("timestamp_ms"), (int, float))
    assert _is_canonical_runtime_tick(payload) is True


def test_datahub_mdm_canonical_tick_skips_expensive_recanonicalization(
    monkeypatch,
) -> None:
    """MDM's real normalized WS shape must not be rebuilt inside DataHub."""
    mdm = types.SimpleNamespace(attach_tick_bus=lambda _bus: None)
    hub = DataHub(mdm)
    symbol = "NFO:NIFTY26AUG24550CE"
    now = time.time()
    tick = {
        "symbol": symbol,
        "instrument_token": 101,
        "token": 101,
        "ltp": 123.45,
        "last_price": 123.45,
        "timestamp": "2026-08-07T09:45:00+00:00",
        "timestamp_ms": 1786095900000.0,
        "timestamp_source": "exchange_timestamp",
        "source_timestamp_valid": True,
        "received_at": now,
        "source": "ws_full",
        "bid": 123.40,
        "ask": 123.50,
        "best_bid": 123.40,
        "best_ask": 123.50,
        "spread": 0.10,
        "depth": {"buy": [{"price": 123.40}], "sell": [{"price": 123.50}]},
        "depth_available": True,
        "tradable_quote": True,
        "bid_missing": False,
        "ask_missing": False,
        "bid_ask_source": "ws_full",
    }

    def _should_not_restamp(*_args, **_kwargs):
        raise AssertionError("canonical MDM tick was redundantly restamped")

    monkeypatch.setattr(hub, "_stamp_quote_identity", _should_not_restamp)
    hub.ingest_tick_sync(tick)

    quote = hub._quotes[symbol]
    assert quote["ltp"] == 123.45
    assert quote["timestamp_ms"] == 1786095900000.0
    assert quote["source_timestamp_valid"] is True
    assert quote["hard_readiness_eligible"] is True
    assert quote["exchange_symbol"] == symbol
    assert quote["quote_identity_timestamp_source"] == "exchange"


def test_datahub_generic_tick_still_uses_full_canonicalization(monkeypatch) -> None:
    """The optimisation must not weaken validation for non-MDM/raw tick callers."""
    mdm = types.SimpleNamespace(attach_tick_bus=lambda _bus: None)
    hub = DataHub(mdm)
    original = hub._stamp_quote_identity
    stamp_calls = 0

    def _stamp(*args, **kwargs):
        nonlocal stamp_calls
        stamp_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(hub, "_stamp_quote_identity", _stamp)
    hub.ingest_tick(
        {
            "symbol": "NFO:NIFTY26AUG24550PE",
            "instrument_token": 102,
            "last_price": 110.0,
            "timestamp": "2026-08-07T09:45:00+00:00",
            "source": "ws",
        }
    )

    assert stamp_calls >= 1


def test_full_five_level_book_reaches_runner_preflight_and_adaptive_exit() -> None:
    from nifty_scalper_bot.execution.market_aware_profit_extension import (
        _adaptive_executable_bid,
    )
    from nifty_scalper_bot.execution.order_manager import OrderManager, TradePlan
    from nifty_scalper_bot.execution.quote_readiness import evaluate_execution_quote

    mdm, selected, _far = _wire_mdm()
    hub = DataHub(mdm)
    now = datetime.now(timezone.utc)
    book = {
        "buy": [
            {"price": round(123.40 - i * 0.05, 2), "quantity": 65 * (i + 1)}
            for i in range(5)
        ],
        "sell": [
            {"price": round(123.50 + i * 0.05, 2), "quantity": 65 * (i + 1)}
            for i in range(5)
        ],
    }
    delivered: list[dict] = []
    hub.subscribe_ticks(selected, delivered.append, token=1)
    assert hub.flush_pending_live_subscriptions() == 1
    assert mdm.has_subscription(selected, hub.ingest_tick_sync)
    raw = {
        "instrument_token": 1,
        "last_price": 123.45,
        "exchange_timestamp": now,
        "depth": book,
        "source": "ws",
    }
    normalized = mdm._normalize_ws_tick(raw)
    assert normalized is not None
    live = mdm.normalize_live_tick(normalized, source="ws")
    assert live is not None
    mdm._emit_tick(selected, live, source="ws")
    assert delivered[-1]["depth"] == book

    runner = StrategyRunner.__new__(StrategyRunner)
    runner._data_hub = hub
    quote = runner._get_cached_quote_for_live_entry(selected)
    assert quote["depth"] == book
    verdict = evaluate_execution_quote(
        selected,
        quote,
        live_mode=True,
        max_tick_age_ms=2000,
        max_spread_pct=1.0,
        require_depth=True,
    )
    assert verdict.allowed

    order = object.__new__(OrderManager)
    diagnostics = order._extract_quote_diagnostics(quote)
    assert diagnostics["bid_qty"] == 65
    assert diagnostics["ask_qty"] == 65
    plan = TradePlan(
        symbol=selected,
        side="BUY",
        quantity=65,
        entry_price=123.50,
        stop_loss=115.0,
        take_profit=140.0,
    )
    assert order._validate_live_entry_quote(plan, diagnostics) is None

    protection = types.SimpleNamespace(
        _market_data=hub,
        _is_live_execution=lambda: True,
        _exit_quotes={selected: (123.40, 123.50, now.timestamp())},
    )
    bracket = types.SimpleNamespace(symbol=selected, remaining_quantity=65)
    result = _adaptive_executable_bid(protection, bracket)
    assert result is not None
    assert result[0] == 123.40
    assert result[2]["depth"] == book
    bracket.remaining_quantity = 130
    assert _adaptive_executable_bid(protection, bracket) is None
    hub.close()
