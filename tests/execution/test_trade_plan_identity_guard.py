from __future__ import annotations

from typing import Any

from nifty_scalper_bot.execution import order_manager_core as core

GOOD_SYMBOL = "NFO:NIFTY2670724250PE"
ALTERNATIVE_SYMBOL = "NFO:NIFTY2670724200PE"
BAD_SYMBOL = "NFO:NIFTY2670724300PE"


class _Manager:
    def __init__(
        self, quote: dict[str, Any], *, active_basket: Any | None = None
    ) -> None:
        self.quote = dict(quote)
        self.quote_calls = 0
        self._active_contract_basket = (
            active_basket
            if active_basket is not None
            else {
                "selected_pe": "NIFTY2670724250PE",
                "basket_version": "7",
                "expiry": "2026-07-30",
                "token_by_symbol": {GOOD_SYMBOL: 12345, "NIFTY2670724250PE": 12345},
            }
        )

    def _lot_size_for_symbol(self, _symbol: str) -> int:
        return 65

    def _get_latest_quote_safe(self, _symbol: str) -> dict[str, Any]:
        self.quote_calls += 1
        return dict(self.quote)

    def _extract_quote_diagnostics(self, quote: dict[str, Any]) -> dict[str, Any]:
        return {
            "age_ms": quote.get("age_ms", 10),
            "bid": quote.get("bid", 88.0),
            "ask": quote.get("ask", 88.5),
            "spread_pct": quote.get("spread_pct", 0.5),
            "bid_qty": quote.get("bid_qty", 500),
            "ask_qty": quote.get("ask_qty", 500),
            "depth_qty": quote.get("depth_qty", 500),
            "ltp": quote.get("ltp", 88.25),
        }

    def _order_live_execution_enabled(self) -> bool:
        return True


def _plan(symbol: str = GOOD_SYMBOL) -> core.TradePlan:
    return core.TradePlan(
        symbol=symbol,
        side="BUY",
        quantity=65,
        entry_price=88.25,
        stop_loss=83.0,
        take_profit=96.0,
        trace_id="trace-identity",
        signal_id="sig-identity",
        trade_lifecycle_id="life-identity",
        client_order_id="client-identity",
        basket_version="7",
        instrument_token=12345,
        contract_expiry="2026-07-30",
        requested_lots=1,
        resolved_lot_size=65,
    )


def test_live_trade_plan_rejects_quote_symbol_mismatch() -> None:
    manager = _Manager({"symbol": BAD_SYMBOL})

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "quote_symbol_identity_mismatch"
    assert result.details["symbol"] == GOOD_SYMBOL
    assert result.details["quote_symbols"] == [BAD_SYMBOL]


def test_live_trade_plan_rejects_missing_quote_identity() -> None:
    manager = _Manager({"bid": 88.0, "ask": 88.5, "ltp": 88.25})

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "quote_symbol_identity_missing"


def test_live_trade_plan_allows_matching_quote_identity() -> None:
    manager = _Manager({"tradingsymbol": "NIFTY2670724250PE"})

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is True
    assert manager.quote_calls == 1


def test_live_trade_plan_requires_lifecycle_identity_before_broker_attempt(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    m = _Manager({"tradingsymbol": "NIFTY2670724250PE"})
    m.is_live_mode = lambda: True  # type: ignore[attr-defined]
    plan = core.TradePlan(
        symbol=GOOD_SYMBOL,
        side="BUY",
        quantity=65,
        entry_price=88.25,
        stop_loss=83.0,
        take_profit=96.0,
        signal_id="sig-1",
        basket_version="7",
        instrument_token=12345,
        contract_expiry="2026-07-30",
        requested_lots=1,
        resolved_lot_size=65,
    )

    result = core.OrderManager._validate_trade_plan(m, plan)

    assert result.allowed is False
    assert result.reason == "trade_lifecycle_id_missing"
    assert result.details["broker_attempted"] is False
    assert result.details["retryable"] is False


def test_live_trade_plan_rejects_invalid_requested_lot_quantity(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    m = _Manager({"tradingsymbol": "NIFTY2670724250PE"})
    m.is_live_mode = lambda: True  # type: ignore[attr-defined]
    plan = core.TradePlan(
        symbol=GOOD_SYMBOL,
        side="BUY",
        quantity=40,
        entry_price=88.25,
        stop_loss=83.0,
        take_profit=96.0,
        signal_id="sig-1",
        trade_lifecycle_id="life-1",
        client_order_id="client-1",
        basket_version="7",
        instrument_token=12345,
        contract_expiry="2026-07-30",
        requested_lots=1,
        resolved_lot_size=65,
    )

    result = core.OrderManager._validate_trade_plan(m, plan)

    assert result.allowed is False
    assert result.reason == "invalid_entry_lot_quantity"
    assert result.details["required_value"] == 65
    assert result.details["actual_value"] == 40


def test_order_details_persists_lifecycle_contract_identity() -> None:
    order = core.OrderDetails(
        order_id="OID1",
        symbol=GOOD_SYMBOL,
        side="BUY",
        quantity=65,
        order_type=core.OrderType.LIMIT,
        status=core.OrderStatus.SUBMITTED,
        client_order_id="client-1",
        intent="ENTRY",
        trade_lifecycle_id="life-1",
        linked_entry_order_id="entry-1",
        bracket_id="bracket-1",
        basket_version="7",
        instrument_token=123,
        contract_expiry="2026-07-30",
        exchange_order_id="ex-1",
        signal_id="sig-1",
        stop_loss=95.0,
        take_profit=115.0,
        trigger_price=96.0,
        product="MIS",
        applied_filled_quantity=10,
        trade_provenance={
            "entry_order_original_limit_price": 100.5,
            "entry_open_reprice_count": 1,
        },
    )

    payload = core.OrderManager._serialize(
        m := object.__new__(core.OrderManager), order
    )
    restored = core.OrderManager._order_from_dict(m, payload)

    assert restored.trade_lifecycle_id == "life-1"
    assert restored.client_order_id == "client-1"
    assert restored.bracket_id == "bracket-1"
    assert restored.instrument_token == 123
    assert restored.contract_expiry == "2026-07-30"
    assert restored.stop_loss == 95.0
    assert restored.take_profit == 115.0
    assert restored.trigger_price == 96.0
    assert restored.applied_filled_quantity == 10
    assert restored.trade_provenance == order.trade_provenance


def test_live_trade_plan_requires_active_basket_before_broker_attempt(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    manager = _Manager({"tradingsymbol": "NIFTY2670724250PE"}, active_basket=None)
    manager._active_contract_basket = None
    manager.is_live_mode = lambda: True  # type: ignore[attr-defined]

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "active_contract_unavailable"
    assert result.details["broker_attempted"] is False


def test_live_trade_plan_allows_runner_approved_active_basket_replacement() -> None:
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724200PE"},
        active_basket={
            "selected_pe": "NIFTY2670724250PE",
            "option_symbols": [GOOD_SYMBOL, ALTERNATIVE_SYMBOL],
            "basket_version": "7",
            "expiry": "2026-07-30",
            "token_by_symbol": {GOOD_SYMBOL: 12345, ALTERNATIVE_SYMBOL: 54321},
        },
    )
    plan = _plan(ALTERNATIVE_SYMBOL)
    plan.instrument_token = 54321
    plan.trade_provenance["runner_approved_replacement_symbol"] = ALTERNATIVE_SYMBOL

    result = core.OrderManager._validate_trade_plan(manager, plan)

    assert result.allowed is True


def test_live_trade_plan_rejects_unapproved_active_basket_replacement() -> None:
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724200PE"},
        active_basket={
            "selected_pe": "NIFTY2670724250PE",
            "option_symbols": [GOOD_SYMBOL, ALTERNATIVE_SYMBOL],
            "basket_version": "7",
            "expiry": "2026-07-30",
            "token_by_symbol": {GOOD_SYMBOL: 12345, ALTERNATIVE_SYMBOL: 54321},
        },
    )
    plan = _plan(ALTERNATIVE_SYMBOL)
    plan.instrument_token = 54321

    result = core.OrderManager._validate_trade_plan(manager, plan)

    assert result.allowed is False
    assert result.reason == "active_contract_unavailable"


def test_approved_replacement_reaches_order_adapter() -> None:
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724200PE"},
        active_basket={
            "selected_pe": "NIFTY2670724250PE",
            "option_symbols": [GOOD_SYMBOL, ALTERNATIVE_SYMBOL],
            "basket_version": "7",
            "expiry": "2026-07-30",
            "token_by_symbol": {GOOD_SYMBOL: 12345, ALTERNATIVE_SYMBOL: 54321},
        },
    )
    manager.is_kill_switch_active = lambda: False  # type: ignore[attr-defined]
    manager._validate_trade_plan = lambda plan: core.OrderManager._validate_trade_plan(  # type: ignore[attr-defined]
        manager, plan
    )
    manager._protected_limit_price = lambda _plan: 88.25  # type: ignore[attr-defined]
    manager._reanchor_bracket_to_price = lambda plan, _price: plan  # type: ignore[attr-defined]
    captured: dict[str, Any] = {}
    manager.place_managed_order = lambda **_kwargs: None  # type: ignore[attr-defined]
    manager.place_managed_order_result = lambda **kwargs: (  # type: ignore[attr-defined]
        captured.update(kwargs)
        or core.ManagedOrderResult(
            accepted=True,
            order_id="OID-REPLACEMENT",
            reason="accepted",
            broker_attempted=True,
        )
    )
    plan = _plan(ALTERNATIVE_SYMBOL)
    plan.instrument_token = 54321
    plan.trade_provenance["runner_approved_replacement_symbol"] = ALTERNATIVE_SYMBOL

    result = core.OrderManager.submit_trade_plan_result(manager, plan)

    assert result.accepted is True
    assert result.order_id == "OID-REPLACEMENT"
    assert captured["symbol"] == ALTERNATIVE_SYMBOL
    assert captured["instrument_token"] == 54321


def test_live_trade_plan_rejects_more_than_one_lot_when_runtime_max_is_one(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("MAX_LOTS_PER_TRADE", "1")
    manager = _Manager({"tradingsymbol": "NIFTY2670724250PE"})
    manager.is_live_mode = lambda: True  # type: ignore[attr-defined]
    plan = _plan()
    plan.requested_lots = 2
    plan.quantity = 130

    result = core.OrderManager._validate_trade_plan(manager, plan)

    assert result.allowed is False
    assert result.reason == "invalid_entry_lot_quantity"
    assert result.details["required_value"] == 1
    assert result.details["actual_value"] == 2


def test_order_details_persists_exact_lot_lifecycle_state() -> None:
    order = core.OrderDetails(
        order_id="OID2",
        symbol=GOOD_SYMBOL,
        side="BUY",
        quantity=65,
        order_type=core.OrderType.LIMIT,
        status=core.OrderStatus.SUBMITTED,
        requested_lots=1,
        resolved_lot_size=65,
        entry_lifecycle_state={"state": "ENTRY_OPEN", "requested_lots": 1},
    )

    payload = core.OrderManager._serialize(
        m := object.__new__(core.OrderManager), order
    )
    restored = core.OrderManager._order_from_dict(m, payload)

    assert restored.requested_lots == 1
    assert restored.resolved_lot_size == 65
    assert restored.entry_lifecycle_state == {
        "state": "ENTRY_OPEN",
        "requested_lots": 1,
    }


def test_independent_itm_fallback_reaches_broker_free_order_preflight(
    monkeypatch,
) -> None:
    """A verified own-contract signal must be explicitly authorized at preflight."""
    import inspect
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from nifty_scalper_bot.strategies.runner import StrategyRunner

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    selected = GOOD_SYMBOL
    independent = BAD_SYMBOL  # 50-point higher strike is ITM for a PE
    runner = object.__new__(StrategyRunner)
    runner._active_selected_ce = None
    runner._active_selected_pe = selected
    runner._active_option_symbols = {selected, independent}
    runner._active_basket_token_by_symbol = {
        selected: 12345,
        independent: 54321,
    }
    runner._eval_option_whitelist = {selected, independent}
    runner._indicator_engine = SimpleNamespace(get_history=lambda _symbol: [{}] * 20)
    runner._option_required_bars = 5
    runner._last_bar_ts = {independent: datetime.now(timezone.utc)}
    quotes = {
        selected: {"ltp": 28.0, "bid": 27.85, "ask": 27.95, "tick_age_ms": 100},
        independent: {
            "ltp": 55.0,
            "bid": 54.8,
            "ask": 55.1,
            "tick_age_ms": 100,
        },
    }
    runner._get_cached_quote_for_live_entry = lambda symbol: quotes.get(symbol, {})

    assert runner._independent_premium_fallback_eligible(independent)

    # Pin the runner-to-plan handoff contract, then exercise the actual
    # OrderManager live preflight with no broker access.
    source = inspect.getsource(StrategyRunner._handle_entry_signal_inner)
    start = source.index('elif metadata.get("_independent_premium_fallback") is True:')
    end = source.index("# The final order symbol", start)
    assert (
        'metadata["_runner_approved_replacement_symbol"] = selected_symbol'
        in source[start:end]
    )
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724300PE"},
        active_basket={
            "selected_pe": selected,
            "option_symbols": [selected, independent],
            "basket_version": "7",
            "expiry": "2026-07-30",
            "token_by_symbol": {selected: 12345, independent: 54321},
        },
    )
    plan = _plan(independent)
    plan.instrument_token = 54321
    missing_authorization = core.OrderManager._validate_trade_plan(manager, plan)
    assert missing_authorization.allowed is False
    assert missing_authorization.reason == "active_contract_unavailable"

    plan.trade_provenance["runner_approved_replacement_symbol"] = independent
    authorized = core.OrderManager._validate_trade_plan(manager, plan)
    assert authorized.allowed is True

    plan.instrument_token = 99999
    mismatched = core.OrderManager._validate_trade_plan(manager, plan)
    assert mismatched.allowed is False


def test_live_trade_plan_rejects_old_quote_token_after_rotation() -> None:
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724250PE", "instrument_token": 54321}
    )

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "quote_instrument_token_mismatch"
    assert result.details["expected_token"] == 12345


def test_live_trade_plan_allows_matching_explicit_quote_token() -> None:
    manager = _Manager(
        {"tradingsymbol": "NIFTY2670724250PE", "instrument_token": 12345}
    )

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is True


def test_live_trade_plan_rejects_datahub_token_mismatch_proof() -> None:
    manager = _Manager(
        {
            "tradingsymbol": "NIFTY2670724250PE",
            "quote_identity_token_mismatch": True,
        }
    )

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "quote_instrument_token_mismatch"


def test_live_trade_plan_rejects_explicit_zero_quote_token() -> None:
    manager = _Manager({"tradingsymbol": "NIFTY2670724250PE", "instrument_token": 0})

    result = core.OrderManager._validate_trade_plan(manager, _plan())

    assert result.allowed is False
    assert result.reason == "quote_instrument_token_mismatch"
