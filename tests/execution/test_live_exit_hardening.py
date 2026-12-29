from __future__ import annotations

from dataclasses import dataclass
import time
from types import SimpleNamespace
from typing import Any

import pytest

from nifty_scalper_bot.execution.adaptive_trailing import (
    AdaptiveTrailingController,
    TrailingSpec,
)
from nifty_scalper_bot.execution.bracket_manager import (
    BracketExitLifecycle,
    BracketManager,
)
from nifty_scalper_bot.execution.canonical_bracket_manager import (
    CanonicalBracketManager,
)
from nifty_scalper_bot.execution.hardened_adaptive_trailing import (
    HardenedAdaptiveTrailingController,
)
from nifty_scalper_bot.execution.hardened_bracket_manager import (
    HardenedBracketManager,
)

SYMBOL = "NFO:NIFTY2662324050PE"


@pytest.fixture(autouse=True)
def isolated_bracket_store(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))


class _Broker:
    def __init__(self, *, cancel_confirms: bool = True) -> None:
        self.cancel_confirms = cancel_confirms
        self.statuses: dict[str, str] = {"old-exit": "OPEN PENDING"}
        self.quantities: dict[str, int] = {}
        self.protective_order_fields: dict[str, dict[str, Any]] = {}
        self.positions: list[dict[str, Any]] = [{"symbol": SYMBOL, "quantity": 65}]
        self.cancel_calls: list[str] = []
        self.modify_calls: list[tuple[str, dict[str, Any]]] = []

    def get_order_status(self, order_id: str) -> dict[str, Any]:
        result: dict[str, Any] = {"status": self.statuses.get(order_id, "")}
        if order_id in self.quantities:
            result["quantity"] = self.quantities[order_id]
        result.update(self.protective_order_fields.get(order_id, {}))
        return result

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def cancel_order(self, order_id: str, *args: Any, **kwargs: Any) -> bool:
        self.cancel_calls.append(str(order_id))
        if self.cancel_confirms:
            self.statuses[str(order_id)] = "CANCELLED"
        return True


class _Positions:
    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}

    def add_pending_order(self, order_id: str, symbol: str, side: str, qty: int, price: float, order_type: str, **kwargs: Any) -> None:
        self.orders[str(order_id)] = {"symbol": symbol, "side": side, "qty": qty, **kwargs}

    def bind_pending_order_id(self, provisional_order_id: str, final_order_id: str) -> None:
        self.orders[str(final_order_id)] = self.orders.pop(str(provisional_order_id))

    def remove_pending_order(self, order_id: str) -> None:
        self.orders.pop(str(order_id), None)

    def is_exit_converging(self, _symbol: str) -> bool:
        return False


class _OrderManager:
    def __init__(self, broker: _Broker) -> None:
        self._broker = broker
        self._positions = _Positions()
        self._last_order_decision: dict[str, Any] = {}
        self.place_calls: list[dict[str, Any]] = []
        self.modify_calls: list[tuple[str, dict[str, Any]]] = []
        self.submit_plan_calls = 0
        self._next_id = 1

    def place_order(self, **kwargs: Any) -> str:
        self.place_calls.append(dict(kwargs))
        order_id = f"rescue-{self._next_id}"
        self._next_id += 1
        # A resting broker SL is TRIGGER PENDING, not the triggered OPEN limit.
        self._broker.statuses[order_id] = (
            "TRIGGER PENDING" if kwargs.get("order_type") == "SL" else "OPEN"
        )
        self._broker.quantities[order_id] = int(kwargs["quantity"])
        if (
            kwargs.get("order_type") == "SL"
            and "trigger_price" in kwargs
            and "price" in kwargs
        ):
            self._broker.protective_order_fields[order_id] = {
                "order_id": order_id,
                "tradingsymbol": str(kwargs["symbol"]).removeprefix("NFO:"),
                "exchange": "NFO",
                "transaction_type": kwargs["side"],
                "product": kwargs.get("product", "MIS"),
                "order_type": "SL",
                "pending_quantity": int(kwargs["quantity"]),
                "filled_quantity": 0,
                "trigger_price": kwargs["trigger_price"],
                "price": kwargs["price"],
            }
        return order_id

    def cancel_order(self, order_id: str, *args: Any, **kwargs: Any) -> bool:
        return self._broker.cancel_order(order_id, *args, **kwargs)

    def modify_order(self, order_id: str, **kwargs: Any) -> bool:
        self.modify_calls.append((str(order_id), dict(kwargs)))
        if "quantity" in kwargs:
            self._broker.quantities[str(order_id)] = int(kwargs["quantity"])
        if str(order_id) in self._broker.protective_order_fields:
            fields = self._broker.protective_order_fields[str(order_id)]
            for key in ("trigger_price", "price", "quantity"):
                if key in kwargs:
                    target = "pending_quantity" if key == "quantity" else key
                    fields[target] = kwargs[key]
        return True

    def submit_trade_plan_result(self, _plan: Any) -> str:
        self.submit_plan_calls += 1
        return "original-called"

    def submit_trade_plan(self, _plan: Any) -> str:
        self.submit_plan_calls += 1
        return "original-called"

    def place_managed_order_result(self, **_kwargs: Any) -> str:
        return "original-called"

    def place_managed_order(self, **_kwargs: Any) -> str:
        return "original-called"

    def set_last_skip_reason(self, reason: str) -> None:
        self.last_skip_reason = reason


def _manager(
    *, cancel_confirms: bool = True
) -> tuple[BracketManager, _OrderManager, _Broker]:
    broker = _Broker(cancel_confirms=cancel_confirms)
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager._exit_open_order_timeout_seconds = 0.01
    manager._exit_cancel_confirm_timeout_seconds = 0.01
    manager._exit_cancel_poll_interval_seconds = 0.001
    manager.register_virtual_bracket(
        order_id="entry-1",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=True,
    )
    return manager, order_manager, broker


def _make_stale_exit(manager: BracketManager) -> Any:
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_pending = True
    bracket.exit_reason = "HARD_SL_BREACH"
    bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
    bracket.entry_status = bracket.exit_state
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_attempt_count = 1
    bracket.exit_triggered_at = time.time() - 60.0
    bracket.last_exit_attempt_at = time.time() - 60.0
    return bracket


def test_canonical_imports_use_hardened_implementations() -> None:
    assert issubclass(BracketManager, CanonicalBracketManager)
    assert issubclass(CanonicalBracketManager, HardenedBracketManager)
    assert AdaptiveTrailingController is HardenedAdaptiveTrailingController


def test_first_exit_submission_reconciles_position_once(monkeypatch) -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    reconcile_requests: list[str] = []
    original = manager._reconcile_exit_state

    def _tracked(target, *, requested_by):
        reconcile_requests.append(requested_by)
        return original(target, requested_by=requested_by)

    monkeypatch.setattr(manager, "_reconcile_exit_state", _tracked)

    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=time.time(),
    )

    assert len(order_manager.place_calls) == 1
    assert reconcile_requests == ["pre_submit", "post_submit"]


def test_stale_open_protective_exit_is_cancelled_then_replaced_once() -> None:
    manager, order_manager, broker = _manager()
    bracket = _make_stale_exit(manager)

    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=time.time(),
    )

    assert broker.cancel_calls == ["old-exit"]
    assert len(order_manager.place_calls) == 1
    rescue = order_manager.place_calls[0]
    assert rescue["order_type"] == "MARKET"
    assert rescue["check_risk"] is False
    assert str(rescue["tag"]).startswith("exit_")
    assert bracket.exit_order_id == "rescue-1"
    assert bracket.exit_state == BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
    assert bracket.exit_attempt_count == 2

    # Drive the actual replacement clock, not CI wall time: the test
    # fixture deliberately uses a 10 ms stale-order timeout.
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=manager._exit_order_open_since["rescue-1"],
    )
    assert len(order_manager.place_calls) == 1
    assert broker.cancel_calls == ["old-exit"]


def test_live_rescue_requires_product_identity_before_replacement(monkeypatch):
    manager, order_manager, broker = _manager()
    bracket = _make_stale_exit(manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    # A symbol-only position cannot authorize a LIVE rescue order.
    broker.positions = [{"symbol": SYMBOL, "quantity": 65}]

    manager._submit_rescue_exit(bracket, qty=65, prior_order_id="old-exit")

    assert order_manager.place_calls == []
    assert bracket.exit_order_id == "old-exit"
    assert bracket.exit_pending is True
    assert bracket.exit_state == BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
    assert "rescue_position_unavailable" in bracket.last_exit_error


def test_live_rescue_matches_exact_product_despite_opposing_position(monkeypatch):
    manager, order_manager, broker = _manager()
    bracket = _make_stale_exit(manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    broker.positions = [
        {"symbol": SYMBOL, "quantity": 65, "product": "MIS"},
        {"symbol": SYMBOL, "quantity": -65, "product": "NRML"},
    ]

    manager._submit_rescue_exit(bracket, qty=65, prior_order_id="old-exit")

    assert len(order_manager.place_calls) == 1
    rescue = order_manager.place_calls[0]
    assert rescue["quantity"] == 65
    assert rescue["side"] == "SELL"
    assert rescue["product"] == "MIS"
    assert bracket.exit_order_id == "rescue-1"


def test_cancel_unconfirmed_escalates_once_and_state_remains_latched() -> None:
    manager, _order_manager, _broker = _manager(cancel_confirms=False)
    bracket = _make_stale_exit(manager)
    events: list[tuple[str, dict[str, Any]]] = []
    manager.set_notifier(lambda event, payload: events.append((event, dict(payload))))

    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=time.time(),
    )
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=time.time() + 1.0,
    )

    assert bracket.exit_state == BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
    assert bracket.exit_pending is True
    assert [event for event, _ in events].count("EXIT_ESCALATED") == 1


def test_unresolved_exit_blocks_entries_but_never_blocks_protective_exit() -> None:
    manager, order_manager, _broker = _manager()
    _make_stale_exit(manager)

    result = order_manager.submit_trade_plan_result(SimpleNamespace(symbol=SYMBOL))
    assert result.accepted is False
    assert result.reason == "unresolved_exit_position"
    assert result.broker_attempted is False
    assert order_manager.submit_plan_calls == 0

    normal = order_manager.place_order(
        symbol=SYMBOL,
        side="BUY",
        quantity=65,
        order_type="MARKET",
        tag="runner_entry",
    )
    assert normal is None
    assert len(order_manager.place_calls) == 0

    protective = order_manager.place_order(
        symbol=SYMBOL,
        side="SELL",
        quantity=65,
        order_type="MARKET",
        tag="exit_HAR_entry1",
        check_risk=False,
    )
    assert protective == "rescue-1"
    assert len(order_manager.place_calls) == 1


def test_degraded_live_exchange_stop_blocks_entries_but_allows_psl_recovery(
    monkeypatch,
) -> None:
    manager, order_manager, _broker = _manager()
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    manager._exchange_protective_stop_enabled = True
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_degraded_reason = "broker_stop_status_unverified:UNKNOWN"

    assert manager.has_unresolved_exit()
    assert manager.get_first_unresolved_exit_bracket_id() == bracket.bracket_id

    # Fresh exposure fails closed before reaching the broker adapter.
    blocked_order_id = order_manager.place_order(
        symbol=SYMBOL,
        side="BUY",
        quantity=65,
        order_type="MARKET",
        tag="entry_new",
    )
    assert blocked_order_id is None
    assert order_manager.place_calls == []
    assert order_manager.submit_trade_plan(None) is None
    assert order_manager.submit_plan_calls == 0

    # The existing live bracket must still be able to restore broker protection.
    protective_id = order_manager.place_order(
        symbol=SYMBOL,
        side="SELL",
        quantity=65,
        order_type="SL",
        tag="psl_entry",
        intent="EXIT",
    )
    assert protective_id == "rescue-1"
    assert len(order_manager.place_calls) == 1

    bracket.exchange_stop_degraded_reason = "modify_budget_exhausted"
    assert manager.has_unresolved_exit() is False

    bracket.exchange_stop_degraded_reason = None
    assert manager.has_unresolved_exit() is False


def test_paper_bracket_stop_diagnostics_do_not_block_entries(monkeypatch) -> None:
    manager, _order_manager, _broker = _manager()
    monkeypatch.setattr(manager, "_is_live_execution", lambda: False)
    manager._exchange_protective_stop_enabled = True
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_degraded_reason = "broker_stop_status_unverified:UNKNOWN"
    assert manager.has_unresolved_exit() is False


def test_virtual_trailing_stop_is_monotonic_and_stays_below_market_for_long() -> None:
    manager, _order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.sl_trigger_price = 140.0
    bracket.last_ltp = 160.0

    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 150.03) is True
    assert bracket.sl_trigger_price == 150.05
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 149.0) is False
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 160.0) is False
    assert bracket.sl_trigger_price == 150.05


def test_live_entry_arms_one_canonical_exchange_stop(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-protected",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )

    manager.confirm_entry_fill("entry-protected", 150.0, 65)

    bracket = manager.get_bracket("entry-protected")
    assert bracket is not None
    assert len(order_manager.place_calls) == 1
    stop = order_manager.place_calls[0]
    assert stop["side"] == "SELL"
    assert stop["quantity"] == 65
    assert stop["order_type"] == "SL"
    assert stop["trigger_price"] == pytest.approx(140.0)
    assert 0.0 < float(stop["price"]) < 140.0
    assert stop["intent"] == "EXIT"
    assert stop["linked_entry_order_id"] == "entry-protected"
    assert stop["bracket_id"] == "entry-protected"
    assert bracket.exchange_stop_order_id == "rescue-1"
    assert bracket.exit_order_type is None  # submitted, not yet a filled exit
    assert "rescue-1" in bracket.linked_exit_order_ids

    broker.statuses["rescue-1"] = "COMPLETE"
    monkeypatch.setattr(
        manager, "_reconcile_exit_state", lambda *_args, **_kwargs: True
    )
    assert manager._prepare_exchange_stop_for_exit(
        bracket, reason="HARD_SL_BREACH", now=time.time()
    )
    assert bracket.exit_order_id == "rescue-1"
    assert bracket.exit_order_type == "SL"


@pytest.mark.parametrize("reported_status", ["REJECTED", "UNKNOWN", "OPEN PENDING"])
def test_exchange_stop_order_id_without_acceptance_is_not_armed(
    monkeypatch, reported_status: str
) -> None:
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None

    place = order_manager.place_order

    def broker_not_accepted(**kwargs: Any) -> str:
        order_id = place(**kwargs)
        broker.statuses[order_id] = reported_status
        return order_id

    monkeypatch.setattr(order_manager, "place_order", broker_not_accepted)
    assert manager._ensure_exchange_protective_stop(bracket) is False
    assert bracket.exchange_stop_order_id == "rescue-1"
    assert bracket.exchange_stop_degraded_reason is not None
    assert manager._ensure_exchange_protective_stop(bracket) is False
    assert len(order_manager.place_calls) == 1


def test_exchange_stop_checks_broker_quantity_before_arm(monkeypatch) -> None:
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None

    place = order_manager.place_order

    def broker_wrong_quantity(**kwargs: Any) -> str:
        order_id = place(**kwargs)
        broker.quantities[order_id] = 30
        return order_id

    monkeypatch.setattr(order_manager, "place_order", broker_wrong_quantity)
    assert manager._ensure_exchange_protective_stop(bracket) is False
    assert bracket.exchange_stop_degraded_reason == "broker_stop_quantity_mismatch"
    assert bracket.exchange_stop_order_id == "rescue-1"
    assert len(order_manager.place_calls) == 1
    broker.quantities["rescue-1"] = 65
    assert manager._ensure_exchange_protective_stop(bracket) is True
    assert bracket.exchange_stop_degraded_reason is None


def test_unrepresentable_low_premium_sl_does_not_submit_invalid_order(
    monkeypatch,
) -> None:
    manager, order_manager, _broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.sl_trigger_price = 0.05
    assert manager._ensure_exchange_protective_stop(bracket) is False
    assert bracket.exchange_stop_degraded_reason == "invalid_stop_limit_prices"
    assert order_manager.place_calls == []


def test_partial_tp1_rearms_exchange_stop_for_confirmed_residual(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-tp1",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-tp1", 150.0, 65)
    bracket = manager.get_bracket("entry-tp1")
    assert bracket is not None
    assert bracket.exchange_stop_order_id == "rescue-1"

    # TP1 cancels the full-size resting SL before submitting the partial exit.
    broker.statuses["rescue-1"] = "CANCELLED"
    outcome = manager._retire_exchange_protective_stop(bracket, reason="TP1")
    assert outcome == "cancelled"
    broker.positions = [{"symbol": SYMBOL, "quantity": 35, "product": "MIS"}]
    target = SimpleNamespace(name="TP1", quantity=30, executed=False)

    assert manager._resume_after_partial_target(
        bracket,
        target=target,
        residual_quantity=35,
        order_id="tp1-filled",
        status_payload={
            "status": "COMPLETE",
            "filled_quantity": 30,
            "average_price": 160.0,
        },
        requested_by="test",
    )
    assert bracket.remaining_quantity == 35
    assert target.executed
    assert bracket.exchange_stop_order_id == "rescue-2"
    assert len(order_manager.place_calls) == 2
    replacement = order_manager.place_calls[-1]
    assert replacement["order_type"] == "SL"
    assert replacement["quantity"] == 35
    assert replacement["side"] == "SELL"
    assert replacement["trigger_price"] == pytest.approx(150.0)
    assert manager._ensure_exchange_protective_stop(bracket)
    assert len(order_manager.place_calls) == 2


def test_exchange_stop_is_tightened_with_canonical_trailing_stop(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-trail",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-trail", 150.0, 65)
    bracket = manager.get_bracket("entry-trail")
    assert bracket is not None
    bracket.last_ltp = 160.0

    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 150.0) is True

    assert len(order_manager.modify_calls) == 1
    stop_id, changes = order_manager.modify_calls[0]
    assert stop_id == "rescue-1"
    assert changes["trigger_price"] == pytest.approx(150.0)
    assert 0.0 < float(changes["price"]) < 150.0


def test_exchange_stop_coalesces_small_ratchets(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_POINTS", "0.5")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_PCT", "0")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-coalesce",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-coalesce", 150.0, 65)
    bracket = manager.get_bracket("entry-coalesce")
    assert bracket is not None
    bracket.last_ltp = 160.0

    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 140.10) is True
    assert order_manager.modify_calls == []

    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 140.55) is True
    assert len(order_manager.modify_calls) == 1
    assert order_manager.modify_calls[0][1]["trigger_price"] == pytest.approx(140.55)
    assert bracket.exchange_stop_modify_count == 1


def test_exchange_stop_modification_budget_fails_safe_to_virtual_owner(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_POINTS", "0.05")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_PCT", "0")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_MAX_MODIFICATIONS", "1")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-budget",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-budget", 150.0, 65)
    bracket = manager.get_bracket("entry-budget")
    assert bracket is not None
    bracket.last_ltp = 160.0

    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 141.0) is True
    assert len(order_manager.modify_calls) == 1
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 142.0) is True
    assert len(order_manager.modify_calls) == 1
    assert bracket.exchange_stop_modify_count == 1
    assert bracket.exchange_stop_degraded_reason == "modify_budget_exhausted"


def test_stale_exchange_stop_skips_grace_and_uses_market_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-stale-stop",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-stale-stop", 150.0, 65)
    bracket = manager.get_bracket("entry-stale-stop")
    assert bracket is not None
    bracket.sl_trigger_price = 145.0
    bracket.exchange_stop_degraded_reason = "modify_failed"

    manager._fire_exits_batch(
        [
            (
                bracket,
                {
                    "qty": 65,
                    "price": 144.5,
                    "reason": "HARD_SL_BREACH prev=145.10 curr=144.50",
                },
            )
        ]
    )

    assert broker.cancel_calls == ["rescue-1"]
    assert len(order_manager.place_calls) == 2
    assert order_manager.place_calls[-1]["order_type"] == "MARKET"
    assert bracket.exchange_stop_order_id is None


def test_hard_stop_waits_for_exchange_stop_before_market_fallback(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_GRACE_SECONDS", "0.5")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-stop",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-stop", 150.0, 65)
    bracket = manager.get_bracket("entry-stop")
    assert bracket is not None

    manager._fire_exits_batch(
        [
            (
                bracket,
                {
                    "qty": 65,
                    "price": 139.5,
                    "reason": "HARD_SL_BREACH prev=140.10 curr=139.50",
                },
            )
        ]
    )

    assert len(order_manager.place_calls) == 1
    assert broker.cancel_calls == []
    assert bracket.exchange_stop_triggered_at is not None

    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": bracket.exit_reason},
        now=float(bracket.exchange_stop_triggered_at) + 1.0,
    )

    assert broker.cancel_calls == ["rescue-1"]
    assert len(order_manager.place_calls) == 2
    assert order_manager.place_calls[-1]["order_type"] == "MARKET"
    assert bracket.exchange_stop_order_id is None


def test_gap_through_stop_filled_during_grace_never_submits_competing_market_exit(
    monkeypatch,
) -> None:
    """A late broker SL fill wins over the virtual watchdog's market rescue."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_GRACE_SECONDS", "0.5")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-gap-stop",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-gap-stop", 150.0, 65)
    bracket = manager.get_bracket("entry-gap-stop")
    assert bracket is not None

    manager._fire_exits_batch(
        [
            (
                bracket,
                {
                    "qty": 65,
                    "price": 125.0,
                    "reason": "HARD_SL_BREACH gap_through_trigger",
                },
            )
        ]
    )
    assert len(order_manager.place_calls) == 1
    assert broker.cancel_calls == []
    triggered_at = bracket.exchange_stop_triggered_at
    assert triggered_at is not None

    original_status = broker.get_order_status

    def broker_order_status(order_id: str) -> dict[str, Any]:
        if order_id == "rescue-1" and broker.statuses[order_id] == "COMPLETE":
            return {
                "status": "COMPLETE",
                "quantity": 65,
                "filled_quantity": 65,
                "average_price": 132.0,
            }
        return original_status(order_id)

    monkeypatch.setattr(broker, "get_order_status", broker_order_status)
    broker.statuses["rescue-1"] = "COMPLETE"
    broker.positions = []
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": bracket.exit_reason},
        now=float(triggered_at) + 1.0,
    )

    assert len(order_manager.place_calls) == 1
    assert broker.cancel_calls == []
    assert bracket.exit_order_id == "rescue-1"


def test_gap_through_unconfirmed_cancel_never_submits_second_sell(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker(cancel_confirms=False)
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-gap-cancel",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-gap-cancel", 150.0, 65)
    bracket = manager.get_bracket("entry-gap-cancel")
    assert bracket is not None

    manager._fire_exits_batch(
        [
            (
                bracket,
                {"qty": 65, "price": 125.0, "reason": "HARD_SL_BREACH gap"},
            )
        ]
    )
    triggered_at = bracket.exchange_stop_triggered_at
    assert triggered_at is not None
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": bracket.exit_reason},
        now=float(triggered_at) + 10.0,
    )

    assert broker.cancel_calls == ["rescue-1"]
    assert len(order_manager.place_calls) == 1
    assert bracket.exchange_stop_order_id == "rescue-1"
    assert bracket.exchange_stop_degraded_reason is not None


def test_flat_reconcile_cancels_exchange_stop_before_unregister(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXCHANGE_PROTECTIVE_STOP_ENABLED", "true")
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-flat",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=150.0,
        sl=140.0,
        tp=175.0,
        activate_immediately=False,
    )
    manager.confirm_entry_fill("entry-flat", 150.0, 65)

    removed = manager.reconcile_symbol_flat(SYMBOL)

    assert removed == 1
    assert broker.cancel_calls == ["rescue-1"]
    assert manager.get_bracket("entry-flat") is None


@pytest.mark.parametrize("status", ["UNKNOWN", ""])
def test_flat_reconcile_recovers_confirmed_stop_when_status_unknown(
    status: str,
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    broker.statuses["filled-stop"] = status
    bracket.exchange_stop_order_id = "filled-stop"
    bracket.exit_order_id = "filled-stop"
    bracket.exit_state = BracketExitLifecycle.CLOSED.value
    bracket.exit_executed = True
    bracket.position_flat_confirmed = True
    bracket.remaining_quantity = 0
    bracket.close_source = "broker_fill"
    bracket.closed_at = time.time()
    bracket.exit_price = 120.30

    assert manager.reconcile_symbol_flat(SYMBOL) == 1
    assert manager.get_bracket("entry-1") is None
    assert broker.cancel_calls == []
    assert manager.reconcile_symbol_flat(SYMBOL) == 0


def test_ghost_cleanup_records_complete_exchange_stop_before_unregister(
    monkeypatch,
) -> None:
    """Proven same-order SL fill must reach bracket close/journal before ghost sweep."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    manager.confirm_entry_fill("entry-1", 150.0, 65)
    bracket.exchange_stop_order_id = "filled-stop"
    broker.statuses["filled-stop"] = "COMPLETE"
    broker.protective_order_fields["filled-stop"] = {
        "filled_quantity": 65,
        "average_price": 152.0,
    }
    broker.positions = []
    journal_events: list[str] = []
    original_log = manager._log_bracket_event

    def log_event(event_type, *args, **kwargs):
        journal_events.append(event_type)
        return original_log(event_type, *args, **kwargs)

    monkeypatch.setattr(manager, "_log_bracket_event", log_event)
    assert manager.reconcile_symbol_flat(SYMBOL, settle_filled_stop=True) == 1
    assert bracket.exit_executed is True
    assert bracket.exit_state == BracketExitLifecycle.CLOSED.value
    assert bracket.exit_price == 152.0
    assert "EXIT_FILLED" in journal_events
    assert "BRACKET_CLOSED" in journal_events
    assert manager.get_bracket("entry-1") is None
    assert manager.reconcile_symbol_flat(SYMBOL, settle_filled_stop=True) == 0


def test_ghost_cleanup_retains_protective_stop_without_complete_fill_evidence(
    monkeypatch,
) -> None:
    """A terminal status without fill quantity/price is not a journalled exit."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "unverified-stop"
    broker.statuses["unverified-stop"] = "COMPLETE"
    broker.positions = []
    assert manager.reconcile_symbol_flat(SYMBOL, settle_filled_stop=True) == 0
    assert manager.get_bracket("entry-1") is bracket
    assert bracket.exit_executed is False


def test_flat_reconcile_checks_broker_orderbook_when_history_returns_unknown(
    monkeypatch,
) -> None:
    """A confirmed exchange fill must not be cancelled repeatedly after history loss."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    broker.statuses["exchange-stop"] = "UNKNOWN"
    bracket.exchange_stop_order_id = "exchange-stop"
    monkeypatch.setattr(
        broker,
        "get_orders",
        lambda: [
            {
                "order_id": "exchange-stop",
                "status": "COMPLETE",
                "filled_quantity": 65,
                "average_price": 120.30,
            }
        ],
        raising=False,
    )

    assert manager.reconcile_symbol_flat(SYMBOL) == 1
    assert manager.get_bracket("entry-1") is None
    assert broker.cancel_calls == []


def test_flat_reconcile_recovers_stop_from_complete_broker_tradebook(
    monkeypatch,
) -> None:
    """An exact same-order full fill is safe to retire when history is UNKNOWN."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "filled-stop"
    bracket.exchange_stop_quantity = 65
    broker.statuses["filled-stop"] = "UNKNOWN"
    monkeypatch.setattr(
        broker,
        "get_order_trades",
        lambda _order_id: [
            {"order_id": "filled-stop", "trade_id": "t1", "quantity": 30},
            {"order_id": "filled-stop", "trade_id": "t2", "quantity": 35},
        ],
        raising=False,
    )

    assert manager.reconcile_symbol_flat(SYMBOL) == 1
    assert manager.get_bracket("entry-1") is None
    assert broker.cancel_calls == []


@pytest.mark.parametrize("trade_quantity", [0, 30, 64])
def test_flat_reconcile_never_assumes_partial_tradebook_fill(
    monkeypatch, trade_quantity: int
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "partial-stop"
    bracket.exchange_stop_quantity = 65
    broker.statuses["partial-stop"] = "UNKNOWN"
    monkeypatch.setattr(
        broker,
        "get_order_trades",
        lambda _order_id: [
            {"order_id": "partial-stop", "trade_id": "t1", "quantity": trade_quantity}
        ],
        raising=False,
    )

    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket


def test_open_stop_status_takes_priority_over_tradebook(
    monkeypatch,
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "open-stop"
    bracket.exchange_stop_quantity = 65
    broker.statuses["open-stop"] = "OPEN"
    monkeypatch.setattr(
        broker,
        "get_order_trades",
        lambda _order_id: [{"order_id": "open-stop", "trade_id": "t1", "quantity": 65}],
        raising=False,
    )

    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket


def test_prior_day_mis_stop_absent_from_live_broker_orders_can_retire(
    monkeypatch,
) -> None:
    """DAY stop is expired when yesterday's MIS trade is broker-flat."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    yesterday = time.time() - 86400
    bracket.created_at = yesterday
    bracket.entry_fill_ts = yesterday
    bracket.exchange_stop_order_id = "previous-day-stop"
    bracket.exchange_stop_quantity = 0  # Legacy persisted stop.
    broker.statuses["previous-day-stop"] = "UNKNOWN"
    broker.positions = []
    calls: list[bool] = []

    def get_orders(*, allow_cache_fallback: bool = True):
        calls.append(allow_cache_fallback)
        return []

    monkeypatch.setattr(broker, "get_orders", get_orders, raising=False)

    assert manager.reconcile_symbol_flat(SYMBOL) == 1
    assert manager.get_bracket("entry-1") is None
    assert broker.cancel_calls == []
    assert False in calls


@pytest.mark.parametrize(
    "unsafe", ["same_day", "overnight", "position_open", "unproven_book"]
)
def test_expired_day_stop_reconcile_requires_all_broker_and_age_proofs(
    monkeypatch, unsafe: str
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    yesterday = time.time() - 86400
    bracket.created_at = yesterday
    bracket.entry_fill_ts = yesterday
    bracket.exchange_stop_order_id = "previous-day-stop"
    bracket.exchange_stop_quantity = 0
    broker.statuses["previous-day-stop"] = "UNKNOWN"
    broker.positions = []
    if unsafe == "same_day":
        bracket.entry_fill_ts = time.time()
    elif unsafe == "overnight":
        bracket.product = "NRML"
    elif unsafe == "position_open":
        broker.positions = [{"symbol": SYMBOL, "quantity": 65}]

    def get_orders(*, allow_cache_fallback: bool = True):
        if unsafe == "unproven_book" and not allow_cache_fallback:
            raise RuntimeError("broker orderbook unavailable")
        return []

    monkeypatch.setattr(broker, "get_orders", get_orders, raising=False)
    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket


def test_unknown_history_does_not_override_live_stop_in_orderbook(
    monkeypatch,
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    broker.statuses["exchange-stop"] = "UNKNOWN"
    bracket.exchange_stop_order_id = "exchange-stop"
    monkeypatch.setattr(
        broker,
        "get_orders",
        lambda: [{"order_id": "exchange-stop", "status": "OPEN"}],
        raising=False,
    )

    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket
    assert broker.cancel_calls == ["exchange-stop"]


@pytest.mark.parametrize(
    "mismatch", ["wrong_exit_order", "not_broker_filled", "broker_reports_open"]
)
def test_flat_reconcile_never_clears_unproven_exchange_stop(
    mismatch: str,
) -> None:
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    broker.statuses["stop-unresolved"] = "UNKNOWN"
    bracket.exchange_stop_order_id = "stop-unresolved"
    bracket.exit_order_id = "stop-unresolved"
    bracket.exit_state = BracketExitLifecycle.CLOSED.value
    bracket.exit_executed = True
    bracket.position_flat_confirmed = True
    bracket.remaining_quantity = 0
    bracket.close_source = "broker_fill"
    bracket.closed_at = time.time()
    bracket.exit_price = 120.30
    if mismatch == "wrong_exit_order":
        bracket.exit_order_id = "different-exit"
    elif mismatch == "not_broker_filled":
        bracket.close_source = "local_state"
    else:
        broker.statuses["stop-unresolved"] = "OPEN"

    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket
    assert broker.cancel_calls == (
        ["stop-unresolved"] if mismatch == "broker_reports_open" else []
    )


def test_actual_fill_resynchronizes_trailing_watermarks() -> None:
    """Trailing has one authority (the tiered bracket math), so an actual fill
    must re-anchor the bracket's own watermarks — there is no second controller
    holding a stale entry anchor."""
    broker = _Broker()
    order_manager = _OrderManager(broker)
    manager = BracketManager(order_manager=order_manager)
    manager._running = False
    manager._watchdog_thread.join(timeout=1.0)
    manager.register_virtual_bracket(
        order_id="entry-fill",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
        activate_immediately=False,
    )

    manager.confirm_entry_fill("entry-fill", 102.0)
    bracket = manager.get_bracket("entry-fill")
    assert bracket is not None
    assert bracket.entry_price == 102.0
    assert bracket.highest_ltp == 102.0
    assert bracket.lowest_ltp == 102.0


@dataclass
class _AtrSnapshot:
    value: float
    fresh: bool = True

    def is_fresh(self, max_age_sec: float) -> bool:
        assert max_age_sec == 60.0
        return self.fresh


class _AtrProvider:
    def __init__(self, snapshot: _AtrSnapshot) -> None:
        self.snapshot = snapshot

    def get_atr(self, _symbol: str, fallback: float) -> _AtrSnapshot:
        assert fallback > 0
        return self.snapshot


def test_adaptive_trailing_honours_configured_activation_and_tick_size() -> None:
    updates: list[float] = []
    controller = AdaptiveTrailingController(
        symbol=SYMBOL,
        side="LONG",
        entry=100.0,
        sl_order_id="vsl-1",
        variety="virtual",
        spec=TrailingSpec(trail_by=2.0, step=0.05, activation=1.0),
        get_ltp=lambda _symbol: 100.0,
        modify_order=lambda _order_id, price: updates.append(price) or True,
        atr_provider=_AtrProvider(_AtrSnapshot(1.0)),
        journal=SimpleNamespace(set=lambda *_args, **_kwargs: None),
        atr_multiplier=1.0,
    )
    controller.current_sl = 90.0

    controller.on_tick({"ltp": 100.5})
    assert controller.trailing_active is False
    assert updates == []

    controller.on_tick({"ltp": 101.2})
    assert controller.trailing_active is True
    assert updates
    assert round(updates[-1] / 0.05) * 0.05 == updates[-1]


def test_stale_atr_degrades_to_bounded_fallback_instead_of_disabling_trailing() -> None:
    updates: list[float] = []
    controller = AdaptiveTrailingController(
        symbol=SYMBOL,
        side="LONG",
        entry=100.0,
        sl_order_id="vsl-2",
        variety="virtual",
        spec=TrailingSpec(trail_by=20.0, step=0.05, activation=0.3),
        get_ltp=lambda _symbol: 102.0,
        modify_order=lambda _order_id, price: updates.append(price) or True,
        atr_provider=_AtrProvider(_AtrSnapshot(1.0, fresh=False)),
        journal=SimpleNamespace(set=lambda *_args, **_kwargs: None),
        atr_multiplier=2.0,
    )
    controller.current_sl = 80.0
    controller.on_tick({"ltp": 102.0})

    assert controller.trailing_active is True
    assert updates
    assert 80.0 < updates[-1] < 102.0


def test_flat_fill_latency_defers_quietly_and_rescue_skips(monkeypatch, tmp_path):
    """2026-07-10 15:00 lifecycle: broker went FLAT while the exit order status
    still read OPEN PENDING (normal 1-3s propagation lag). Within the grace
    window the reconcile must defer at INFO (not WARNING), stamp
    _flat_nonterminal_since, and the stale-order rescue must SKIP instead of
    cancel-racing an already-filled order; once the status turns COMPLETE the
    bracket closes. Exactly one exit order end-to-end."""
    import logging

    from nifty_scalper_bot.execution.bracket_manager import BracketManager

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    status = {"value": "OPEN PENDING", "flat": False}
    orders: list = []

    class _OM:
        def place_reduce_only_exit(self, intent):
            orders.append("exit")
            return "EXIT-1"

        def place_order(self, **kwargs):
            orders.append("exit")
            return "EXIT-1"

        def get_order_status(self, _oid):
            return {
                "status": status["value"],
                "average_price": 102.90 if status["value"] == "COMPLETE" else None,
            }

    om = _OM()

    class _BrokerStub:
        def get_positions(self):
            if status["flat"]:
                return []
            return [{"symbol": "NFO:NIFTYLAT24200PE", "quantity": 65}]

        def get_order_status(self, oid):
            return om.get_order_status(oid)

    om._broker = _BrokerStub()
    class _Positions:
        def __init__(self):
            self.orders = {}
        def add_pending_order(self, order_id, symbol, side, qty, price, order_type, **kwargs):
            self.orders[str(order_id)] = dict(symbol=symbol, side=side, qty=qty, **kwargs)
        def bind_pending_order_id(self, provisional_order_id, final_order_id):
            self.orders[str(final_order_id)] = self.orders.pop(str(provisional_order_id))
        def remove_pending_order(self, order_id):
            self.orders.pop(str(order_id), None)
        def is_exit_converging(self, _symbol):
            return False
    om._positions = _Positions()
    bm = BracketManager(order_manager=om)
    bm._running = False
    bm._exit_reconcile_interval_seconds = 0.0
    bm._filled_position_sync_grace_seconds = 0.0
    try:
        bm.register_virtual_bracket(
            order_id="lat-1",
            symbol="NFO:NIFTYLAT24200PE",
            side="BUY",
            qty=65,
            price=103.30,
            sl=97.85,
            tp=115.45,
            activate_immediately=False,
        )
        bm.confirm_entry_fill("lat-1", 103.75)
        bracket = bm.get_bracket("lat-1")
        for px in (104.5, 106.8, 108.2, 102.95):
            bm.on_tick("NFO:NIFTYLAT24200PE", px)
        assert bracket.exit_pending is True and orders == ["exit"]

        # Broker flat, order status lagging: force the authoritative flat view
        # and the strict-live reconcile path (the branch production runs).
        status["flat"] = True
        monkeypatch.setattr(
            type(bm), "_position_flat_for_symbol", lambda self, s, **_kw: True
        )
        records: list = []

        class _Cap(logging.Handler):
            def emit(self, record):
                records.append(record)

        from nifty_scalper_bot.execution import bracket_core

        _prev_level = bracket_core.LOGGER.level
        bracket_core.LOGGER.setLevel(logging.INFO)
        bracket_core.LOGGER.addHandler(_Cap())
        try:
            result = bm._reconcile_exit_state(bracket, requested_by="watchdog")
        finally:
            bracket_core.LOGGER.setLevel(_prev_level)
            bracket_core.LOGGER.handlers = [
                h for h in bracket_core.LOGGER.handlers if not isinstance(h, _Cap)
            ]
        assert result is False
        assert bracket.flat_nonterminal_since_monotonic is not None
        assert bracket.flat_nonterminal_since_utc is not None
        lag_logs = [
            r for r in records if "EXIT_FLAT_BUT_ORDER_NOT_TERMINAL" in r.getMessage()
        ]
        assert lag_logs and all(r.levelno == logging.INFO for r in lag_logs), [
            (r.levelname, r.getMessage()[:60]) for r in lag_logs
        ]

        # Rescue must skip while flat inside the grace window (no cancel race).
        bm._rescue_stale_exit_order(
            bracket, order_id="EXIT-1", qty=65, status="OPEN PENDING"
        )
        assert orders == ["exit"]
        assert bracket.exit_in_progress is False

        # Status propagates -> closure completes with the real fill price.
        status["value"] = "COMPLETE"
        closed = bm._reconcile_exit_state(bracket, requested_by="watchdog")
        if not closed:  # strict-live filled handoff may need one follow-up pass
            closed = bm._reconcile_exit_state(bracket, requested_by="watchdog")
        assert closed is True
        assert bracket.exit_state == "CLOSED"
        assert orders == ["exit"]
    finally:
        bm._running = False


def test_flat_nonterminal_grace_expiry_invokes_rescue_without_reset(monkeypatch):
    manager, order_manager, broker = _manager()
    bracket = _make_stale_exit(manager)
    broker.positions = []
    manager._exit_fill_confirmation_grace_seconds = 10.0
    fake_time = {"value": 100.0}
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.canonical_bracket_manager.time.monotonic",
        lambda: fake_time["value"],
    )

    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN PENDING"
    )
    first_since = bracket.flat_nonterminal_since_monotonic
    assert first_since == 100.0
    assert broker.cancel_calls == []
    assert order_manager.place_calls == []

    fake_time["value"] = 105.0
    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN PENDING"
    )
    assert bracket.flat_nonterminal_since_monotonic == first_since
    assert broker.cancel_calls == []
    assert order_manager.place_calls == []

    fake_time["value"] = 111.0
    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN PENDING"
    )
    assert bracket.flat_nonterminal_since_monotonic == first_since
    assert broker.cancel_calls == ["old-exit"]
    assert order_manager.place_calls == []
    assert bracket.exit_state == BracketExitLifecycle.CLOSED.value


@pytest.mark.parametrize("failure", ["none", "exception"])
def test_unknown_position_truth_does_not_close_or_duplicate_exit(monkeypatch, failure):
    manager, order_manager, broker = _manager()
    bracket = _make_stale_exit(manager)
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    if failure == "none":
        monkeypatch.setattr(
            manager, "_authoritative_position_quantity", lambda _symbol: None
        )
    else:

        def _raise(_symbol):
            raise RuntimeError("broker unavailable")

        monkeypatch.setattr(manager, "_authoritative_position_quantity", _raise)

    result = manager._reconcile_exit_state(bracket, requested_by="watchdog")
    assert result is False
    assert bracket.exit_state != BracketExitLifecycle.CLOSED.value
    assert bracket.position_flat_confirmed is False

    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN PENDING"
    )
    assert broker.cancel_calls == []
    assert order_manager.place_calls == []
    assert manager.has_unresolved_exit() is True


def test_repeated_exit_triggers_are_idempotent_while_pending():
    manager, order_manager, broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.entry_status = "ACTIVE"
    bracket.last_ltp = 150.0
    bracket.previous_ltp = 150.0
    bracket.sl_trigger_price = 149.0

    # Simulate repeated triggers before the 10 ms timeout. Real test
    # execution can exceed that interval and legitimately rescue an exit.
    now = time.time()
    for _ in range(4):
        manager._process_exit_state(
            bracket,
            {"qty": 65, "reason": "HARD_SL_BREACH"},
            now=now,
        )

    assert len(order_manager.place_calls) == 1
    assert broker.cancel_calls == []
    assert bracket.exit_order_id == "rescue-1"
    assert bracket.remaining_quantity == 65

    # Once stale, cancel the first order before submitting its replacement.
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "HARD_SL_BREACH"},
        now=now + manager._exit_open_order_timeout_seconds + 0.001,
    )
    assert broker.cancel_calls == ["rescue-1"]
    assert broker.statuses["rescue-1"] == "CANCELLED"
    assert len(order_manager.place_calls) == 2
    assert bracket.exit_order_id == "rescue-2"
    assert broker.statuses["rescue-2"] == "OPEN"


def test_bracket_flat_nonterminal_timing_round_trips_without_monotonic(tmp_path):
    from nifty_scalper_bot.execution.bracket_core import BracketState

    state = BracketState(
        entry_order_id="entry-persist",
        symbol=SYMBOL,
        side="BUY",
        quantity=65,
        entry_price=100.0,
        sl_trigger_price=90.0,
        tp_trigger_price=120.0,
    )
    state.flat_nonterminal_since_monotonic = 123.45
    state.flat_nonterminal_since_utc = "2026-07-11T10:00:00+00:00"
    payload = state.to_dict()
    assert payload["flat_nonterminal_since_utc"] == state.flat_nonterminal_since_utc
    assert "flat_nonterminal_since_monotonic" not in payload

    manager, _, _ = _manager()
    restored = manager._decode_restored_bracket("entry-persist", payload)
    assert restored.flat_nonterminal_since_utc == "2026-07-11T10:00:00+00:00"
    assert restored.flat_nonterminal_since_monotonic is None


def test_simultaneous_entry_callbacks_arm_only_one_exchange_stop(monkeypatch) -> None:
    from threading import Event, Thread

    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    entered = Event()
    release = Event()
    submitted: list[str] = []

    def slow_place(**kwargs: Any) -> str:
        entered.set()
        assert release.wait(2.0)
        submitted.append(kwargs["order_type"])
        return f"broker-stop-{len(submitted)}"

    monkeypatch.setattr(order_manager, "place_order", slow_place)
    first = Thread(target=manager._ensure_exchange_protective_stop, args=(bracket,))
    first.start()
    try:
        assert entered.wait(1.0)
        second = Thread(
            target=manager._ensure_exchange_protective_stop, args=(bracket,)
        )
        second.start()
        time.sleep(0.05)
    finally:
        release.set()
    first.join(timeout=2.0)
    second.join(timeout=2.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert submitted == ["SL"]
    assert bracket.exchange_stop_order_id == "broker-stop-1"


def test_escalation_never_sends_second_market_order_without_confirmed_cancel() -> None:
    manager, order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.exit_pending = True
    manager._exit_force_market_on_escalation = True

    with manager._lock:
        manager._escalate_exit_locked(bracket, "stale_exit")

    assert broker.cancel_calls == ["old-exit"]
    assert order_manager.place_calls == []
    assert bracket.exit_order_id == "old-exit"


def test_escalation_replaces_a_confirmed_cancel_once() -> None:
    manager, order_manager, broker = _manager(cancel_confirms=True)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.exit_pending = True
    manager._exit_force_market_on_escalation = True

    with manager._lock:
        manager._escalate_exit_locked(bracket, "stale_exit")

    assert broker.cancel_calls == ["old-exit"]
    assert len(order_manager.place_calls) == 1
    assert order_manager.place_calls[0]["order_type"] == "MARKET"
    assert order_manager.place_calls[0]["intent"] == "EXIT"


def test_closed_exchange_filled_bracket_never_submits_second_exit() -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "filled-broker-stop"
    bracket.exchange_stop_order_id = "filled-broker-stop"
    bracket.remaining_quantity = 0
    bracket.exit_executed = True
    bracket.exit_state = BracketExitLifecycle.CLOSED.value

    result = manager.submit_exit_order(
        symbol=SYMBOL,
        qty=65,
        reason="WATCHDOG_HARD_SL",
        bracket_id="entry-1",
        preferred_order_type="MARKET",
    )

    assert result.accepted is False
    assert result.status == "already_closed"
    assert order_manager.place_calls == []


def test_exchange_stop_cannot_be_loosened_by_stale_virtual_trail() -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_trigger_price = 150.0
    bracket.exchange_stop_limit_price = 142.50
    bracket.sl_trigger_price = 145.0

    assert manager._sync_exchange_protective_stop(bracket) is False

    assert bracket.exchange_stop_trigger_price == 150.0
    assert order_manager.modify_calls == []


def test_parallel_virtual_ratchets_preserve_latest_broker_stop(monkeypatch) -> None:
    from threading import Event, Thread

    manager, order_manager, broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_trigger_price = 140.0
    bracket.exchange_stop_limit_price = 133.0
    bracket.sl_trigger_price = 145.0
    broker.statuses["protect-1"] = "TRIGGER PENDING"
    broker.quantities["protect-1"] = 65
    broker.protective_order_fields["protect-1"] = {
        "order_id": "protect-1",
        "tradingsymbol": SYMBOL.removeprefix("NFO:"),
        "exchange": "NFO",
        "transaction_type": "SELL",
        "product": "MIS",
        "order_type": "SL",
        "pending_quantity": 65,
        "filled_quantity": 0,
        "trigger_price": 140.0,
        "price": 133.0,
    }
    entered = Event()
    release = Event()
    acknowledged: list[float] = []

    def delayed_modify(order_id: str, **changes: Any) -> bool:
        assert order_id == "protect-1"
        trigger = float(changes["trigger_price"])
        if trigger == 145.0:
            entered.set()
            assert release.wait(2.0)
        acknowledged.append(trigger)
        # Return from modify only after exchange orderbook fields match the
        # acknowledged trigger; the serialized second ratchet needs proof.
        broker.protective_order_fields[order_id]["trigger_price"] = trigger
        broker.protective_order_fields[order_id]["price"] = changes["price"]
        return True

    monkeypatch.setattr(order_manager, "modify_order", delayed_modify)
    first = Thread(target=manager._sync_exchange_protective_stop, args=(bracket,))
    first.start()
    try:
        assert entered.wait(1.0)
        bracket.sl_trigger_price = 150.0
        second = Thread(target=manager._sync_exchange_protective_stop, args=(bracket,))
        second.start()
        # Without serialization, the new stop can acknowledge before the old.
        time.sleep(0.05)
    finally:
        release.set()
    first.join(timeout=2.0)
    second.join(timeout=2.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert acknowledged == [145.0, 150.0]
    assert bracket.exchange_stop_trigger_price == 150.0
    assert bracket.exchange_stop_modify_count == 2


def test_fallback_trail_reprices_the_existing_exchange_stop(monkeypatch) -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_trigger_price = 140.0
    bracket.exchange_stop_limit_price = 133.0
    bracket.last_ltp = 160.0
    bracket.trailing_config["breakeven_activation_r"] = 0.20
    manager._exit_quotes[SYMBOL] = (160.0, 160.10, time.time())
    monkeypatch.setattr(manager, "_get_current_atr", lambda _symbol: 3.0)

    assert manager._apply_trailing_math(bracket) is True

    assert len(order_manager.modify_calls) == 1
    order_id, changes = order_manager.modify_calls[0]
    assert order_id == "protect-1"
    assert changes["trigger_price"] == bracket.sl_trigger_price
    assert changes["trigger_price"] > 140.0
    assert bracket.exchange_stop_trigger_price == bracket.sl_trigger_price


def test_breakeven_transition_reprices_exchange_protection() -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_trigger_price = 140.0
    bracket.exchange_stop_limit_price = 133.0
    bracket.last_ltp = 160.0

    manager._move_sl_to_breakeven(bracket)

    assert bracket.sl_trigger_price == 150.0
    assert order_manager.modify_calls[0][0] == "protect-1"
    assert order_manager.modify_calls[0][1]["trigger_price"] == 150.0
    assert bracket.exchange_stop_trigger_price == 150.0


def test_manual_trail_update_reprices_exchange_protection() -> None:
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_trigger_price = 140.0
    bracket.exchange_stop_limit_price = 133.0
    bracket.last_ltp = 160.0

    manager.update_trailing_sl(SYMBOL, 150.0)

    assert bracket.sl_trigger_price == 150.0
    assert bracket.trail_revision == 1
    assert order_manager.modify_calls[0][0] == "protect-1"
    assert order_manager.modify_calls[0][1]["trigger_price"] == 150.0


def test_exchange_stop_pending_modify_does_not_issue_another_ratchet(
    monkeypatch,
) -> None:
    """A broker MODIFY PENDING acknowledgement is not a settled SL amendment."""
    manager, order_manager, _broker = _manager()
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exchange_stop_order_id = "protect-1"
    bracket.exchange_stop_quantity = 65
    bracket.exchange_stop_trigger_price = 140.0
    bracket.exchange_stop_limit_price = 133.0
    bracket.exchange_stop_degraded_reason = (
        "broker_stop_status_unverified:MODIFY PENDING"
    )
    bracket.sl_trigger_price = 150.0
    confirmed_stop = {
        "order_id": "protect-1",
        "status": "TRIGGER PENDING",
        "quantity": 65,
        "pending_quantity": 65,
        "filled_quantity": 0,
        "tradingsymbol": SYMBOL.removeprefix("NFO:"),
        "exchange": "NFO",
        "transaction_type": "SELL",
        "product": bracket.product,
        "order_type": "SL",
        "trigger_price": 140.0,
        "price": 133.0,
    }
    statuses = iter(
        [
            {"status": "MODIFY PENDING", "quantity": 65},
            confirmed_stop,
        ]
    )
    monkeypatch.setattr(
        manager,
        "_get_broker_order_status",
        lambda _order_id: next(statuses, confirmed_stop),
    )

    assert manager._sync_exchange_protective_stop(bracket) is False
    assert order_manager.modify_calls == []
    assert bracket.exchange_stop_trigger_price == 140.0
    assert bracket.exchange_stop_degraded_reason is not None

    # Once the broker order is again confirmed resident, a new ratchet may be
    # sent to the *same* order. The existing reconciliation path owns the ack.
    manager._sync_exchange_protective_stop(bracket)
    assert [call[0] for call in order_manager.modify_calls] == ["protect-1"]


def test_prior_day_stop_404_avoids_obsolete_order_history(monkeypatch) -> None:
    """Fresh broker-flat + current-day orderbook replaces prior-day 404 polling."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    yesterday = time.time() - 86400
    bracket.created_at = yesterday
    bracket.entry_fill_ts = yesterday
    bracket.exchange_stop_order_id = "2110254055325884416"
    broker.positions = []
    status_calls: list[str] = []
    orderbook_calls: list[bool] = []

    def stale_status(order_id: str) -> dict[str, Any]:
        status_calls.append(order_id)
        raise RuntimeError("Zerodha 404: Couldn't find that order_id")

    def fresh_orders(*, allow_cache_fallback: bool = True) -> list[dict[str, Any]]:
        orderbook_calls.append(allow_cache_fallback)
        return []

    monkeypatch.setattr(broker, "get_order_status", stale_status)
    monkeypatch.setattr(broker, "get_orders", fresh_orders, raising=False)

    assert manager.reconcile_symbol_flat(SYMBOL) == 1
    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is None
    assert orderbook_calls == [False]
    assert status_calls == []
    assert broker.cancel_calls == []


@pytest.mark.parametrize(
    "unsafe",
    ["same_day", "nrml", "position_open", "book_contains_stop", "book_unavailable"],
)
def test_prior_day_404_reconcile_fails_closed_without_full_proof(
    monkeypatch, unsafe: str
) -> None:
    """Never retire a stop based solely on a per-order 404 or the trade ledger."""
    manager, _order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    yesterday = time.time() - 86400
    bracket.created_at = yesterday
    bracket.entry_fill_ts = yesterday
    bracket.exchange_stop_order_id = "old-stop"
    broker.positions = []
    if unsafe == "same_day":
        bracket.created_at = time.time()
    elif unsafe == "nrml":
        bracket.product = "NRML"
    elif unsafe == "position_open":
        broker.positions = [{"symbol": SYMBOL, "quantity": 65}]

    status_calls: list[str] = []

    def stale_status(order_id: str) -> dict[str, Any]:
        status_calls.append(order_id)
        raise RuntimeError("Zerodha 404: Couldn't find that order_id")

    def fresh_orders(*, allow_cache_fallback: bool = True) -> list[dict[str, Any]]:
        if unsafe == "book_unavailable":
            raise RuntimeError("Broker orderbook unavailable")
        if unsafe == "book_contains_stop":
            return [{"order_id": "old-stop", "status": "OPEN"}]
        return []

    monkeypatch.setattr(broker, "get_order_status", stale_status)
    monkeypatch.setattr(broker, "get_orders", fresh_orders, raising=False)

    assert manager.reconcile_symbol_flat(SYMBOL) == 0
    assert manager.get_bracket("entry-1") is bracket
    assert status_calls == (
        ["old-stop", "old-stop"] if unsafe == "book_contains_stop" else ["old-stop"]
    )
    assert broker.cancel_calls == (
        ["old-stop"] if unsafe == "book_contains_stop" else []
    )


def test_unknown_broker_stop_status_never_cancels_exchange_protection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    stop_id = bracket.exchange_stop_order_id

    def unavailable(*_args: Any) -> None:
        raise RuntimeError("broker readback outage")

    monkeypatch.setattr(broker, "get_order_status", unavailable)
    monkeypatch.setattr(broker, "get_orders", unavailable, raising=False)
    assert (
        manager._retire_exchange_protective_stop(bracket, reason="PROFIT_TARGET")
        == "unresolved"
    )
    assert broker.cancel_calls == []
    assert bracket.exchange_stop_order_id == stop_id
    assert bracket.exchange_stop_degraded_reason is not None
    assert manager.has_unresolved_exit()


def test_confirming_stop_modify_observes_unverified_state_until_broker_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, order_manager, _broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    bracket.sl_trigger_price = 145.0
    seen: list[str | None] = []

    def readback(_bracket: Any) -> bool:
        seen.append(bracket.exchange_stop_degraded_reason)
        return False

    monkeypatch.setattr(manager, "_confirm_exchange_protective_stop", readback)
    assert not manager._sync_exchange_protective_stop(bracket)
    assert len(order_manager.modify_calls) == 1
    assert seen == ["broker_stop_modify_unverified"]
    assert bracket.exchange_stop_degraded_reason == "broker_stop_modify_unverified"
    assert not manager._sync_exchange_protective_stop(bracket)
    assert len(order_manager.modify_calls) == 1


def test_prebroker_exit_rejection_rearms_stop_and_backoff_preserves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    broker.positions = [{"symbol": SYMBOL, "quantity": 65, "product": "MIS"}]
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    original_stop = bracket.exchange_stop_order_id
    assert original_stop is not None

    def current_orders() -> list[dict[str, Any]]:
        return [
            {
                "order_id": order_id,
                "tradingsymbol": SYMBOL.removeprefix("NFO:"),
                "status": status,
                "product": "MIS",
                "transaction_type": "SELL",
            }
            for order_id, status in broker.statuses.items()
            if order_id.startswith("rescue-")
        ]

    monkeypatch.setattr(broker, "get_orders", current_orders, raising=False)

    def prebroker_reject(**_kwargs: Any) -> SimpleNamespace:
        order_manager._last_order_decision = {"broker_attempted": False}
        return SimpleNamespace(
            accepted=False,
            order_id=None,
            retryable=True,
            error_type="local_guard",
            error_message="prebroker rejection",
            status="REJECTED",
            broker_payload=None,
        )

    monkeypatch.setattr(manager, "submit_exit_order", prebroker_reject)
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "PROFIT_TARGET"},
        now=time.time(),
    )
    assert original_stop in broker.cancel_calls
    assert bracket.exchange_stop_order_id is not None
    assert bracket.exchange_stop_order_id != original_stop
    assert bracket.exchange_stop_degraded_reason is None
    cancel_count = len(broker.cancel_calls)
    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "PROFIT_TARGET"},
        now=time.time(),
    )
    assert len(broker.cancel_calls) == cancel_count


def test_rearmed_stop_fill_during_exit_retry_backoff_is_reconciled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    stop_id = bracket.exchange_stop_order_id
    assert stop_id is not None
    bracket.exit_state = BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
    bracket.next_exit_attempt_at = time.time() + 60.0
    broker.statuses[stop_id] = "COMPLETE"
    broker.positions = []

    manager._process_exit_state(
        bracket,
        {"qty": 65, "reason": "PROFIT_TARGET"},
        now=time.time(),
    )

    assert bracket.exit_order_id == stop_id
    assert broker.cancel_calls == []
    assert len(order_manager.place_calls) == 1


def test_pending_exchange_stop_ratchet_reconciles_without_duplicate_modification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broker MODIFY PENDING is not proof, but must converge once accepted."""
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    stop_id = bracket.exchange_stop_order_id
    assert stop_id is not None
    assert bracket.exchange_stop_degraded_reason is None

    original_modify = order_manager.modify_order

    def pending_modify(order_id: str, **kwargs: Any) -> bool:
        accepted = original_modify(order_id, **kwargs)
        broker.statuses[order_id] = "MODIFY PENDING"
        return accepted

    monkeypatch.setattr(order_manager, "modify_order", pending_modify)
    bracket.last_ltp = 160.0
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 150.0)
    assert bracket.sl_trigger_price == pytest.approx(150.0)
    assert bracket.exchange_stop_degraded_reason == (
        "broker_stop_status_unverified:MODIFY PENDING"
    )
    assert len(order_manager.modify_calls) == 1
    trail = bracket.trailing_config["trail_history"]
    assert len(trail) == 1
    assert trail[0]["old_sl"] == pytest.approx(140.0)
    assert trail[0]["new_sl"] == pytest.approx(150.0)
    assert trail[0]["broker_confirmed"] is False

    # Repeated ratchet attempts must never create another modification
    # while the broker has not settled the first one.
    assert not manager._sync_exchange_protective_stop(bracket)
    assert len(order_manager.modify_calls) == 1

    broker.statuses[stop_id] = "TRIGGER PENDING"
    assert manager._confirm_exchange_protective_stop(bracket)
    assert bracket.exchange_stop_degraded_reason is None
    assert bracket.trailing_config["trail_history"][-1]["broker_confirmed"] is True
    assert bracket.exchange_stop_modify_count == 1
    assert len(order_manager.modify_calls) == 1


def test_persisted_bracket_contains_bounded_trailing_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _, _ = _manager()
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.last_ltp = 160.0
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 150.0)
    serialized = bracket.to_dict()
    record = serialized["trailing_config"]["trail_history"][0]
    assert record["new_sl"] == pytest.approx(150.0)
    assert record["revision"] == 1
    assert record["exchange_order_id"] is None


def test_unsettled_broker_trigger_readback_blocks_competing_ratchets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not stack stop modifications while the broker still has old geometry.

    Zerodha can report TRIGGER PENDING with the previous trigger even after
    acknowledging a modify request; status alone cannot prove the ratchet.
    """
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    stop_id = bracket.exchange_stop_order_id
    assert stop_id is not None
    broker.statuses[stop_id] = "TRIGGER PENDING"

    # Broker accepts the request, but the orderbook still shows old 140 SL.
    def delayed_modify(order_id: str, **kwargs: Any) -> bool:
        order_manager.modify_calls.append((str(order_id), dict(kwargs)))
        return True

    monkeypatch.setattr(order_manager, "modify_order", delayed_modify)
    bracket.last_ltp = 160.0
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 150.0)
    assert len(order_manager.modify_calls) == 1
    assert bracket.exchange_stop_degraded_reason == "broker_stop_trigger_mismatch"
    assert manager.has_unresolved_exit()

    # A second virtual improvement is allowed, but NOT another broker request
    # until the first orderbook trigger/limit has been independently verified.
    bracket.last_ltp = 165.0
    assert manager._virtual_modify_sl(bracket.virtual_sl_id, 152.0)
    assert len(order_manager.modify_calls) == 1
    history = bracket.trailing_config["trail_history"]
    statuses = [row["broker_confirmed"] for row in history]
    assert statuses == [False, False]

    # Broker eventually catches up to the first order modification.
    first = order_manager.modify_calls[0][1]
    broker.protective_order_fields[stop_id]["trigger_price"] = first["trigger_price"]
    broker.protective_order_fields[stop_id]["price"] = first["price"]
    assert manager._confirm_exchange_protective_stop(bracket)
    assert bracket.exchange_stop_degraded_reason is None
    assert bracket.trailing_config["trail_history"][0]["broker_confirmed"] is True
    assert bracket.trailing_config["trail_history"][1]["broker_confirmed"] is False

    # Only after proof can the later desired stop be submitted.
    manager._sync_exchange_protective_stop(bracket)
    assert len(order_manager.modify_calls) == 2
    second = order_manager.modify_calls[1][1]
    broker.protective_order_fields[stop_id]["trigger_price"] = second["trigger_price"]
    broker.protective_order_fields[stop_id]["price"] = second["price"]
    assert manager._confirm_exchange_protective_stop(bracket)
    assert all(
        record["broker_confirmed"]
        for record in bracket.trailing_config["trail_history"]
    )


def test_failed_stop_modify_reconciles_broker_before_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed client response can still represent an in-flight broker amend."""
    manager, order_manager, broker = _manager()
    manager._exchange_protective_stop_enabled = True
    monkeypatch.setattr(manager, "_is_live_execution", lambda: True)
    monkeypatch.setattr(manager, "save_state", lambda: None)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    assert manager._ensure_exchange_protective_stop(bracket)
    stop_id = bracket.exchange_stop_order_id
    assert stop_id is not None
    bracket.last_ltp = 160.0
    bracket.sl_trigger_price = 145.0

    original_modify = order_manager.modify_order
    attempts: list[str] = []

    def uncertain_modify(order_id: str, **changes: Any) -> bool:
        attempts.append(str(order_id))
        if len(attempts) == 1:
            return False  # Broker acceptance was not demonstrated either way.
        return original_modify(order_id, **changes)

    monkeypatch.setattr(order_manager, "modify_order", uncertain_modify)
    assert not manager._sync_exchange_protective_stop(bracket)
    assert bracket.exchange_stop_degraded_reason == "modify_failed"
    assert attempts == [stop_id]

    # Pending orderbook evidence must NOT authorize a competing modify.
    broker.statuses[stop_id] = "MODIFY PENDING"
    assert not manager._sync_exchange_protective_stop(bracket)
    assert attempts == [stop_id]
    assert bracket.exchange_stop_degraded_reason is not None

    # Only a fully verified old broker stop may be amended again.
    broker.statuses[stop_id] = "TRIGGER PENDING"
    assert manager._sync_exchange_protective_stop(bracket)
    assert attempts == [stop_id, stop_id]
    assert bracket.exchange_stop_trigger_price == pytest.approx(145.0)
    assert bracket.exchange_stop_degraded_reason is None


def test_escalation_market_exit_uses_broker_residual_after_partial_fill() -> None:
    """After cancellation, 35 held contracts must never generate a 65 SELL."""
    manager, order_manager, broker = _manager(cancel_confirms=True)
    broker.positions = [{"symbol": SYMBOL, "quantity": 35}]
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.exit_pending = True
    manager._exit_force_market_on_escalation = True

    with manager._lock:
        manager._escalate_exit_locked(bracket, "partial_exit_then_cancel")

    assert broker.cancel_calls == ["old-exit"]
    assert len(order_manager.place_calls) == 1
    assert order_manager.place_calls[0]["order_type"] == "MARKET"
    assert order_manager.place_calls[0]["quantity"] == 35


@pytest.mark.parametrize("position_quantity", [-30, None])
def test_escalation_never_sells_if_position_direction_or_snapshot_unknown(
    position_quantity: int | None,
) -> None:
    """An opposite position or missing position proof must fail closed."""
    manager, order_manager, broker = _manager(cancel_confirms=True)
    if position_quantity is None:
        broker.positions = None
    else:
        broker.positions = [{"symbol": SYMBOL, "quantity": position_quantity}]
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.exit_pending = True
    manager._exit_force_market_on_escalation = True

    with manager._lock:
        manager._escalate_exit_locked(bracket, "unproven_residual")

    assert broker.cancel_calls == ["old-exit"]
    assert order_manager.place_calls == []


def test_stale_rescue_does_not_close_filled_order_with_broker_residual() -> None:
    """Rescue must use canonical fill reconciliation, not COMPLETE alone."""
    manager, order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_pending = True
    broker.positions = [{"symbol": SYMBOL, "quantity": 35}]

    def filled_during_cancel(order_id: str, **_kwargs: Any) -> bool:
        broker.cancel_calls.append(str(order_id))
        broker.statuses[str(order_id)] = "COMPLETE"
        return True

    broker.cancel_order = filled_during_cancel
    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN"
    )

    assert bracket.exit_state != BracketExitLifecycle.CLOSED.value
    assert bracket.remaining_quantity > 0
    assert bracket.exit_pending is True
    assert bracket.position_flat_confirmed is False
    assert order_manager.place_calls == []


def test_stale_rescue_replacement_uses_signed_residual_after_cancel() -> None:
    manager, order_manager, broker = _manager(cancel_confirms=True)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_pending = True
    broker.positions = [{"symbol": SYMBOL, "quantity": 35}]

    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN"
    )

    assert broker.cancel_calls == ["old-exit"]
    assert len(order_manager.place_calls) == 1
    assert order_manager.place_calls[0]["quantity"] == 35
    assert bracket.remaining_quantity == 35


@pytest.mark.parametrize("broker_quantity", [-30, None])
def test_stale_rescue_never_sells_opposite_or_unknown_broker_position(
    broker_quantity: int | None,
) -> None:
    manager, order_manager, broker = _manager(cancel_confirms=True)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_pending = True
    broker.positions = (
        None
        if broker_quantity is None
        else [{"symbol": SYMBOL, "quantity": broker_quantity}]
    )

    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN"
    )

    assert broker.cancel_calls == ["old-exit"]
    assert order_manager.place_calls == []
    assert bracket.exit_pending is True
    assert bracket.position_flat_confirmed is False


def test_stale_rescue_broker_status_error_does_not_lock_exit_in_progress(
    monkeypatch,
) -> None:
    manager, order_manager, broker = _manager(cancel_confirms=True)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_pending = True

    def fail_status(_order_id: str) -> str:
        raise RuntimeError("temporary broker status outage")

    monkeypatch.setattr(manager, "_wait_for_cancel_or_fill", fail_status)
    # The independent escalation readback must also be unavailable.
    # If it authoritatively returns CANCELLED, a residual-sized replacement
    # is permitted and this is no longer an unconfirmed-cancel scenario.
    monkeypatch.setattr(manager, "_get_broker_order_status", fail_status)
    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN"
    )
    assert bracket.exit_in_progress is False
    assert bracket.exit_pending is True
    assert order_manager.place_calls == []


def test_flat_broker_does_not_close_while_old_exit_cancel_unconfirmed() -> None:
    """A flat snapshot cannot retire an unresolved active reducing order."""
    manager, order_manager, broker = _manager(cancel_confirms=False)
    bracket = manager.get_bracket("entry-1")
    assert bracket is not None
    bracket.exit_order_id = "old-exit"
    bracket.pending_exit_order_id = "old-exit"
    bracket.exit_pending = True
    broker.positions = []
    manager._exit_fill_confirmation_grace_seconds = 0.0

    manager._rescue_stale_exit_order(
        bracket, order_id="old-exit", qty=65, status="OPEN"
    )

    assert bracket.exit_pending is True
    assert bracket.exit_state != BracketExitLifecycle.CLOSED.value
    assert bracket.exit_order_id == "old-exit"
    assert bracket.position_flat_confirmed is False
    assert order_manager.place_calls == []
