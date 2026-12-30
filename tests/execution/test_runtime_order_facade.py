from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import nifty_scalper_bot.execution as execution
from nifty_scalper_bot.execution import order_manager, order_manager_core
from nifty_scalper_bot.execution.native_entry_gate import NO_BLOCK
from nifty_scalper_bot.execution.runtime_order_manager import RuntimeOrderManager
from nifty_scalper_bot.risk.cost_model import (
    cost_half_spread_for_buy_entry,
    evaluate_net_reward_risk,
)


class _Logger:
    def debug(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def critical(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def error(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _Provider:
    def __init__(self, unresolved: bool = True) -> None:
        self.unresolved = unresolved

    def has_unresolved_exit(self) -> bool:
        return self.unresolved

    def get_first_unresolved_exit_bracket_id(self) -> str:
        return "entry-1"


def _manager(provider: Any | None = None) -> RuntimeOrderManager:
    manager = object.__new__(RuntimeOrderManager)
    manager._execution_mode = "SHADOW"
    manager._logger = _Logger()
    manager._last_order_decision = {}
    manager._unresolved_exit_provider = provider
    manager._unresolved_exit_guard_installed = provider is not None
    return manager


def test_operator_controls_are_native_runtime_methods() -> None:
    for name in (
        "emergency_stop",
        "engage_kill_switch",
        "kill_switch",
        "cancel_pending_orders",
        "cancel_all_open_orders",
        "cancel_non_protective_orders",
        "flatten_all",
        "flatten_positions",
        "close_all_positions",
    ):
        method = getattr(RuntimeOrderManager, name)
        assert method.__module__ == "nifty_scalper_bot.execution.runtime_order_manager"
    assert not hasattr(RuntimeOrderManager, "_operator_control_patch")


def test_public_order_import_has_one_stable_runtime_identity() -> None:
    assert order_manager.OrderManager is RuntimeOrderManager
    assert execution.OrderManager is RuntimeOrderManager
    assert issubclass(RuntimeOrderManager, order_manager_core.OrderManager)
    assert not hasattr(order_manager, "LegacyOrderManager")
    assert RuntimeOrderManager.submit_trade_plan_result.__module__ == (
        "nifty_scalper_bot.execution.runtime_order_manager"
    )
    assert RuntimeOrderManager._update_from_response.__module__ == (
        "nifty_scalper_bot.execution.runtime_order_manager"
    )
    assert not hasattr(RuntimeOrderManager, "_canonical_entry_recovery_installed")


def test_importing_package_does_not_replace_order_methods() -> None:
    before = order_manager.OrderManager.submit_trade_plan_result
    imported = importlib.import_module("nifty_scalper_bot.execution")
    assert imported.OrderManager is order_manager.OrderManager
    assert order_manager.OrderManager.submit_trade_plan_result is before


def test_native_gate_blocks_new_entry_without_calling_base_engine() -> None:
    manager = _manager(_Provider(True))
    result = RuntimeOrderManager.submit_trade_plan_result(
        manager,
        SimpleNamespace(symbol="NFO:NIFTY26JUN24000CE"),
    )
    assert result.accepted is False
    assert result.reason == "unresolved_exit_position"
    assert result.broker_attempted is False
    assert manager._last_order_decision["bracket_id"] == "entry-1"


def test_native_gate_allows_protective_exit_but_blocks_normal_order() -> None:
    manager = _manager(_Provider(True))
    protective = manager._blocked(
        "place_order",
        (),
        {
            "symbol": "NFO:NIFTY26JUN24000CE",
            "side": "SELL",
            "quantity": 50,
            "tag": "EXIT_HARD_SL",
            "reduce_only": True,
        },
    )
    normal = manager._blocked(
        "place_order",
        (),
        {
            "symbol": "NFO:NIFTY26JUN24000CE",
            "side": "BUY",
            "quantity": 50,
            "tag": "runner_entry",
        },
    )
    assert protective is NO_BLOCK
    assert normal is None


def test_unresolved_exit_provider_is_canonical_reconciliation_owner() -> None:
    manager = _manager(None)
    provider = _Provider(True)

    manager.set_unresolved_exit_provider(provider)

    assert manager._unresolved_exit_provider is provider
    assert manager._bracket_manager is provider

    manager.set_unresolved_exit_provider(None)

    assert manager._unresolved_exit_provider is None
    assert manager._bracket_manager is None


def test_live_missing_bracket_owner_blocks_entries_but_preserves_reductions() -> None:
    manager = _manager(None)
    manager.is_live_mode = lambda: True
    symbol = "NFO:NIFTY26JUN24000CE"

    blocked = manager._blocked(
        "place_managed_order_result",
        (),
        {"symbol": symbol, "side": "BUY", "quantity": 65, "intent": "ENTRY"},
    )
    assert blocked.accepted is False
    assert blocked.reason == "position_safety_provider_unavailable"
    assert blocked.broker_attempted is False
    assert (
        manager._blocked(
            "place_order",
            (),
            {
                "symbol": symbol,
                "side": "BUY",
                "quantity": 65,
                "intent": "ENTRY",
                "tag": "EXIT_HARD_SL",
            },
        )
        is None
    )
    assert (
        manager._blocked(
            "place_order",
            (),
            {"symbol": symbol, "side": "SELL", "quantity": 65, "intent": "EXIT"},
        )
        is NO_BLOCK
    )
    # Managed-order intent can also be positional; bind the real signature.
    args = (
        symbol,
        "SELL",
        65,
        None,
        None,
        None,
        None,
        "test",
        "exit",
        "MIS",
        "regular",
        None,
        False,
        "REDUCE",
    )
    assert manager._blocked("place_managed_order_result", args, {}) is NO_BLOCK
    assert (
        manager._blocked(
            "submit_trade_plan_result", (SimpleNamespace(intent="EXIT"),), {}
        )
        is NO_BLOCK
    )


def test_successful_native_order_marks_endpoint_verified(monkeypatch) -> None:
    manager = _manager(None)

    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "place_order",
        lambda self, *args, **kwargs: "OID-PROOF",
    )

    result = manager.place_order(
        symbol="NFO:NIFTY26SEP22700CE",
        side="BUY",
        quantity=65,
        intent="ENTRY",
        check_risk=False,
    )

    assert result == "OID-PROOF"
    assert manager.order_endpoint_verified is True
    assert manager.broker_order_endpoint_verified is True


def test_rejected_native_order_does_not_mark_endpoint_verified(monkeypatch) -> None:
    manager = _manager(None)

    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "place_order",
        lambda self, *args, **kwargs: None,
    )

    result = manager.place_order(
        symbol="NFO:NIFTY26SEP22700CE",
        side="BUY",
        quantity=65,
        intent="ENTRY",
        check_risk=False,
    )

    assert result is None
    assert getattr(manager, "order_endpoint_verified", False) is False
    assert getattr(manager, "broker_order_endpoint_verified", False) is False


def test_managed_order_preserves_approved_strategy_name(monkeypatch) -> None:
    manager = _manager(None)
    captured: dict[str, Any] = {}

    def core_place_order(self: Any, *args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "OID-1"

    def core_managed(self: Any, *args: Any, **kwargs: Any) -> Any:
        order_id = self.place_order(
            symbol=kwargs["symbol"],
            side=kwargs["side"],
            quantity=kwargs["quantity"],
            signal_id=kwargs.get("signal_id"),
            intent="ENTRY",
        )
        return SimpleNamespace(
            accepted=bool(order_id),
            order_id=order_id,
            reason="accepted",
            details={},
            broker_attempted=True,
        )

    monkeypatch.setattr(
        order_manager_core.OrderManager, "place_order", core_place_order
    )
    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "place_managed_order_result",
        core_managed,
    )

    result = manager.place_managed_order_result(
        symbol="NFO:NIFTY26JUL23950PE",
        side="BUY",
        quantity=65,
        strategy_name="OrderFlow",
        signal_id="sig-1",
    )

    assert result.accepted is True
    assert captured["strategy_name"] == "OrderFlow"


def test_live_env_does_not_widen_explicit_per_trade_risk(monkeypatch) -> None:
    from nifty_scalper_bot.config.env_utils import normalise_live_env_defaults

    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("RISK__PER_TRADE_RISK_PCT", "4.0")
    monkeypatch.setenv("RISK_PER_TRADE_PCT", "4.0")

    normalise_live_env_defaults()

    assert os.environ["RISK__PER_TRADE_RISK_PCT"] == "4.0"
    assert os.environ["RISK_PER_TRADE_PCT"] == "4.0"


def test_order_module_is_safe_when_imported_before_package() -> None:
    code = r"""
import importlib
import json
om = importlib.import_module("nifty_scalper_bot.execution.order_manager")
before_class = id(om.OrderManager)
before_method = id(om.OrderManager.submit_trade_plan_result)
execution = importlib.import_module("nifty_scalper_bot.execution")
print(json.dumps({
    "before_class": before_class,
    "after_class": id(om.OrderManager),
    "package_class": id(execution.OrderManager),
    "before_method": before_method,
    "after_method": id(om.OrderManager.submit_trade_plan_result),
    "module": om.OrderManager.__module__,
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, ["src", os.environ.get("PYTHONPATH", "")])
            ),
        },
    )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["before_class"] == payload["after_class"] == payload["package_class"]
    assert payload["before_method"] == payload["after_method"]
    assert payload["module"] == "nifty_scalper_bot.execution.runtime_order_manager"


def test_exit_identity_reaches_core_place_order(monkeypatch) -> None:
    manager = _manager(None)
    captured: dict[str, Any] = {}

    def core_place_order(self: Any, *args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "EXIT-1"

    monkeypatch.setattr(
        order_manager_core.OrderManager, "place_order", core_place_order
    )

    result = manager.place_order(
        symbol="NFO:NIFTY2681124500CE",
        side="SELL",
        quantity=65,
        intent="EXIT",
        bracket_id="ENTRY-1",
        linked_entry_order_id="ENTRY-1",
        trade_lifecycle_id="ENTRY-1",
        tag="exit_test",
        check_risk=False,
    )

    assert result == "EXIT-1"
    assert captured["bracket_id"] == "ENTRY-1"
    assert captured["linked_entry_order_id"] == "ENTRY-1"
    assert captured["trade_lifecycle_id"] == "ENTRY-1"


def test_filled_exit_update_notifies_runtime_bracket_owner(monkeypatch) -> None:
    class _ExitProvider(_Provider):
        def __init__(self) -> None:
            super().__init__(False)
            self.calls: list[tuple[Any, dict[str, Any]]] = []

        def reconcile_filled_exit_order(
            self, order: Any, payload: dict[str, Any]
        ) -> bool:
            self.calls.append((order, dict(payload)))
            return True

    provider = _ExitProvider()
    manager = _manager(provider)
    manager._bracket_manager = provider
    filled = SimpleNamespace(
        order_id="EXIT-1",
        symbol="NFO:NIFTY2681124500CE",
        side="SELL",
        quantity=65,
        filled_quantity=65,
        fill_price=95.0,
        status=order_manager_core.OrderStatus.FILLED,
        intent="EXIT",
        bracket_id="ENTRY-1",
        linked_entry_order_id="ENTRY-1",
        trade_lifecycle_id="ENTRY-1",
    )

    def core_apply(self: Any, payload: dict[str, Any]) -> Any:
        return filled

    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "_apply_broker_order_update",
        core_apply,
    )

    payload = {
        "order_id": "EXIT-1",
        "status": "COMPLETE",
        "average_price": 95.0,
        "filled_quantity": 65,
    }
    result = RuntimeOrderManager._apply_broker_order_update(manager, payload)

    assert result is filled
    assert provider.calls == [(filled, payload)]


def test_real_broker_update_returns_order_and_reconciles_filled_exit() -> None:
    class _ExitProvider(_Provider):
        def __init__(self) -> None:
            super().__init__(False)
            self.calls: list[tuple[Any, dict[str, Any]]] = []

        def reconcile_filled_exit_order(
            self, order: Any, payload: dict[str, Any]
        ) -> bool:
            self.calls.append((order, dict(payload)))
            return True

    provider = _ExitProvider()
    manager = _manager(provider)
    manager._bracket_manager = provider
    manager._lock = threading.RLock()
    exit_order = order_manager_core.OrderDetails(
        order_id="EXIT-1",
        symbol="NFO:NIFTY2681124500CE",
        side="SELL",
        quantity=65,
        order_type=order_manager_core.OrderType.MARKET,
        status=order_manager_core.OrderStatus.SUBMITTED,
        intent="EXIT",
        bracket_id="ENTRY-1",
        linked_entry_order_id="ENTRY-1",
        trade_lifecycle_id="ENTRY-1",
    )
    manager._orders = {exit_order.order_id: exit_order}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None

    payload = {
        "order_id": "EXIT-1",
        "status": "COMPLETE",
        "average_price": 95.0,
        "filled_quantity": 65,
    }
    result = RuntimeOrderManager._apply_broker_order_update(manager, payload)

    assert result is exit_order
    assert exit_order.status is order_manager_core.OrderStatus.FILLED
    assert provider.calls == [(exit_order, payload)]


def test_real_broker_update_supplies_order_to_partial_fill_reconciler(
    monkeypatch,
) -> None:
    reconciled: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda manager, order, payload: reconciled.append((order, dict(payload))),
    )
    manager = _manager(None)
    manager._bracket_manager = None
    manager._lock = threading.RLock()
    entry_order = order_manager_core.OrderDetails(
        order_id="ENTRY-1",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        intent="ENTRY",
        requested_lots=2,
        resolved_lot_size=65,
    )
    manager._orders = {entry_order.order_id: entry_order}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None

    payload = {
        "order_id": "ENTRY-1",
        "status": "PARTIALLY FILLED",
        "average_price": 100.0,
        "filled_quantity": 65,
        "pending_quantity": 65,
    }
    result = RuntimeOrderManager._apply_broker_order_update(manager, payload)

    assert result is entry_order
    assert entry_order.status is order_manager_core.OrderStatus.PARTIALLY_FILLED
    assert reconciled == [(entry_order, payload)]


def test_delayed_cancel_does_not_undo_confirmed_entry_fill(
    monkeypatch,
) -> None:
    reconciled: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-FILLED",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=65,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.FILLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=101.0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._bracket_manager = None
    manager.save_orders = lambda: None

    result = manager._apply_broker_order_update(
        {"order_id": order.order_id, "status": "CANCELLED", "filled_quantity": 0}
    )

    assert result is None
    assert order.status is order_manager_core.OrderStatus.FILLED
    assert order.filled_quantity == 65
    assert order.fill_price == 101.0
    assert reconciled == []


def test_delayed_open_does_not_reopen_cancelled_partial_entry(
    monkeypatch,
) -> None:
    reconciled: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-CANCELLED",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=101.0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._bracket_manager = None
    manager.save_orders = lambda: None

    result = manager._apply_broker_order_update(
        {"order_id": order.order_id, "status": "OPEN", "filled_quantity": 65}
    )

    assert result is None
    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.filled_quantity == 65
    assert reconciled == []


def test_delayed_open_does_not_regress_partial_fill() -> None:
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-PARTIAL",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.PARTIALLY_FILLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}

    result = manager._apply_broker_order_update(
        {"order_id": order.order_id, "status": "OPEN", "filled_quantity": 0}
    )

    assert result is None
    assert order.status is order_manager_core.OrderStatus.PARTIALLY_FILLED
    assert order.filled_quantity == 65


def test_delayed_poll_status_does_not_mutate_filled_entry() -> None:
    manager = _manager(None)
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-POLL",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=65,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.FILLED,
        filled_quantity=65,
        fill_price=101.0,
        intent="ENTRY",
    )

    result = manager._update_from_response(
        order,
        {"order_id": order.order_id, "status": "OPEN", "filled_quantity": 65},
    )

    assert result is order
    assert order.status is order_manager_core.OrderStatus.FILLED
    assert order.filled_quantity == 65
    assert order.fill_price == 101.0


def test_late_terminal_entry_fill_delta_keeps_terminal_and_reconciles(
    monkeypatch,
) -> None:
    reconciled: list[dict[str, Any]] = []
    fills: list[int] = []
    positions: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    manager._bracket_manager = None
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-LATE-DELTA",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=100.0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda _oid, payload: positions.append(dict(payload))
    )
    manager._register_virtual_bracket_for_fill = (
        lambda updated, **_kwargs: fills.append(updated.filled_quantity)
    )
    manager._confirm_position_protection_for_fill = lambda _order: None
    manager._notify_failed_entry_terminal = lambda *_args: None
    manager.save_orders = lambda: None
    late = {
        "order_id": order.order_id,
        "status": "OPEN",
        "filled_quantity": 100,
        "average_price": 101.0,
    }

    assert manager._apply_broker_order_update(late) is order
    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.filled_quantity == order.applied_filled_quantity == 100
    assert fills == [100]
    assert positions[0]["status"] == "CANCELLED"
    assert positions[0]["filled_quantity"] == 100
    assert reconciled[0]["status"] == "CANCELLED"
    assert late["status"] == "OPEN"

    assert manager._apply_broker_order_update(late) is None
    assert fills == [100]
    assert len(positions) == len(reconciled) == 1


def test_late_cancelled_fill_delta_reconciles_before_replay(
    monkeypatch,
) -> None:
    reconciled: list[dict[str, Any]] = []
    fills: list[int] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    manager._bracket_manager = None
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-LATE-CANCELLED",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=100.0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._positions = SimpleNamespace(apply_broker_order_update=lambda *_args: None)
    manager._register_virtual_bracket_for_fill = (
        lambda updated, **_kwargs: fills.append(updated.filled_quantity)
    )
    manager._confirm_position_protection_for_fill = lambda _order: None
    manager._notify_failed_entry_terminal = lambda *_args: None
    manager.save_orders = lambda: None

    payload = {
        "order_id": order.order_id,
        "status": "CANCELLED",
        "filled_quantity": 100,
        "average_price": 101.0,
    }
    manager._apply_broker_order_update(payload)
    manager._apply_broker_order_update(payload)

    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.applied_filled_quantity == 100
    assert fills == [100]
    assert len(reconciled) == 2


def test_polled_late_cancelled_fill_preserves_terminal_and_average(
    monkeypatch,
) -> None:
    reconciled: list[dict[str, Any]] = []
    forwarded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    manager._bracket_manager = None
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-POLL-LATE",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=100.0,
        intent="ENTRY",
    )
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda _oid, payload: forwarded.append(dict(payload)),
        update_order_status=lambda *_args: None,
    )
    manager._register_order = lambda *_args: None
    manager._publish_order_to_hub = lambda *_args: None
    manager._sync_positions_to_hub = lambda: None
    manager._handle_bracket_update = lambda *_args: None
    manager._handle_guard_order_update = lambda *_args: None
    manager._notify_failed_entry_terminal = lambda *_args: None

    payload = {
        "order_id": order.order_id,
        "status": "OPEN",
        "filled_quantity": 100,
        "average_price": 101.0,
    }
    assert manager._update_from_response(order, payload) is order
    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.fill_price == 101.0
    assert order.applied_filled_quantity == 100
    assert len(forwarded) == 1
    assert forwarded[0]["status"] == "CANCELLED"
    assert forwarded[0]["filled_quantity"] == 100
    assert reconciled[0]["status"] == "CANCELLED"
    assert payload["status"] == "OPEN"


def test_websocket_overfill_quarantines_without_advancing_order_or_ledger() -> None:
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-OVERFILL-WS",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=100.0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    effects: list[str] = []
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args: effects.append("position")
    )
    manager._register_virtual_bracket_for_fill = (
        lambda *_args, **_kwargs: effects.append("protection")
    )
    manager.save_orders = lambda: effects.append("persistence")

    invalid = {
        "order_id": order.order_id,
        "status": "COMPLETE",
        "filled_quantity": 195,
        "average_price": 101.0,
    }
    assert manager._apply_broker_order_update(invalid) is None
    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.filled_quantity == order.applied_filled_quantity == 65
    assert order.fill_price == 100.0
    assert effects == []
    blocker = manager.current_entry_blocker()
    assert blocker is not None
    assert blocker["block_reason"] == "broker_fill_quantity_reconciliation_required"
    assert blocker["details"]["requested_quantity"] == 130
    assert blocker["details"]["reported_filled_quantity"] == 195
    assert manager._apply_broker_order_update(invalid) is None
    assert manager.current_entry_blocker() is blocker


def test_polling_overfill_quarantines_without_updating_positions() -> None:
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-OVERFILL-POLL",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.PARTIALLY_FILLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        fill_price=100.0,
        intent="ENTRY",
    )
    effects: list[str] = []
    manager._positions = SimpleNamespace(
        update_order_status=lambda *_args: effects.append("position"),
        apply_broker_order_update=lambda *_args: effects.append("fill"),
    )
    manager._register_order = lambda *_args: effects.append("register")
    assert (
        manager._update_from_response(
            order,
            {
                "order_id": order.order_id,
                "status": "COMPLETE",
                "filled_quantity": 131,
                "average_price": 101.0,
            },
        )
        is order
    )
    assert order.status is order_manager_core.OrderStatus.PARTIALLY_FILLED
    assert order.filled_quantity == order.applied_filled_quantity == 65
    assert order.fill_price == 100.0
    assert effects == []
    assert manager.current_entry_blocker()["block_reason"] == (
        "broker_fill_quantity_reconciliation_required"
    )


def test_invalid_cumulative_fill_is_quarantined_before_mutation() -> None:
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-INVALID-QTY",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        filled_quantity=0,
        applied_filled_quantity=0,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    for impossible in ("nan", "inf", -1, 65.5):
        assert (
            manager._apply_broker_order_update(
                {
                    "order_id": order.order_id,
                    "status": "PARTIALLY FILLED",
                    "filled_quantity": impossible,
                    "average_price": 101.0,
                }
            )
            is None
        )
        assert order.status is order_manager_core.OrderStatus.SUBMITTED
        assert order.filled_quantity == order.applied_filled_quantity == 0
    assert manager.current_entry_blocker() is not None


def test_conflicting_terminal_status_without_fill_is_ignored() -> None:
    manager = _manager(None)
    manager._lock = threading.RLock()
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-CONFLICT",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.CANCELLED,
        filled_quantity=65,
        applied_filled_quantity=65,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    assert (
        manager._apply_broker_order_update(
            {"order_id": order.order_id, "status": "REJECTED", "filled_quantity": 65}
        )
        is None
    )
    assert order.status is order_manager_core.OrderStatus.CANCELLED
    assert order.filled_quantity == order.applied_filled_quantity == 65


def test_open_websocket_reports_and_protects_incremental_fills(monkeypatch) -> None:
    forwarded: list[dict[str, Any]] = []
    reconciled: list[dict[str, Any]] = []
    protected: list[int] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    manager._bracket_manager = None
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-OPEN-PARTIAL",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=195,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda _oid, payload: forwarded.append(dict(payload))
    )
    manager._register_virtual_bracket_for_fill = (
        lambda current, **_kwargs: protected.append(current.filled_quantity)
    )
    manager._confirm_position_protection_for_fill = lambda _order: None
    manager._notify_failed_entry_terminal = lambda *_args: None
    manager.save_orders = lambda: None

    for cumulative in (65, 130):
        update = {
            "order_id": order.order_id,
            "status": "OPEN",
            "filled_quantity": cumulative,
            "average_price": 101.0,
        }
        assert manager._apply_broker_order_update(update) is order
        assert order.status is order_manager_core.OrderStatus.PARTIALLY_FILLED
        assert order.filled_quantity == order.applied_filled_quantity == cumulative
        assert forwarded[-1]["status"] == "PARTIALLY_FILLED"
        assert reconciled[-1]["status"] == "PARTIALLY_FILLED"
        assert update["status"] == "OPEN"

    assert protected == [65, 130]
    assert len(forwarded) == len(reconciled) == 2
    assert manager._apply_broker_order_update(update) is None
    assert protected == [65, 130]
    assert len(forwarded) == len(reconciled) == 2


def test_open_full_cumulative_qty_is_not_terminal(monkeypatch) -> None:
    reconciled: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda _manager, _order, payload: reconciled.append(dict(payload)),
    )
    manager = _manager(None)
    manager._lock = threading.RLock()
    manager._bracket_manager = None
    order = order_manager_core.OrderDetails(
        order_id="ENTRY-OPEN-FULL-QTY",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        intent="ENTRY",
    )
    manager._orders = {order.order_id: order}
    manager._positions = SimpleNamespace(apply_broker_order_update=lambda *_args: None)
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda _order: None
    manager._notify_failed_entry_terminal = lambda *_args: None
    manager.save_orders = lambda: None

    observed = manager._apply_broker_order_update(
        {
            "order_id": order.order_id,
            "status": "OPEN",
            "filled_quantity": 130,
            "average_price": 101.0,
        }
    )
    assert observed is order
    assert order.status is order_manager_core.OrderStatus.PARTIALLY_FILLED
    assert order.applied_filled_quantity == 130
    assert reconciled[-1]["status"] == "PARTIALLY_FILLED"

    observed = manager._apply_broker_order_update(
        {"order_id": order.order_id, "status": "COMPLETE", "filled_quantity": 130}
    )
    assert observed is order
    assert order.status is order_manager_core.OrderStatus.FILLED


def test_fast_fill_rejects_status_only_complete_payload() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {"status": "COMPLETE", "average_price": 101.5}

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-STATUS-ONLY", timeout_ms=1) is False
    assert updates == []


def test_fast_fill_accepts_quantitative_broker_execution() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {
                "status": "COMPLETE",
                "average_price": 101.5,
                "filled_quantity": 65,
            }

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-1", timeout_ms=50) is True
    assert updates == [
        {
            "status": "COMPLETE",
            "average_price": 101.5,
            "filled_quantity": 65,
        }
    ]


def test_fast_fill_does_not_accept_other_order_identity() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {
                "order_id": "ANOTHER-ENTRY",
                "status": "COMPLETE",
                "average_price": 101.5,
                "filled_quantity": 65,
            }

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-1", timeout_ms=1) is False
    assert updates == []


def test_fast_fill_does_not_apply_other_order_terminal_status() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {"order_id": "ANOTHER-ENTRY", "status": "REJECTED"}

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-1", timeout_ms=1) is False
    assert updates == []


def test_fast_fill_rejects_nonfinite_price_proof() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {
                "order_id": "ENTRY-1",
                "status": "COMPLETE",
                "average_price": float("inf"),
                "filled_quantity": 65,
            }

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-1", timeout_ms=1) is False
    assert updates == []


def test_fast_fill_accepts_matching_explicit_broker_identity() -> None:
    manager = _manager(None)
    updates: list[dict[str, Any]] = []

    class _Broker:
        def get_order_status(self, _order_id: str) -> dict[str, Any]:
            return {
                "order_id": "ENTRY-1",
                "status": "COMPLETE",
                "average_price": 101.5,
                "filled_quantity": 65,
            }

    manager._broker = _Broker()
    manager.on_order_update = lambda payload: updates.append(dict(payload))

    assert manager._confirm_fill_fast("ENTRY-1", timeout_ms=50) is True
    assert len(updates) == 1
    assert updates[0]["order_id"] == "ENTRY-1"


def test_entry_fill_journal_uses_actual_broker_fill_values() -> None:
    manager = _manager(None)
    events: list[dict[str, Any]] = []
    manager._trade_journal = SimpleNamespace(
        log_event=lambda payload: events.append(dict(payload))
    )
    manager._orders = {
        "ENTRY-1": SimpleNamespace(
            filled_quantity=65,
            fill_price=101.5,
            average_price=101.5,
        )
    }

    manager._log_trade_event(
        "ORDER_FILL_CONFIRMED",
        symbol="NFO:NIFTY26JUL23950CE",
        side="BUY",
        qty=130,
        price=99.0,
        order_id="ENTRY-1",
        meta={
            "trade_id": "TRD_sig-1",
            "signal_id": "sig-1",
            "trace_id": "trace-1",
            "strategy": "VWAP",
        },
    )

    assert len(events) == 1
    assert events[0]["qty"] == 65
    assert events[0]["price"] == 101.5
    assert events[0]["meta"]["broker_confirmed_fill"] is True


def test_open_live_entry_reprices_same_order_within_small_budget(monkeypatch) -> None:
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_ENABLED", "true")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MAX_MODIFICATIONS", "2")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MIN_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MAX_DEVIATION_PCT", "0.75")
    manager = _manager(None)
    manager.is_live_mode = lambda: True
    manager._risk_manager = SimpleNamespace(
        account_balance=100_000.0,
        settings=SimpleNamespace(per_trade_risk_pct=5.0),
        snapshot=lambda: SimpleNamespace(max_day_loss=5_000.0, day_loss=0.0),
    )
    quote = {
        "bid": 100.8,
        "ask": 101.0,
        "age_ms": 10.0,
        "source": "ws",
        "source_timestamp_valid": True,
        "depth_available": True,
        "tradable_quote": True,
        "bid_qty": 65,
        "ask_qty": 65,
        "depth_qty": 130,
    }
    manager._get_latest_quote_safe = lambda _symbol: dict(quote)
    manager._extract_quote_diagnostics = lambda payload: dict(payload)

    def validate(_plan):
        return order_manager_core.OrderPreflightResult(
            True, details={"quote": dict(quote)}
        )

    manager._validate_trade_plan = validate
    manager._apply_entry_margin_gate = lambda plan, _price: (plan, None)
    manager._persist_order_snapshot = lambda _order: None
    manager._lock = threading.RLock()
    entry = order_manager_core.OrderDetails(
        order_id="ENTRY-REPRICE",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=65,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        price=100.5,
        stop_loss=95.0,
        take_profit=112.0,
        intent="ENTRY",
        resolved_lot_size=65,
        requested_lots=1,
        trade_provenance={
            "bracket_anchor_mode": "distance",
            "entry_order_original_limit_price": 100.5,
            "entry_reprice_guard": {
                "entry_price": 100.5,
                "strategy_name": "SMC",
                "max_quote_age_ms": 1000,
                "max_spread_pct": 1.0,
                "min_depth_qty": 65,
                "max_signal_age_seconds": 0.0,
                "max_entry_drift_pct": 1.0,
            },
        },
    )
    manager._orders = {entry.order_id: entry}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None
    modified: list[tuple[str, dict[str, Any]]] = []

    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "modify_order",
        lambda _self, order_id, **changes: modified.append(
            (str(order_id), dict(changes))
        )
        or True,
    )

    payload = {
        "order_id": entry.order_id,
        "status": "OPEN",
        "filled_quantity": 0,
        "pending_quantity": 65,
    }
    quote["source"] = "rest"
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified == []
    quote["source"] = "ws"
    quote["ask_qty"] = 1
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified == []
    quote["ask_qty"] = 65
    manager._apply_entry_margin_gate = lambda _plan, _price: (None, object())
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified == []
    manager._apply_entry_margin_gate = lambda plan, _price: (plan, None)
    entry.trade_provenance["entry_open_reprice_restored"] = True
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified == []
    entry.trade_provenance.pop("entry_open_reprice_restored")

    # The next limit may clear fees alone, yet fail after reserving the
    # future exit crossing. Isolate this exact boundary with the real model
    # and deliberately permissive downstream affordability stub.
    geometry = {
        "entry_price": 101.0,
        "stop_price": 95.5,
        "target_price": 112.5,
        "quantity": 65,
    }
    fees_only = evaluate_net_reward_risk(**geometry)
    spread_cost = cost_half_spread_for_buy_entry(
        entry_price=101.0,
        ask_price=quote["ask"],
        observed_half_spread=(quote["ask"] - quote["bid"]) / 2.0,
    )
    actual = evaluate_net_reward_risk(**geometry, half_spread=spread_cost)
    assert actual.net_rr < fees_only.net_rr
    with monkeypatch.context() as cost_case:
        cost_case.setenv(
            "MIN_NET_REWARD_RISK", str((actual.net_rr + fees_only.net_rr) / 2.0)
        )
        assert evaluate_net_reward_risk(**geometry).allowed
        assert not evaluate_net_reward_risk(**geometry, half_spread=spread_cost).allowed
        RuntimeOrderManager._apply_broker_order_update(manager, payload)
        assert modified == []
        assert entry.price == 100.5
        assert not entry.trade_provenance.get("entry_open_reprice_count")

    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified == [("ENTRY-REPRICE", {"price": 101.0})]
    assert entry.price == 101.0

    quote.update({"bid": 101.15, "ask": 101.25})
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert modified[-1] == ("ENTRY-REPRICE", {"price": 101.25})

    quote.update({"bid": 101.35, "ask": 101.45})
    RuntimeOrderManager._apply_broker_order_update(manager, payload)
    assert len(modified) == 2
    assert entry.trade_provenance["entry_open_reprice_count"] == 2
    assert entry.trade_provenance["entry_open_reprice_anchor_price"] == 100.5


def test_open_entry_repricing_refuses_post_cost_unprofitable_geometry(
    monkeypatch,
) -> None:
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_ENABLED", "true")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MIN_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "2.0")
    manager = _manager(None)
    manager.is_live_mode = lambda: True
    manager._get_latest_quote_safe = lambda _symbol: {
        "bid": 100.85,
        "ask": 101.0,
        "age_ms": 10.0,
        "source": "ws",
        "source_timestamp_valid": True,
        "depth_available": True,
        "tradable_quote": True,
        "bid_qty": 65,
        "ask_qty": 65,
        "depth_qty": 130,
    }
    manager._extract_quote_diagnostics = lambda payload: dict(payload)
    manager._lock = threading.RLock()
    entry = order_manager_core.OrderDetails(
        order_id="ENTRY-NO-CHASE",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=65,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        price=100.5,
        stop_loss=95.0,
        take_profit=106.0,
        intent="ENTRY",
        resolved_lot_size=65,
        requested_lots=1,
        trade_provenance={
            "bracket_anchor_mode": "distance",
            "entry_order_original_limit_price": 100.5,
            "entry_reprice_guard": {
                "entry_price": 100.5,
                "strategy_name": "SMC",
                "max_quote_age_ms": 1000,
                "max_spread_pct": 1.0,
                "min_depth_qty": 65,
                "max_signal_age_seconds": 0.0,
                "max_entry_drift_pct": 1.0,
            },
        },
    )
    manager._orders = {entry.order_id: entry}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None
    modified: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "modify_order",
        lambda _self, order_id, **changes: modified.append(
            (str(order_id), dict(changes))
        )
        or True,
    )
    RuntimeOrderManager._apply_broker_order_update(
        manager,
        {
            "order_id": entry.order_id,
            "status": "OPEN",
            "filled_quantity": 0,
            "pending_quantity": 65,
        },
    )
    assert modified == []
    assert entry.price == 100.5


def test_absolute_level_entry_is_never_repriced(monkeypatch) -> None:
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_ENABLED", "true")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MIN_INTERVAL_SECONDS", "0")
    manager = _manager(None)
    manager.is_live_mode = lambda: True
    manager._get_latest_quote_safe = lambda _symbol: {
        "bid": 101.0,
        "ask": 101.2,
        "age_ms": 10.0,
    }
    manager._extract_quote_diagnostics = lambda payload: dict(payload)
    manager._lock = threading.RLock()
    entry = order_manager_core.OrderDetails(
        order_id="ENTRY-ABSOLUTE",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=65,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        price=100.5,
        intent="ENTRY",
        resolved_lot_size=65,
        trade_provenance={"bracket_anchor_mode": "absolute_level"},
    )
    manager._orders = {entry.order_id: entry}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None
    modified: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "modify_order",
        lambda _self, order_id, **changes: modified.append(
            (str(order_id), dict(changes))
        )
        or True,
    )

    RuntimeOrderManager._apply_broker_order_update(
        manager,
        {
            "order_id": entry.order_id,
            "status": "OPEN",
            "filled_quantity": 0,
            "pending_quantity": 65,
        },
    )

    assert modified == []


def test_partially_filled_entry_is_never_repriced(monkeypatch) -> None:
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_ENABLED", "true")
    monkeypatch.setenv("ENTRY_OPEN_REPRICE_MIN_INTERVAL_SECONDS", "0")
    manager = _manager(None)
    manager.is_live_mode = lambda: True
    manager._get_latest_quote_safe = lambda _symbol: {
        "bid": 101.0,
        "ask": 101.2,
        "age_ms": 10.0,
    }
    manager._extract_quote_diagnostics = lambda payload: dict(payload)
    manager._lock = threading.RLock()
    entry = order_manager_core.OrderDetails(
        order_id="ENTRY-PARTIAL-NO-CHASE",
        symbol="NFO:NIFTY2681124500CE",
        side="BUY",
        quantity=130,
        order_type=order_manager_core.OrderType.LIMIT,
        status=order_manager_core.OrderStatus.SUBMITTED,
        price=100.5,
        intent="ENTRY",
        resolved_lot_size=65,
    )
    manager._orders = {entry.order_id: entry}
    manager._positions = SimpleNamespace(
        apply_broker_order_update=lambda *_args, **_kwargs: None
    )
    manager._register_virtual_bracket_for_fill = lambda *_args, **_kwargs: None
    manager._confirm_position_protection_for_fill = lambda *_args, **_kwargs: None
    manager._notify_failed_entry_terminal = lambda *_args, **_kwargs: None
    manager.save_orders = lambda: None
    modified: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        "nifty_scalper_bot.execution.runtime_order_manager._finalize_partial_entry",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        order_manager_core.OrderManager,
        "modify_order",
        lambda _self, order_id, **changes: modified.append(
            (str(order_id), dict(changes))
        )
        or True,
    )

    RuntimeOrderManager._apply_broker_order_update(
        manager,
        {
            "order_id": entry.order_id,
            "status": "PARTIALLY FILLED",
            "filled_quantity": 65,
            "pending_quantity": 65,
        },
    )

    assert modified == []


def test_kite_stream_observes_unknown_orders_without_adopting_them() -> None:
    manager = _manager()
    manager._lock = threading.RLock()
    manager._orders = {}
    journalled: list[tuple[str, dict[str, Any]]] = []
    applied: list[str] = []
    manager._log_trade_event = (  # type: ignore[method-assign]
        lambda event_type, **kwargs: journalled.append((event_type, kwargs))
    )
    manager.apply_broker_order_update = (  # type: ignore[method-assign]
        lambda order_id, _payload: applied.append(order_id)
    )
    update = {
        "order_id": "external-1",
        "status": "TRIGGER PENDING",
        "tradingsymbol": "NIFTY26NOV25700CE",
        "exchange": "NFO",
        "transaction_type": "SELL",
        "product": "MIS",
        "order_type": "SL",
        "exchange_order_id": "exchange-77",
        "tag": "bot-stop",
        "status_message": "exchange pending",
        "quantity": 65,
        "filled_quantity": 0,
        "pending_quantity": 65,
        "price": 131.9,
        "trigger_price": 138.85,
        "exchange_update_timestamp": "2026-11-20 13:40:30",
    }

    manager.on_broker_stream_update(update)

    assert applied == []
    assert len(journalled) == 1
    event_type, data = journalled[0]
    assert event_type == "BROKER_ORDER_STREAM_OBSERVED"
    assert data["order_id"] == "external-1"
    assert data["symbol"] == "NFO:NIFTY26NOV25700CE"
    assert data["meta"]["broker_status"] == "TRIGGER PENDING"
    assert data["meta"]["pending_quantity"] == 65
    assert data["meta"]["product"] == "MIS"
    assert data["meta"]["exchange_order_id"] == "exchange-77"
    assert data["meta"]["status_message"] == "exchange pending"
    assert data["meta"]["tag"] == "bot-stop"
    assert data["meta"]["exchange_update_timestamp"] == "2026-11-20 13:40:30"

    manager._orders["external-1"] = object()
    manager.on_broker_stream_update({**update, "status": "COMPLETE"})
    assert applied == ["external-1"]
    assert journalled[-1][1]["meta"]["broker_status"] == "COMPLETE"


def test_kite_stream_invalid_order_updates_never_mutate_orders() -> None:
    manager = _manager()
    manager._lock = threading.RLock()
    manager._orders = {"entry-1": object()}
    updates: list[str] = []
    manager.apply_broker_order_update = (  # type: ignore[method-assign]
        lambda order_id, _payload: updates.append(order_id)
    )
    manager._log_trade_event = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: None
    )

    manager.on_broker_stream_update({"status": "COMPLETE"})
    manager.on_broker_stream_update(
        {"order_id": "entry-1", "quantity": "invalid", "status": "OPEN"}
    )
    manager.on_broker_stream_update({"order_id": "entry-1", "status": ""})
    assert updates == []
