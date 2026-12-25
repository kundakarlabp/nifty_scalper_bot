"""Regression tests for broker-verified cancel and restored-order hygiene."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from nifty_scalper_bot.execution.order_manager import OrderManager
from nifty_scalper_bot.execution.order_manager_core import OrderDetails, OrderStatus
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.utils.rate_limiter import RateLimiter

SYMBOL = "NFO:NIFTY26DEC25000CE"


class _FakeBracketManager:
    def __init__(self, entry_id: str) -> None:
        self._brackets: dict[str, dict[str, Any]] = {entry_id: {"entry_id": entry_id}}
        self.unregistered: list[str] = []

    def get_bracket(self, entry_id: str) -> dict[str, Any] | None:
        return self._brackets.get(entry_id)

    def unregister_bracket(self, entry_id: str) -> None:
        self.unregistered.append(entry_id)
        self._brackets.pop(entry_id, None)

    def is_symbol_managed(self, _symbol: str) -> bool:
        return False


class _ControlledBroker:
    is_simulated_adapter = True

    def __init__(
        self,
        *,
        cancel_result: Any = {"order_id": "ORD-1", "status": "ok"},
        cancel_exc: Exception | None = None,
        orders_after_cancel: Any = None,
        orders_exc: Exception | None = None,
        positions_result: Any = None,
    ) -> None:
        self.cancel_calls: list[str] = []
        self.get_orders_calls: list[dict[str, Any]] = []
        self._cancel_result = cancel_result
        self._cancel_exc = cancel_exc
        self._orders_after_cancel = orders_after_cancel
        self._orders_exc = orders_exc
        self._positions_result = [] if positions_result is None else positions_result

    def cancel_order(self, order_id: str) -> Any:
        self.cancel_calls.append(order_id)
        if self._cancel_exc is not None:
            raise self._cancel_exc
        return self._cancel_result

    def get_orders(self, *, allow_cache_fallback: bool = True) -> Any:
        self.get_orders_calls.append({"allow_cache_fallback": allow_cache_fallback})
        if self._orders_exc is not None:
            raise self._orders_exc
        return self._orders_after_cancel

    def get_positions(self) -> Any:
        return self._positions_result


def _build_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    broker: _ControlledBroker,
    *,
    status: OrderStatus = OrderStatus.PENDING,
    quantity: int = 130,
    filled_quantity: int = 0,
    order_id: str = "ORD-1",
) -> tuple[OrderManager, _FakeBracketManager]:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    positions = PositionManager(state_file=str(tmp_path / "positions.json"))
    manager = OrderManager(
        broker_client=broker,
        position_manager=positions,
        rate_limiter=RateLimiter(),
    )
    bracket_mgr = _FakeBracketManager(order_id)
    manager._bracket_manager = bracket_mgr
    order = OrderDetails(
        order_id=order_id,
        symbol=SYMBOL,
        side="BUY",
        order_type="LIMIT",
        quantity=quantity,
        price=100.0,
        status=status,
        filled_quantity=filled_quantity,
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )
    manager._orders[order_id] = order
    assert manager.is_live_mode() is True
    return manager, bracket_mgr


def test_cancel_order_already_filled_preserves_bracket_without_broker_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(orders_after_cancel=[])
    manager, brackets = _build_manager(
        monkeypatch,
        tmp_path,
        broker,
        status=OrderStatus.FILLED,
        quantity=65,
        filled_quantity=65,
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert broker.cancel_calls == []
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_confirmed_zero_fill_unregisters_bracket_and_cancels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 65,
                "filled_quantity": 0,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is True
    assert broker.cancel_calls == ["ORD-1"]
    assert broker.get_orders_calls == [{"allow_cache_fallback": False}]
    assert manager._orders["ORD-1"].status == OrderStatus.CANCELLED
    assert brackets.get_bracket("ORD-1") is None


def test_cancel_order_partial_fill_retains_bracket_and_syncs_fill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 130,
                "filled_quantity": 65,
                "average_price": 100.5,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=130
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert broker.cancel_calls == ["ORD-1"]
    assert manager._orders["ORD-1"].filled_quantity == 65
    assert manager._orders["ORD-1"].status == OrderStatus.CANCELLED
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_broker_filled_race_retains_bracket_and_syncs_fill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "COMPLETE",
                "quantity": 65,
                "filled_quantity": 65,
                "average_price": 100.25,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert manager._orders["ORD-1"].status == OrderStatus.FILLED
    assert manager._orders["ORD-1"].filled_quantity == 65
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_cancel_pending_retains_bracket_and_non_terminal_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCEL PENDING",
                "quantity": 65,
                "filled_quantity": 0,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.SUBMITTED, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert manager._orders["ORD-1"].status != OrderStatus.CANCELLED
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_unknown_broker_state_fails_closed_and_retains_bracket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(orders_exc=RuntimeError("orderbook timeout"))
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert manager._orders["ORD-1"].status == OrderStatus.PENDING
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_broker_failure_retains_bracket_and_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(cancel_exc=RuntimeError("broker reject"))
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert manager._orders["ORD-1"].status == OrderStatus.PENDING
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_verify_restored_orders_empty_broker_list_preserves_pending_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(orders_after_cancel=[])
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    manager._verify_restored_orders()

    assert manager._orders["ORD-1"].status == OrderStatus.PENDING
    assert brackets.get_bracket("ORD-1") is not None
    assert broker.get_orders_calls == [{"allow_cache_fallback": False}]


def test_verify_restored_orders_malformed_broker_response_preserves_pending_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(orders_after_cancel={"unexpected": "dict"})
    manager, _ = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    manager._verify_restored_orders()

    assert manager._orders["ORD-1"].status == OrderStatus.PENDING


def test_verify_restored_orders_missing_order_in_nonempty_live_book_preserves_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "OTHER-ORDER",
                "status": "COMPLETE",
                "quantity": 65,
                "filled_quantity": 65,
            }
        ],
        positions_result=[],
    )
    manager, _ = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.SUBMITTED, quantity=65
    )

    manager._verify_restored_orders()

    assert manager._orders["ORD-1"].status == OrderStatus.SUBMITTED


def test_verify_restored_orders_syncs_present_order_using_strict_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "COMPLETE",
                "quantity": 65,
                "filled_quantity": 65,
                "average_price": 101.0,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    manager._verify_restored_orders()

    assert broker.get_orders_calls == [{"allow_cache_fallback": False}]
    assert manager._orders["ORD-1"].status == OrderStatus.FILLED
    assert manager._orders["ORD-1"].filled_quantity == 65
    assert brackets.get_bracket("ORD-1") is not None


def test_cancel_order_missing_filled_quantity_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 65,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    result = manager.cancel_order("ORD-1")

    assert result is False
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_fetch_broker_orders_strict_distinguishes_empty_from_unavailable_or_malformed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    empty_broker = _ControlledBroker(orders_after_cancel=[])
    empty_mgr, _ = _build_manager(monkeypatch, tmp_path, empty_broker)
    assert empty_mgr._fetch_broker_orders_strict() == []

    err_broker = _ControlledBroker(orders_exc=RuntimeError("network down"))
    err_mgr, _ = _build_manager(monkeypatch, tmp_path, err_broker)
    assert err_mgr._fetch_broker_orders_strict() is None

    bad_broker = _ControlledBroker(orders_after_cancel={"not": "a list"})
    bad_mgr, _ = _build_manager(monkeypatch, tmp_path, bad_broker)
    assert bad_mgr._fetch_broker_orders_strict() is None


def test_cancel_order_stale_zero_fill_broker_row_does_not_drop_filled_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        cancel_result={"order_id": "ORD-1", "status": "accepted"},
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 65,
                "filled_quantity": 0,
            }
        ],
    )
    manager, brackets = _build_manager(
        monkeypatch,
        tmp_path,
        broker,
        status=OrderStatus.PARTIALLY_FILLED,
        quantity=65,
        filled_quantity=65,
    )

    assert manager.cancel_order("ORD-1") is False
    assert broker.cancel_calls == []
    assert manager._orders["ORD-1"].filled_quantity == 65
    assert brackets.get_bracket("ORD-1") is not None


def test_cancel_order_ambiguous_ack_with_open_book_retains_bracket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        cancel_result={"status": "accepted"},
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "OPEN",
                "quantity": 65,
                "filled_quantity": 0,
            }
        ],
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.SUBMITTED, quantity=65
    )

    assert manager.cancel_order("ORD-1") is False
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_positive_pending_quantity_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 65,
                "filled_quantity": 0,
                "pending_quantity": 65,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )

    assert manager.cancel_order("ORD-1") is False
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []


def test_cancel_order_concurrent_bracket_fill_retains_bracket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    broker = _ControlledBroker(
        orders_after_cancel=[
            {
                "order_id": "ORD-1",
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "status": "CANCELLED",
                "quantity": 65,
                "filled_quantity": 0,
                "pending_quantity": 0,
            }
        ]
    )
    manager, brackets = _build_manager(
        monkeypatch, tmp_path, broker, status=OrderStatus.PENDING, quantity=65
    )
    brackets._brackets["ORD-1"]["filled_quantity"] = 65

    assert manager.cancel_order("ORD-1") is False
    assert brackets.get_bracket("ORD-1") is not None
    assert brackets.unregistered == []
