"""P0 regressions: live risk-breaker flatten and elite capital-fraction sizing."""

from __future__ import annotations

import inspect
import math

import pytest

from nifty_scalper_bot.core.app import (
    _should_reconcile_now,
    configured_elite_capital_fraction,
    initialize_components,
    risk_breaker_emergency_flatten,
)
from nifty_scalper_bot.execution.operator_control import flatten_all
from nifty_scalper_bot.risk.risk_manager import RiskManager

SYMBOL = "NFO:NIFTY26NOV25700CE"


class _Broker:
    def __init__(
        self,
        *,
        quantity: int = 65,
        order_status: str = "OPEN",
        filled_quantity: int = 0,
        stop_status: str = "CANCELLED",
    ) -> None:
        self.quantity = quantity
        self.order_status = order_status
        self.filled_quantity = filled_quantity
        self.stop_status = stop_status
        self.positions_unavailable = False
        self.position_reads = 0
        self.order_reads = 0

    def get_positions(self):
        self.position_reads += 1
        if self.positions_unavailable:
            return None
        return {
            "net": [
                {
                    "tradingsymbol": SYMBOL,
                    "quantity": self.quantity,
                    "product": "MIS",
                }
            ]
        }

    def get_orders(self):
        self.order_reads += 1
        return [
            {
                "order_id": "stop-1",
                "tradingsymbol": SYMBOL,
                "status": self.stop_status,
                "quantity": 65,
                "filled_quantity": 0,
            },
            {
                "order_id": "flat-1",
                "tradingsymbol": SYMBOL,
                "status": self.order_status,
                "quantity": 65,
                "filled_quantity": self.filled_quantity,
            },
        ]


class _EmergencyManager:
    def __init__(
        self,
        result: object,
        *,
        broker: _Broker | None = None,
        retry_result: object | None = None,
    ) -> None:
        self.result = result
        self.retry_result = retry_result
        self.calls: list[str] = []
        self.quantities_at_call: list[int] = []
        self.place_order_calls: list[dict[str, object]] = []
        self._broker = broker if broker is not None else _Broker()

    def emergency_stop(self, reason: str = "telegram_emergency") -> object:
        self.calls.append(reason)
        self.quantities_at_call.append(int(self._broker.quantity))
        payload = self.result
        if len(self.calls) > 1 and self.retry_result is not None:
            payload = self.retry_result
        if isinstance(payload, Exception):
            raise payload
        return payload

    def place_order(self, **kwargs: object) -> str:
        self.place_order_calls.append(dict(kwargs))
        return "should-not-place"


def _submitted_result() -> dict[str, object]:
    return {
        "kill_switch": True,
        "reason": "daily_loss_limit",
        "cancel": {"cancelled": ["stop-1"], "failed": []},
        "flatten": {
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "submitted": [
                {
                    "symbol": SYMBOL,
                    "qty": 65,
                    "side": "SELL",
                    "order_id": "flat-1",
                }
            ],
            "failed": [],
        },
    }


def test_submitted_reduce_order_is_not_broker_confirmed_flat() -> None:
    broker = _Broker(quantity=65, order_status="OPEN", filled_quantity=0)
    manager = _EmergencyManager(_submitted_result(), broker=broker)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.calls == ["daily_loss_limit"]
    assert manager.place_order_calls == []
    assert outcome["flatten_requested"] is True
    assert outcome["reduce_order_submitted"] is True
    assert outcome["broker_confirmed_flat"] is False
    assert outcome["unresolved_exposure_escalation"] is True
    assert outcome["watchdog_supervision"] is True
    assert outcome["flattened"] == []
    assert SYMBOL in outcome["reduce_submitted"]
    assert outcome["ok"] is False


def test_broker_flat_after_reduce_fill_is_confirmed() -> None:
    broker = _Broker(quantity=0, order_status="COMPLETE", filled_quantity=65)
    manager = _EmergencyManager(_submitted_result(), broker=broker)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["flatten_requested"] is True
    assert outcome["reduce_order_submitted"] is True
    assert outcome["partially_filled"] is False
    assert outcome["broker_confirmed_flat"] is True
    assert outcome["unresolved_exposure_escalation"] is False
    assert outcome["flattened"] == [SYMBOL]
    assert outcome["ok"] is True
    assert manager.calls == ["daily_loss_limit"]


def test_partial_fill_escalates_unresolved_exposure() -> None:
    broker = _Broker(quantity=30, order_status="OPEN", filled_quantity=35)
    manager = _EmergencyManager(_submitted_result(), broker=broker)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["reduce_order_submitted"] is True
    assert outcome["partially_filled"] is True
    assert outcome["broker_confirmed_flat"] is False
    assert outcome["unresolved_exposure_escalation"] is True
    assert outcome["flattened"] == []


def test_risk_breaker_flatten_does_not_report_failed_or_none_as_flattened() -> None:
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [
                    {
                        "symbol": SYMBOL,
                        "qty": 65,
                        "error": "missing_order_id",
                    }
                ],
            },
        }
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]
    assert outcome["unresolved_exposure_escalation"] is True
    assert outcome["broker_confirmed_flat"] is False


def test_risk_breaker_flatten_fails_closed_when_emergency_stop_returns_none() -> None:
    manager = _EmergencyManager(None)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]
    assert outcome["flatten_requested"] is True
    assert outcome["unresolved_exposure_escalation"] is True


def test_risk_breaker_flatten_fails_closed_when_emergency_stop_raises() -> None:
    manager = _EmergencyManager(RuntimeError("broker_readback_unavailable"))

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert outcome["failed"]
    assert outcome["unresolved_exposure_escalation"] is True


def test_risk_breaker_flatten_fails_closed_when_cancel_unconfirmed() -> None:
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": [], "failed": ["stop-1"]},
            "flatten": {
                "cancel": {"cancelled": [], "failed": ["stop-1"]},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "reason": "cancel_unconfirmed"}],
            },
        }
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert outcome["ok"] is False
    assert outcome["flattened"] == []
    assert "stop-1" in outcome["cancel_failed"]
    assert outcome["unresolved_exposure_escalation"] is True
    assert outcome["watchdog_supervision"] is True
    assert manager.calls == ["daily_loss_limit"]


def test_emergency_retry_can_confirm_flat_after_first_submit_failure() -> None:
    broker = _Broker(
        quantity=65,
        order_status="REJECTED",
        filled_quantity=0,
        stop_status="CANCELLED",
    )
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "error": "missing_order_id"}],
            },
        },
        broker=broker,
        retry_result=_submitted_result(),
    )

    def _confirm_flat_on_retry(reason: str = "telegram_emergency") -> object:
        manager.calls.append(reason)
        manager.quantities_at_call.append(int(broker.quantity))
        if len(manager.calls) == 1:
            return manager.result
        broker.quantity = 0
        broker.order_status = "COMPLETE"
        broker.filled_quantity = 65
        return manager.retry_result

    manager.emergency_stop = _confirm_flat_on_retry  # type: ignore[method-assign]

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.calls == ["daily_loss_limit", "daily_loss_limit"]
    assert outcome["broker_confirmed_flat"] is True
    assert outcome["unresolved_exposure_escalation"] is False
    assert outcome["flattened"] == [SYMBOL]


def test_retry_reconciles_broker_state_before_second_submit() -> None:
    broker = _Broker(
        quantity=65,
        order_status="REJECTED",
        filled_quantity=0,
        stop_status="CANCELLED",
    )
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "error": "missing_order_id"}],
            },
        },
        broker=broker,
        retry_result=_submitted_result(),
    )
    reads_before_retry: list[tuple[int, int]] = []

    def _track_retry(reason: str = "telegram_emergency") -> object:
        if manager.calls:
            reads_before_retry.append((broker.position_reads, broker.order_reads))
        manager.calls.append(reason)
        manager.quantities_at_call.append(int(broker.quantity))
        if len(manager.calls) == 1:
            return manager.result
        broker.quantity = 0
        broker.order_status = "COMPLETE"
        broker.filled_quantity = 65
        return manager.retry_result

    manager.emergency_stop = _track_retry  # type: ignore[method-assign]

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert reads_before_retry
    assert reads_before_retry[0][0] >= 1
    assert reads_before_retry[0][1] >= 1
    assert outcome["retry_reconciled"] is True


def test_retry_uses_remaining_broker_quantity_not_original() -> None:
    broker = _Broker(
        quantity=65,
        order_status="REJECTED",
        filled_quantity=0,
        stop_status="CANCELLED",
    )
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [
                    {
                        "symbol": SYMBOL,
                        "qty": 65,
                        "side": "SELL",
                        "order_id": "flat-1",
                    }
                ],
                "failed": [],
            },
        },
        broker=broker,
        retry_result=_submitted_result(),
    )

    def _partial_then_retry(reason: str = "telegram_emergency") -> object:
        manager.calls.append(reason)
        manager.quantities_at_call.append(int(broker.quantity))
        if len(manager.calls) == 1:
            broker.quantity = 30
            broker.order_status = "CANCELLED"
            broker.filled_quantity = 35
            return manager.result
        broker.quantity = 0
        broker.order_status = "COMPLETE"
        broker.filled_quantity = 30
        return manager.retry_result

    manager.emergency_stop = _partial_then_retry  # type: ignore[method-assign]

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.quantities_at_call == [65, 30]
    assert outcome["retry_remaining_quantity"] == 30
    assert outcome["broker_confirmed_flat"] is True


def test_retry_does_not_submit_while_protective_stop_or_reduce_is_open() -> None:
    broker = _Broker(
        quantity=65,
        order_status="OPEN",
        filled_quantity=0,
        stop_status="TRIGGER PENDING",
    )
    manager = _EmergencyManager(_submitted_result(), broker=broker)

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.calls == ["daily_loss_limit"]
    assert outcome["retry_blocked_open_order"] is True
    assert outcome["watchdog_supervision"] is True
    assert outcome["broker_confirmed_flat"] is False


def test_unresolved_exposure_stays_under_watchdog_after_retry_exhausted() -> None:
    broker = _Broker(
        quantity=65,
        order_status="REJECTED",
        filled_quantity=0,
        stop_status="CANCELLED",
    )
    manager = _EmergencyManager(
        {
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "error": "missing_order_id"}],
            },
        },
        broker=broker,
        retry_result={
            "kill_switch": True,
            "reason": "daily_loss_limit",
            "cancel": {"cancelled": ["stop-1"], "failed": []},
            "flatten": {
                "cancel": {"cancelled": ["stop-1"], "failed": []},
                "submitted": [],
                "failed": [{"symbol": SYMBOL, "error": "missing_order_id"}],
            },
        },
    )

    outcome = risk_breaker_emergency_flatten(manager, "daily_loss_limit")

    assert manager.calls == ["daily_loss_limit", "daily_loss_limit"]
    assert outcome["unresolved_exposure_escalation"] is True
    assert outcome["watchdog_supervision"] is True
    source = inspect.getsource(initialize_components)
    handler_idx = source.find("def _handle_risk_breaker")
    callback_idx = source.find("risk_manager.alert_callback = _handle_risk_breaker")
    handler_src = source[handler_idx:callback_idx]
    assert "watchdog_supervision" in handler_src
    assert "bracket_manager.stop" not in handler_src


def test_elite_capital_fraction_honors_configured_pct() -> None:
    assert configured_elite_capital_fraction(1.5) == 0.015
    assert configured_elite_capital_fraction(2.0) == 0.02
    assert configured_elite_capital_fraction(15.0) == 0.15
    source = inspect.getsource(configured_elite_capital_fraction)
    assert "existing-exposure admission threshold" in source
    assert "tracked_exposure < balance * capital_fraction" in source


def test_live_invalid_elite_position_size_pct_fails_closed() -> None:
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(0.0, live=True)
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(-1.5, live=True)
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(math.nan, live=True)
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(math.inf, live=True)


def test_non_live_invalid_elite_position_size_pct_is_rejected_without_fallback() -> (
    None
):
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(0.0, live=False)
    with pytest.raises(ValueError, match="elite_position_size_pct_invalid"):
        configured_elite_capital_fraction(math.nan, live=False)


def test_initialize_components_source_drops_silent_boost_and_raw_flatten() -> None:
    source = inspect.getsource(initialize_components)
    assert "FORCE-BOOSTING Position Size" not in source
    assert "elite_fraction_boosted" not in source
    assert "raw_pct = 15.0" not in source
    assert "risk_breaker_emergency_flatten" in source
    flatten_idx = source.find("def _flatten_positions")
    handler_idx = source.find("def _handle_risk_breaker")
    assert handler_idx != -1
    handler_src = source[handler_idx:]
    assert "place_order(" not in handler_src.split("risk_manager.alert_callback")[0]
    if flatten_idx != -1:
        flatten_src = source[flatten_idx:handler_idx]
        assert "place_order(" not in flatten_src
        assert 'intent="REDUCE"' not in flatten_src or "emergency_stop" in flatten_src


def test_risk_breaker_handler_reports_five_flatten_states() -> None:
    source = inspect.getsource(initialize_components)
    handler_idx = source.find("def _handle_risk_breaker")
    callback_idx = source.find("risk_manager.alert_callback = _handle_risk_breaker")
    handler_src = source[handler_idx:callback_idx]
    flatten_at = handler_src.find("risk_breaker_emergency_flatten")
    disable_at = handler_src.find("set_live_enabled(False)")
    assert flatten_at != -1
    assert disable_at != -1
    assert flatten_at < disable_at
    for field in (
        "flatten_requested",
        "reduce_order_submitted",
        "partially_filled",
        "broker_confirmed_flat",
        "unresolved_exposure_escalation",
    ):
        assert field in handler_src
    assert "bracket_manager.stop" not in handler_src
    assert "reconcile" not in handler_src or "stop" not in handler_src


def test_entry_halt_does_not_disable_close_validation_or_reconcile_gate() -> None:
    close_source = inspect.getsource(RiskManager.validate_close_position)
    assert "must never turn a risk halt into a position-exit veto" in close_source
    assert "return True" in close_source

    source = inspect.getsource(_should_reconcile_now)
    assert "enable_live" not in source
    assert "live_orders_armed" not in source
    assert "shadow_mode_enabled" not in source


class _PaperFlattenManager:
    def __init__(self) -> None:
        self._logger = __import__("logging").getLogger(__name__)
        self.sent: list[dict[str, object]] = []
        self._broker = self
        self._positions = [{"tradingsymbol": SYMBOL, "quantity": 65, "product": "MIS"}]

    def is_live_mode(self) -> bool:
        return False

    def get_positions(self):
        return list(self._positions)

    def place_order(self, **kwargs: object) -> str:
        self.sent.append(dict(kwargs))
        return "flat-1"


def test_emergency_flatten_still_submits_reduce_after_live_entries_disabled() -> None:
    manager = _PaperFlattenManager()

    result = flatten_all(manager, reason="post_trip_retry", cancel_first=False)

    assert result["submitted"]
    assert manager.sent[0]["intent"] == "REDUCE"
    assert manager.sent[0]["symbol"] == SYMBOL
