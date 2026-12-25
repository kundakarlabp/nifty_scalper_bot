"""Deterministic concurrency & latency regressions for T1-05 / T1-06."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from nifty_scalper_bot.execution.bracket_core import (
    BracketExitLifecycle,
    BracketManager,
    BracketState,
)
from nifty_scalper_bot.execution.order_manager_core import (
    OrderDetails,
    OrderManager,
    OrderStatus,
)
from nifty_scalper_bot.utils.rate_limiter import RateLimiter

SYMBOL = "NFO:NIFTY26DEC25000CE"


class _DelayedPositions:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.applied: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def apply_broker_order_update(self, order_id: str, payload: dict[str, Any]) -> None:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._lock:
            self.applied.append({"order_id": order_id, **payload})

    def update_order_status(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _DelayedBracketSpy:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.confirmed: list[tuple[str, float, int | None]] = []
        self._lock = threading.Lock()

    def register_virtual_bracket(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def get_bracket(self, entry_id: str) -> Any:
        return type(
            "BracketStub",
            (),
            {"entry_confirmed": True, "active": True, "entry_order_id": entry_id},
        )()

    def confirm_entry_fill(
        self, order_id: str, price: float, filled_qty: int | None = None
    ) -> None:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        with self._lock:
            self.confirmed.append((order_id, price, filled_qty))

    def is_symbol_managed(self, _symbol: str) -> bool:
        return True

    def has_unresolved_exit(self) -> bool:
        return False


class _ControlledConcurrencyBroker:
    is_simulated_adapter = True

    def __init__(
        self,
        *,
        io_delay_s: float = 0.0,
        cancel_status: str = "CANCELLED",
        position_rows: list[dict[str, Any]] | None = None,
        on_place_hook: Any = None,
    ) -> None:
        self.io_delay_s = io_delay_s
        self.cancel_status = cancel_status
        self.position_rows = position_rows
        self.on_place_hook = on_place_hook
        self.place_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        if self.io_delay_s > 0:
            time.sleep(self.io_delay_s)
        return {"order_id": order_id, "status": "ok"}

    def get_orders(self, *, allow_cache_fallback: bool = True) -> list[dict[str, Any]]:
        if self.io_delay_s > 0:
            time.sleep(self.io_delay_s)
        return [
            {
                "order_id": "EXIT-1",
                "status": self.cancel_status,
                "filled_quantity": 0,
                "pending_quantity": 0,
            }
        ]

    def get_positions(self) -> list[dict[str, Any]]:
        if self.io_delay_s > 0:
            time.sleep(self.io_delay_s)
        if self.position_rows is not None:
            return list(self.position_rows)
        return [
            {
                "symbol": SYMBOL,
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "product": "MIS",
                "quantity": 65,
                "average_price": 100.0,
                "last_price": 100.0,
            }
        ]

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        if self.io_delay_s > 0:
            time.sleep(self.io_delay_s)
        if callable(self.on_place_hook):
            self.on_place_hook()
        with self._lock:
            self.place_calls.append(dict(kwargs))
            order_id = f"MKT-{len(self.place_calls)}"
        return {"order_id": order_id, "status": "ok"}


def _configure_live_sim(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(data_dir))


def _workspace_data_dir(tmp_path: Path) -> Path:
    """Use a non-/tmp path only where LIVE storage guard enforces non-ephemeral."""
    return tmp_path


def test_order_manager_lock_not_held_during_position_bracket_or_save_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_live_sim(monkeypatch, tmp_path)
    om = OrderManager(
        broker_client=_ControlledConcurrencyBroker(),
        position_manager=_DelayedPositions(0.15),
        rate_limiter=RateLimiter(),
    )
    om._bracket_manager = _DelayedBracketSpy(0.15)
    om._orders["ENT-1"] = OrderDetails(
        order_id="ENT-1",
        symbol=SYMBOL,
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=100.0,
        stop_loss=90.0,
        take_profit=120.0,
        intent="ENTRY",
        status=OrderStatus.PENDING,
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )
    om.save_orders = lambda: time.sleep(0.15)  # type: ignore[method-assign]

    started = threading.Event()
    wait_ms: list[float] = []

    def probe() -> None:
        started.wait(2.0)
        time.sleep(0.02)
        t0 = time.perf_counter()
        with om._lock:
            wait_ms.append((time.perf_counter() - t0) * 1000.0)

    thread = threading.Thread(target=probe)
    thread.start()
    started.set()
    om._apply_broker_order_update(
        {
            "order_id": "ENT-1",
            "status": "COMPLETE",
            "filled_quantity": 65,
            "average_price": 100.0,
        }
    )
    thread.join(2.0)

    assert wait_ms and wait_ms[0] < 50.0
    assert om._orders["ENT-1"].applied_filled_quantity == 65


def test_bracket_escalation_does_not_hold_lock_during_broker_io(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    broker = _ControlledConcurrencyBroker(io_delay_s=0.12)

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, order_id: str) -> bool:
            time.sleep(0.12)
            return True

        def place_order(self, **_kwargs: Any) -> str:
            time.sleep(0.12)
            return "MKT-1"

    bm = BracketManager(order_manager=_OM())
    bm.register_virtual_bracket(
        order_id="ENT-2",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = bm.get_bracket("ENT-2")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    started = threading.Event()
    wait_ms: list[float] = []

    def probe() -> None:
        started.wait(2.0)
        time.sleep(0.02)
        t0 = time.perf_counter()
        bm.get_bracket("ENT-2")
        wait_ms.append((time.perf_counter() - t0) * 1000.0)

    thread = threading.Thread(target=probe)
    thread.start()
    started.set()
    plan = bm._reserve_exit_escalation_locked(bracket, "timeout")
    assert plan is not None
    bm._dispatch_reserved_exit_escalation(plan)
    thread.join(2.0)

    assert wait_ms and wait_ms[0] < 50.0
    assert bracket.exit_order_id == "MKT-1"


def test_abba_deadlock_between_order_update_and_escalation_eliminated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_live_sim(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOW_EPHEMERAL_BRACKET_STORAGE", "true")
    om = OrderManager(
        broker_client=_ControlledConcurrencyBroker(io_delay_s=0.04),
        position_manager=_DelayedPositions(0.0),
        rate_limiter=RateLimiter(),
    )
    bm = BracketManager(order_manager=om)
    bm._get_storage_path = lambda: tmp_path / "virtual_brackets.json"  # type: ignore[method-assign]
    om._bracket_manager = bm
    om._orders["ENT-3"] = OrderDetails(
        order_id="ENT-3",
        symbol=SYMBOL,
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=100.0,
        stop_loss=90.0,
        take_profit=120.0,
        intent="ENTRY",
        status=OrderStatus.PENDING,
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )
    om._orders["EXIT-1"] = OrderDetails(
        order_id="EXIT-1",
        symbol=SYMBOL,
        side="SELL",
        order_type="LIMIT",
        quantity=65,
        price=95.0,
        status=OrderStatus.PENDING,
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )
    bm.register_virtual_bracket(
        order_id="ENT-3",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = bm.get_bracket("ENT-3")
    assert bracket is not None
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    barrier = threading.Barrier(2)
    done_a = threading.Event()
    done_b = threading.Event()

    def thread_a() -> None:
        barrier.wait(1.0)
        om._apply_broker_order_update(
            {
                "order_id": "ENT-3",
                "status": "COMPLETE",
                "filled_quantity": 65,
                "average_price": 100.0,
            }
        )
        done_a.set()

    def thread_b() -> None:
        barrier.wait(1.0)
        bm._escalate_exit_locked(bracket, "abba_test")
        done_b.set()

    ta = threading.Thread(target=thread_a, daemon=True)
    tb = threading.Thread(target=thread_b, daemon=True)
    t0 = time.perf_counter()
    ta.start()
    tb.start()
    completed = done_a.wait(1.5) and done_b.wait(1.5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert completed is True
    assert elapsed_ms < 1200.0


def test_escalation_retries_after_unconfirmed_cancel_and_deduplicates_concurrent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    broker = _ControlledConcurrencyBroker(io_delay_s=0.05, cancel_status="OPEN")
    place_calls: list[dict[str, Any]] = []

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, order_id: str) -> bool:
            return True

        def place_order(self, **kwargs: Any) -> str:
            time.sleep(0.05)
            place_calls.append(kwargs)
            return f"MKT-{len(place_calls)}"

    bm = BracketManager(order_manager=_OM())
    bm.register_virtual_bracket(
        order_id="ENT-4",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = bm.get_bracket("ENT-4")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    # First attempt blocked because cancel is still OPEN -> must NOT permanently lock.
    bm._escalate_exit_locked(bracket, "first_try")
    assert place_calls == []
    assert bracket._market_escalation_fired is False

    # Broker confirms cancellation -> concurrent dual escalation sends only one order.
    broker.cancel_status = "CANCELLED"
    barrier = threading.Barrier(2)

    def run_esc() -> None:
        barrier.wait(1.0)
        bm._escalate_exit_locked(bracket, "retry")

    t1 = threading.Thread(target=run_esc)
    t2 = threading.Thread(target=run_esc)
    t1.start()
    t2.start()
    t1.join(2.0)
    t2.join(2.0)

    assert len(place_calls) == 1
    assert bracket.exit_order_id == "MKT-1"
    assert bracket._market_escalation_fired is True


def test_escalation_records_late_order_id_even_if_generation_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    broker = _ControlledConcurrencyBroker()
    holder: dict[str, BracketState] = {}

    def _bump_generation() -> None:
        b = holder["bracket"]
        b._escalation_generation = int(getattr(b, "_escalation_generation", 0)) + 1

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, order_id: str) -> bool:
            return True

        def place_order(self, **_kwargs: Any) -> str:
            _bump_generation()
            return "MKT-LATE-1"

    bm = BracketManager(order_manager=_OM())
    bm.register_virtual_bracket(
        order_id="ENT-5",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = bm.get_bracket("ENT-5")
    assert bracket is not None
    holder["bracket"] = bracket
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    bm._escalate_exit_locked(bracket, "late_ack")

    assert bracket.exit_order_id == "MKT-LATE-1"
    assert bracket.exit_state == BracketExitLifecycle.EXIT_FAILED_ESCALATED.value


def test_escalation_scopes_residual_snapshot_by_bracket_product(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    broker = _ControlledConcurrencyBroker(
        position_rows=[
            {
                "symbol": SYMBOL,
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "product": "MIS",
                "quantity": 65,
                "average_price": 100.0,
                "last_price": 100.0,
            },
            {
                "symbol": SYMBOL,
                "tradingsymbol": SYMBOL.split(":", 1)[1],
                "exchange": "NFO",
                "product": "NRML",
                "quantity": 65,
                "average_price": 100.0,
                "last_price": 100.0,
            },
        ]
    )
    place_calls: list[dict[str, Any]] = []

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, order_id: str) -> bool:
            return True

        def place_order(self, **kwargs: Any) -> str:
            place_calls.append(kwargs)
            return "MKT-MIS"

    bm = BracketManager(order_manager=_OM())
    bm.register_virtual_bracket(
        order_id="ENT-6",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
        product="MIS",
    )
    bracket = bm.get_bracket("ENT-6")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    bm._escalate_exit_locked(bracket, "product_scope")

    assert len(place_calls) == 1
    assert place_calls[0]["quantity"] == 65
    assert place_calls[0]["product"] == "MIS"


def test_concurrent_cumulative_partial_fills_apply_without_losing_delta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_live_sim(monkeypatch, tmp_path)
    positions = _DelayedPositions(0.05)
    brackets = _DelayedBracketSpy(0.03)
    om = OrderManager(
        broker_client=_ControlledConcurrencyBroker(),
        position_manager=positions,
        rate_limiter=RateLimiter(),
    )
    om._bracket_manager = brackets
    om._orders["ENT-7"] = OrderDetails(
        order_id="ENT-7",
        symbol=SYMBOL,
        side="BUY",
        order_type="LIMIT",
        quantity=130,
        price=100.0,
        stop_loss=90.0,
        take_profit=120.0,
        intent="ENTRY",
        status=OrderStatus.PENDING,
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )

    t1 = threading.Thread(
        target=om._apply_broker_order_update,
        args=(
            {
                "order_id": "ENT-7",
                "status": "OPEN",
                "filled_quantity": 65,
                "average_price": 100.0,
            },
        ),
    )
    t2 = threading.Thread(
        target=om._apply_broker_order_update,
        args=(
            {
                "order_id": "ENT-7",
                "status": "COMPLETE",
                "filled_quantity": 130,
                "average_price": 101.0,
            },
        ),
    )
    t1.start()
    time.sleep(0.01)
    t2.start()
    t1.join(3.0)
    t2.join(3.0)

    assert om._orders["ENT-7"].filled_quantity == 130
    assert om._orders["ENT-7"].applied_filled_quantity == 130
    assert max(row["filled_quantity"] for row in positions.applied) == 130


def test_confirm_entry_fill_persists_outside_lock_for_restart_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "true")
    broker = _ControlledConcurrencyBroker()

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, _order_id: str) -> bool:
            return True

        def place_order(self, **_kwargs: Any) -> str:
            return "MKT-R"

    bm1 = BracketManager(order_manager=_OM())
    bm1.register_virtual_bracket(
        order_id="ENT-RESTART",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bm1.confirm_entry_fill("ENT-RESTART", 101.0, 65)

    # Simulated process restart: brand new manager loads persisted snapshot.
    bm2 = BracketManager(order_manager=_OM())
    restored = bm2.get_bracket("ENT-RESTART")
    assert restored is not None
    assert restored.entry_confirmed is True
    assert restored.quantity == 65
    assert restored.sl_trigger_price == pytest.approx(91.0)
    assert restored.tp_trigger_price == pytest.approx(121.0)


def test_simultaneous_stop_and_watchdog_escalation_submits_only_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    broker = _ControlledConcurrencyBroker(io_delay_s=0.05)
    place_calls: list[dict[str, Any]] = []
    call_lock = threading.Lock()

    class _OM:
        def __init__(self) -> None:
            self._broker = broker

        def cancel_order(self, _order_id: str) -> bool:
            return True

        def place_order(self, **kwargs: Any) -> str:
            time.sleep(0.05)
            with call_lock:
                place_calls.append(kwargs)
                return f"MKT-ESC-{len(place_calls)}"

    bm = BracketManager(order_manager=_OM())
    bm.register_virtual_bracket(
        order_id="ENT-SIM",
        symbol=SYMBOL,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = bm.get_bracket("ENT-SIM")
    assert bracket is not None
    bracket.entry_confirmed = True
    bracket.active = True
    bracket.exit_order_id = "EXIT-1"
    bm._exit_force_market_on_escalation = True

    barrier = threading.Barrier(2)
    stop_res: list[dict[str, Any] | None] = []

    def stop_thread() -> None:
        barrier.wait(1.0)
        with bm._lock:
            stop_res.append(bm._reserve_exit_escalation_locked(bracket, "stop_breach"))
        if stop_res[-1] is not None:
            bm._dispatch_reserved_exit_escalation(stop_res[-1])

    def watchdog_thread() -> None:
        barrier.wait(1.0)
        bm._escalate_exit_locked(bracket, "watchdog_timeout")

    t1 = threading.Thread(target=stop_thread)
    t2 = threading.Thread(target=watchdog_thread)
    t1.start()
    t2.start()
    t1.join(3.0)
    t2.join(3.0)

    assert len(place_calls) == 1
    assert bracket._market_escalation_fired is True
    assert bracket._market_escalation_in_flight is False
