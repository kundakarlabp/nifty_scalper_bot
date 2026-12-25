from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nifty_scalper_bot.execution.ledger_bracket_manager import LedgerBracketManager
from nifty_scalper_bot.execution.order_manager_core import (
    OrderManager,
    OrderSubmissionRejected,
)
from nifty_scalper_bot.execution.position_manager import Position, PositionManager
from nifty_scalper_bot.utils.rate_limiter import RateLimiter

SYMBOL = "NFO:NIFTY26DEC24500CE"


def _configure_live_sim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")


def test_terminal_unknown_order_does_not_pop_unrelated_sibling_quarantine(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    pm.set_broker_client(
        SimpleNamespace(
            get_positions=lambda **_k: [
                {
                    "tradingsymbol": "NIFTY26DEC24500CE",
                    "exchange": "NFO",
                    "product": "MIS",
                    "quantity": 65,
                }
            ]
        )
    )
    # OID-A is an open external order -> quarantines SYMBOL.
    pm.apply_broker_order_update(
        "OID-A",
        {
            "order_id": "OID-A",
            "symbol": SYMBOL,
            "side": "BUY",
            "quantity": 65,
            "filled_quantity": 0,
            "status": "OPEN",
            "product": "MIS",
        },
    )
    assert SYMBOL in pm.get_quarantined_broker_exposures()

    # OID-B on the same symbol finishes cancelled with zero fill.
    # Sibling OID-A is still non-terminal, so quarantine MUST remain active!
    pm.apply_broker_order_update(
        "OID-B",
        {
            "order_id": "OID-B",
            "symbol": SYMBOL,
            "side": "BUY",
            "quantity": 65,
            "filled_quantity": 0,
            "status": "CANCELLED",
            "product": "MIS",
        },
    )
    quarantined = pm.get_quarantined_broker_exposures()
    assert isinstance(quarantined, dict)
    assert SYMBOL in quarantined, "sibling terminal order wiped active quarantine"
    assert quarantined[SYMBOL].get("order_id") == "OID-A"


def test_position_manager_exposes_post_pnl_blocker_methods_and_conservative_pnl(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    for name in (
        "current_position_reconciliation_blocker",
        "current_orphan_position_blocker",
        "current_exit_lifecycle_blocker",
        "conservative_realized_pnl",
    ):
        assert callable(getattr(pm, name, None)), f"missing {name} on PositionManager"

    assert pm.current_position_reconciliation_blocker() is None
    assert pm.current_orphan_position_blocker() is None
    assert pm.current_exit_lifecycle_blocker() is None

    pm._consecutive_reconcile_failures = 2
    pm._last_reconcile_error = "timeout"
    assert pm.current_position_reconciliation_blocker() is not None
    pm._consecutive_reconcile_failures = 0
    pm._last_reconcile_error = None

    with pm._lock:
        from datetime import datetime, timezone

        pm._positions[SYMBOL] = Position(
            symbol=SYMBOL,
            side="LONG",
            quantity=65,
            entry_price=100.0,
            current_price=100.0,
            entry_time=datetime.now(timezone.utc),
            order_id=None,
        )
    assert pm.current_orphan_position_blocker() == "broker_synced_unmanaged_position"
    with pm._lock:
        pm._positions.clear()

    # Conservative realized P&L picks the larger loss (-700 vs -500).
    with pm._lock:
        pm._local_realized_pnl = -500.0
        pm._broker_realized_pnl = -700.0
        pm._session_opening_realized_baseline = 0.0
        pm._refresh_realized_pnl_locked()
    assert pm.conservative_realized_pnl() == pytest.approx(-700.0)


def test_order_submission_rejected_releases_entry_inflight_reservation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_live_sim(monkeypatch, tmp_path)

    class _RejectBroker:
        is_simulated_adapter = True

        def get_orders(self, **_k: Any) -> list[dict[str, Any]]:
            return []

        def get_positions(self, **_k: Any) -> list[dict[str, Any]]:
            return []

        def place_order(self, **_k: Any) -> Any:
            raise OrderSubmissionRejected("RMS margin reject")

    class _Resolver:
        def get_lot_size(self, _s: str) -> int:
            return 65

    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    om = OrderManager(
        broker_client=_RejectBroker(),
        position_manager=pm,
        rate_limiter=RateLimiter(),
    )
    om.set_instrument_resolver(_Resolver())
    om._allow_entry_with_stale_margin = True

    oid = om.place_order(
        symbol=SYMBOL,
        side="BUY",
        quantity=65,
        order_type="LIMIT",
        price=100.0,
        stop_loss=90.0,
        take_profit=120.0,
        intent="ENTRY",
        product="MIS",
    )
    assert oid is None
    assert SYMBOL not in om._entries_in_flight


def test_ledger_blocked_operations_use_lock_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")
    bm = LedgerBracketManager(
        order_manager=SimpleNamespace(
            _broker=None, cancel_order=lambda _o: True, place_order=lambda **_k: "x"
        )
    )
    errors: list[Exception] = []

    def mutator() -> None:
        try:
            for i in range(100):
                b = SimpleNamespace(
                    bracket_id=f"B-{i}",
                    symbol=SYMBOL,
                    last_exit_error=None,
                    updated_at=0.0,
                )
                bm._block_ledger_release(b, reason="test", payload={})
                bm._clear_ledger_release(b)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(100):
                _ = bm.has_unresolved_exit()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=mutator)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join(5.0)
    t2.join(5.0)
    assert errors == []
    assert bm._ledger_blocked == {}
