"""Ensure diagnostics cannot use the mutating OrderManager admission path."""

from datetime import datetime, timedelta, timezone
from threading import Lock
from types import SimpleNamespace

from nifty_scalper_bot.execution import position_manager as pm_module
from nifty_scalper_bot.execution.runtime_order_manager import RuntimeOrderManager


def test_diagnostics_read_stored_latch_and_local_provider_only():
    def forbidden(*args, **kwargs):
        raise AssertionError("a read-only diagnostic attempted broker recovery")

    ctx = SimpleNamespace(
        _kill_switch_engaged_at=None,
        _entry_lifecycle_blocker=None,
        _unresolved_exit_provider=SimpleNamespace(
            current_entry_blocker=lambda: {"block_reason": "unresolved_terminal_order"},
        ),
        current_entry_blocker=forbidden,
        is_kill_switch_active=forbidden,
        _release_resolved_entry_reconciliation_blocker=forbidden,
    )
    assert RuntimeOrderManager.read_entry_diagnostics(ctx) == {
        "precheck": "unresolved_terminal_order",
        "precheck_available": True,
        "kill_switch_latched": False,
    }
    ctx._kill_switch_engaged_at = datetime.now(timezone.utc)
    ctx._entry_lifecycle_blocker = {"block_reason": "entry_reconciliation_pending"}
    assert RuntimeOrderManager.read_entry_diagnostics(ctx) == {
        "precheck": "entry_reconciliation_pending",
        "precheck_available": True,
        "kill_switch_latched": True,
    }


def test_terminal_summary_splits_sessions_without_clearing_any_records(monkeypatch):
    now = datetime(2026, 12, 3, 1, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pm_module, "_now", lambda: now)
    rows = {
        "prior": SimpleNamespace(terminal_at=now - timedelta(days=1)),
        # This UTC date is yesterday, but this IST date is today.
        "current": SimpleNamespace(terminal_at=now - timedelta(hours=2)),
    }
    ctx = SimpleNamespace(_lock=Lock(), _unresolved_terminal_orders=rows)
    assert pm_module.PositionManager.unresolved_terminal_summary(ctx) == {
        "count": 2,
        "oldest_age_s": 86400,
        "current_session_count": 1,
        "prior_session_count": 1,
    }
    assert set(rows) == {"prior", "current"}
