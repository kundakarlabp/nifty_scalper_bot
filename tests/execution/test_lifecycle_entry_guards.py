from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from nifty_scalper_bot.execution import native_entry_gate
from nifty_scalper_bot.execution.ownership import BoundBracketManager
from nifty_scalper_bot.execution.position_manager import PositionManager


class _Result:
    def __init__(self, *, accepted: bool, order_id: str | None, reason: str, details: dict[str, Any], broker_attempted: bool) -> None:
        self.accepted = accepted
        self.order_id = order_id
        self.reason = reason
        self.details = details
        self.broker_attempted = broker_attempted


class _BaseModule:
    TradePlanSubmitResult = _Result
    ManagedOrderResult = _Result


class _Manager:
    def __init__(self, provider: Any) -> None:
        self._unresolved_exit_provider = provider
        self._last_order_decision: dict[str, Any] = {}
        self.skip_reasons: list[str] = []
        self._logger = SimpleNamespace(critical=lambda *_args, **_kwargs: None)

    def set_last_skip_reason(self, reason: str) -> None:
        self.skip_reasons.append(reason)

    def is_live_mode(self) -> bool:
        return True


def test_native_entry_gate_refreshes_broker_pnl_before_blocking() -> None:
    state = {"blocker": "pnl_baseline_uninitialized", "reconcile_calls": 0}

    def reconcile_now() -> bool:
        state["reconcile_calls"] += 1
        state["blocker"] = None
        return True

    provider = SimpleNamespace(
        current_entry_blocker=lambda: state["blocker"],
        has_unresolved_exit=lambda: False,
    )
    manager = _Manager(provider)
    manager._positions = SimpleNamespace(reconcile_now=reconcile_now)

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "place_order",
        (),
        {"intent": "ENTRY"},
    )

    assert result is native_entry_gate.NO_BLOCK
    assert state["reconcile_calls"] == 1
    assert manager._last_order_decision == {}
    assert manager.skip_reasons == []


def test_native_entry_gate_uses_authoritative_broker_snapshot_for_pnl(
    tmp_path,
) -> None:
    position_manager = PositionManager(state_file=str(tmp_path / "positions.json"))
    position_manager.require_pnl_session_baseline()
    position_manager.set_broker_client(
        SimpleNamespace(get_positions=lambda: {"net": []})
    )
    provider = SimpleNamespace(
        current_entry_blocker=position_manager.current_pnl_reconciliation_blocker,
        has_unresolved_exit=lambda: False,
    )
    manager = _Manager(provider)
    manager._positions = position_manager

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "place_order",
        (),
        {"intent": "ENTRY"},
    )

    assert result is native_entry_gate.NO_BLOCK
    assert position_manager.current_pnl_reconciliation_blocker() is None
    assert position_manager.pnl_reconciliation_snapshot()["baseline_source"] == (
        "validated_broker_empty_snapshot"
    )


def test_native_entry_gate_keeps_pnl_block_when_broker_refresh_fails() -> None:
    provider = SimpleNamespace(
        current_entry_blocker=lambda: "pnl_reconciliation_mismatch",
    )
    manager = _Manager(provider)
    manager._positions = SimpleNamespace(reconcile_now=lambda: False)

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (object(),),
        {},
    )

    assert result.accepted is False
    assert result.reason == "pnl_reconciliation_mismatch"
    assert result.details["pnl_reconcile_attempted"] is True
    assert result.details["pnl_reconcile_success"] is False


def _base_place_order(_manager: Any, *, intent: str | None = None, tag: str | None = None) -> None:
    return None


def _bound_manager(position_manager: Any) -> BoundBracketManager:
    order_manager = SimpleNamespace(_position_manager=position_manager)
    manager = BoundBracketManager.__new__(BoundBracketManager)
    manager.order_manager = order_manager
    manager.has_unresolved_exit = lambda: False
    return manager


def test_native_entry_gate_blocks_generic_provider_reason() -> None:
    provider = SimpleNamespace(current_entry_blocker=lambda: "pnl_reconciliation_mismatch")
    manager = _Manager(provider)

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (object(),),
        {},
    )

    assert result.accepted is False
    assert result.reason == "pnl_reconciliation_mismatch"
    assert result.broker_attempted is False
    assert result.details["provider_blocker"] is True
    assert manager._last_order_decision["block_reason"] == "pnl_reconciliation_mismatch"
    assert manager.skip_reasons == ["pnl_reconciliation_mismatch"]


def test_native_entry_gate_fails_closed_when_provider_raises() -> None:
    def _broken() -> str:
        raise RuntimeError("position manager unavailable")

    manager = _Manager(SimpleNamespace(current_entry_blocker=_broken))

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (object(),),
        {},
    )

    assert result.accepted is False
    assert result.reason == "entry_blocker_provider_error"
    assert "RuntimeError" in result.details["provider_error"]
    assert result.broker_attempted is False


def test_protective_order_is_not_stopped_by_entry_blocker() -> None:
    provider = SimpleNamespace(current_entry_blocker=lambda: "unresolved_terminal_order")
    manager = _Manager(provider)

    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "place_order",
        (),
        {"intent": "EXIT", "tag": "risk-reduction"},
    )

    assert result is native_entry_gate.NO_BLOCK
    assert manager._last_order_decision == {}


def test_bound_bracket_manager_surfaces_position_manager_reason() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: "pnl_reconciliation_mismatch",
        unresolved_terminal_summary=lambda: {"count": 0},
    )
    manager = _bound_manager(position_manager)

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "pnl_reconciliation_mismatch"
    assert blocker["block_source"] == "current_pnl_reconciliation_blocker"
    assert blocker["broker_attempted"] is False


def test_bound_bracket_manager_surfaces_unresolved_terminal_summary() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: None,
        current_position_reconciliation_blocker=lambda: None,
        current_orphan_position_blocker=lambda: None,
        current_exit_lifecycle_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 2, "oldest_age_s": 17.5},
    )
    manager = _bound_manager(position_manager)

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "unresolved_terminal_order"
    assert blocker["unresolved_terminal_count"] == 2
    assert blocker["oldest_unresolved_terminal_age_s"] == 17.5


def test_bound_bracket_manager_blocks_unmanaged_broker_synced_positions() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: None,
        current_position_reconciliation_blocker=lambda: None,
        current_orphan_position_blocker=lambda: None,
        current_exit_lifecycle_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 0},
        get_open_positions=lambda: [SimpleNamespace(symbol="NFO:NIFTY2662324050PE", order_id=None)],
    )
    manager = _bound_manager(position_manager)

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "broker_synced_unmanaged_position"
    assert blocker["unmanaged_position_count"] == 1


def test_bound_bracket_manager_blocks_unhealthy_reconciliation_state() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 0},
        get_open_positions=lambda: [],
        _consecutive_reconcile_failures=2,
        _last_reconcile_error="fetch_error",
    )
    manager = _bound_manager(position_manager)

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "position_reconciliation_unhealthy"
    assert blocker["consecutive_reconcile_failures"] == 2
    assert blocker["last_reconcile_error"] == "fetch_error"


def test_bound_bracket_skips_pnl_but_keeps_later_safety_blocker() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: "pnl_reconciliation_mismatch",
        current_position_reconciliation_blocker=lambda: (
            "position_reconciliation_failed"
        ),
        current_orphan_position_blocker=lambda: None,
        current_exit_lifecycle_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 0},
        get_open_positions=lambda: [],
    )
    manager = _bound_manager(position_manager)

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "position_reconciliation_failed"
    assert blocker["block_source"] == "current_position_reconciliation_blocker"


def test_bound_bracket_skips_pnl_when_canonical_safety_is_clear() -> None:
    position_manager = SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: "pnl_baseline_uninitialized",
        current_position_reconciliation_blocker=lambda: None,
        current_orphan_position_blocker=lambda: None,
        current_exit_lifecycle_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 0},
        get_open_positions=lambda: [],
        _consecutive_reconcile_failures=0,
        _last_reconcile_error=None,
    )
    manager = _bound_manager(position_manager)

    assert manager.current_entry_blocker() is None


def test_bound_bracket_manager_keeps_unresolved_bracket_priority() -> None:
    position_manager = SimpleNamespace(current_pnl_reconciliation_blocker=lambda: "pnl_reconciliation_mismatch")
    order_manager = SimpleNamespace(_position_manager=position_manager)
    manager = BoundBracketManager.__new__(BoundBracketManager)
    manager.order_manager = order_manager
    manager.has_unresolved_exit = lambda: True
    manager.get_first_unresolved_exit_bracket_id = lambda: "bracket-1"

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "unresolved_exit_position"
    assert blocker["bracket_id"] == "bracket-1"


def test_current_entry_blocker_is_read_only() -> None:
    broker = SimpleNamespace(get_positions=lambda: (_ for _ in ()).throw(AssertionError("broker called")))
    order_manager = SimpleNamespace(_position_manager=None, _broker=broker)
    manager = BoundBracketManager.__new__(BoundBracketManager)
    manager.order_manager = order_manager
    state = {"managed": True, "unresolved": True}
    manager.has_unresolved_exit = lambda: state["unresolved"]
    manager.get_first_unresolved_exit_bracket_id = lambda: "entry-1"
    reconcile_calls = 0

    def forbidden_reconcile(_symbol: str) -> None:
        nonlocal reconcile_calls
        reconcile_calls += 1
        raise AssertionError("reconcile called")

    manager.reconcile_symbol_flat = forbidden_reconcile

    before = {
        "unresolved": state["unresolved"],
        "managed": state["managed"],
    }
    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "unresolved_exit_position"
    assert reconcile_calls == 0
    assert state == before


def _canonical_position_contract() -> SimpleNamespace:
    return SimpleNamespace(
        current_entry_protection_blocker=lambda: None,
        current_pnl_reconciliation_blocker=lambda: None,
        current_position_reconciliation_blocker=lambda: None,
        current_orphan_position_blocker=lambda: None,
        current_exit_lifecycle_blocker=lambda: None,
        unresolved_terminal_summary=lambda: {"count": 0},
        get_open_positions=lambda: [],
    )


def _live_bound_manager_with_core_positions(positions: Any) -> BoundBracketManager:
    manager = BoundBracketManager.__new__(BoundBracketManager)
    manager.order_manager = SimpleNamespace(_positions=positions)
    manager.has_unresolved_exit = lambda: False
    manager._is_live_execution = lambda: True
    return manager


def test_live_bracket_reads_the_order_managers_canonical_positions() -> None:
    positions = _canonical_position_contract()
    positions.current_entry_protection_blocker = lambda: "broker_state_unverified"
    manager = _live_bound_manager_with_core_positions(positions)
    # A compatibility alias must not override the actual OrderManager owner.
    manager.order_manager._position_manager = _canonical_position_contract()

    blocker = manager.current_entry_blocker()

    assert blocker is not None
    assert blocker["block_reason"] == "broker_state_unverified"
    assert blocker["block_source"] == "current_entry_protection_blocker"


def test_live_bracket_rejects_missing_or_failed_position_evidence() -> None:
    def failed():
        raise TypeError("unavailable")

    assert (
        _live_bound_manager_with_core_positions(None).current_entry_blocker()
        is not None
    )
    missing_owner = _live_bound_manager_with_core_positions(None)
    missing_owner.order_manager._position_manager = _canonical_position_contract()
    assert missing_owner.current_entry_blocker() is not None
    for method in (
        "current_entry_protection_blocker",
        "current_pnl_reconciliation_blocker",
        "current_position_reconciliation_blocker",
        "current_orphan_position_blocker",
        "current_exit_lifecycle_blocker",
        "unresolved_terminal_summary",
        "get_open_positions",
    ):
        positions = _canonical_position_contract()
        setattr(positions, method, failed)
        blocker = _live_bound_manager_with_core_positions(
            positions
        ).current_entry_blocker()
        assert blocker is not None, method
        assert blocker["block_reason"] == "entry_blocker_provider_error", method

    positions = _canonical_position_contract()
    del positions.current_entry_protection_blocker
    assert (
        _live_bound_manager_with_core_positions(positions).current_entry_blocker()
        is not None
    )
    positions = _canonical_position_contract()
    positions.unresolved_terminal_summary = lambda: None
    assert (
        _live_bound_manager_with_core_positions(positions).current_entry_blocker()
        is not None
    )


def test_live_bracket_rejects_malformed_position_safety_snapshots() -> None:
    for value in ({}, {"count": -1}, {"count": True}, []):
        positions = _canonical_position_contract()
        positions.unresolved_terminal_summary = lambda: value
        assert (
            _live_bound_manager_with_core_positions(positions).current_entry_blocker()
            is not None
        )
    for value in (None, {}, "not-a-position", [None]):
        positions = _canonical_position_contract()
        positions.get_open_positions = lambda: value
        assert (
            _live_bound_manager_with_core_positions(positions).current_entry_blocker()
            is not None
        )
    positions = _canonical_position_contract()
    positions.current_entry_protection_blocker = lambda: False
    assert (
        _live_bound_manager_with_core_positions(positions).current_entry_blocker()
        is not None
    )


def test_live_bracket_accepts_verified_clear_canonical_positions() -> None:
    assert (
        _live_bound_manager_with_core_positions(
            _canonical_position_contract()
        ).current_entry_blocker()
        is None
    )


def test_live_native_entry_gate_consumes_real_position_owner(tmp_path) -> None:
    positions = PositionManager(state_file=str(tmp_path / "positions.json"))
    positions._consecutive_reconcile_failures = 1
    bracket_manager = _live_bound_manager_with_core_positions(positions)
    order_manager = _Manager(bracket_manager)
    order_manager._positions = positions

    result = native_entry_gate.block_result(
        order_manager,
        _BaseModule,
        _base_place_order,
        "place_order",
        (),
        {"intent": "ENTRY"},
    )

    assert result is None  # place_order's blocked return contract
    assert order_manager._last_order_decision["block_reason"] == (
        "position_reconciliation_unhealthy"
    )


def test_live_entry_requires_the_canonical_bracket_provider() -> None:
    for provider in (
        None,
        SimpleNamespace(has_unresolved_exit=lambda: False),
        SimpleNamespace(current_entry_blocker=lambda: None),
    ):
        manager = _Manager(provider)
        plan = SimpleNamespace(intent="ENTRY")
        result = native_entry_gate.block_result(
            manager,
            _BaseModule,
            _base_place_order,
            "submit_trade_plan_result",
            (plan,),
            {},
        )
        assert result is not native_entry_gate.NO_BLOCK
        assert result.accepted is False
        assert result.reason == "position_safety_provider_unavailable"
        assert result.broker_attempted is False


def test_missing_live_provider_does_not_disable_explicit_protective_exits() -> None:
    manager = _Manager(None)
    for intent in ("EXIT", "REDUCE"):
        plan = SimpleNamespace(intent=intent)
        for method, args, kwargs in (
            ("place_order", (), {"intent": intent}),
            ("submit_trade_plan_result", (plan,), {}),
            ("submit_trade_plan", (plan,), {}),
            ("place_managed_order_result", (), {"intent": intent}),
            ("place_managed_order", (), {"intent": intent}),
        ):
            result = native_entry_gate.block_result(
                manager, _BaseModule, _base_place_order, method, args, kwargs
            )
            assert result is native_entry_gate.NO_BLOCK, (method, intent)


def test_unknown_live_mode_cannot_treat_missing_provider_as_clear() -> None:
    manager = _Manager(None)

    def unavailable() -> bool:
        raise RuntimeError("mode unavailable")

    manager.is_live_mode = unavailable
    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (SimpleNamespace(intent="ENTRY"),),
        {},
    )
    assert result is not native_entry_gate.NO_BLOCK
    assert result.accepted is False
    assert result.reason == "entry_blocker_provider_error"
    assert (
        native_entry_gate.block_result(
            manager,
            _BaseModule,
            _base_place_order,
            "place_order",
            (),
            {"tag": "EXIT_HARD_SL"},
        )
        is None
    )
    assert (
        manager._last_order_decision["block_reason"] == "entry_blocker_provider_error"
    )


def test_live_exit_state_must_be_explicitly_known() -> None:
    provider = SimpleNamespace(
        current_entry_blocker=lambda: None,
        has_unresolved_exit=lambda: None,
    )
    manager = _Manager(provider)
    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (SimpleNamespace(intent="ENTRY"),),
        {},
    )
    assert result is not native_entry_gate.NO_BLOCK
    assert result.accepted is False
    assert result.reason == "unresolved_exit_position"


def test_live_entry_cannot_claim_protective_legacy_flags() -> None:
    manager = _Manager(None)
    assert (
        native_entry_gate.block_result(
            manager,
            _BaseModule,
            _base_place_order,
            "place_order",
            (),
            {"intent": "ENTRY", "reduce_only": True, "tag": "EXIT_HARD_SL"},
        )
        is None
    )
    assert manager._last_order_decision["block_reason"] == (
        "position_safety_provider_unavailable"
    )


def test_nonlive_compatibility_does_not_require_bracket_provider() -> None:
    manager = _Manager(None)
    manager.is_live_mode = lambda: False
    result = native_entry_gate.block_result(
        manager,
        _BaseModule,
        _base_place_order,
        "submit_trade_plan_result",
        (SimpleNamespace(intent="ENTRY"),),
        {},
    )
    assert result is native_entry_gate.NO_BLOCK
