"""Native entry gate shared by the explicit runtime order manager.

LIVE entries require the canonical bracket safety provider. Explicit protective
exits remain routed to the order owner even when entry evidence is unavailable.
"""

from __future__ import annotations

import inspect
from contextlib import suppress
from typing import Any, Mapping

NO_BLOCK = object()
_PROTECTIVE_INTENTS = {"EXIT", "REDUCE"}
_LEGACY_PROTECTIVE_TAG_PREFIXES = (
    "EXIT_",
    "SL_",
    "TP_",
    "EOD_",
    "PANIC",
    "FLATTEN",
    "SQUAREOFF",
)
_PROVIDER_BLOCKER_METHODS = (
    "current_entry_blocker",
    "current_execution_blocker",
    "current_reconciliation_blocker",
)
_REFRESHABLE_PNL_BLOCKERS = {
    "pnl_baseline_uninitialized",
    "pnl_session_date_unverified",
    "pnl_reconciliation_mismatch",
}


def configure_provider(manager: Any, provider: Any | None) -> None:
    manager._unresolved_exit_provider = provider
    manager._unresolved_exit_guard_installed = provider is not None


def _bound_place_order_values(
    base_place_order: Any,
    manager: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        bound = inspect.signature(base_place_order).bind_partial(
            manager,
            *args,
            **dict(kwargs),
        )
        return {key: value for key, value in bound.arguments.items() if key != "self"}
    except Exception:
        return dict(kwargs)


def _protective_place_order(
    base_place_order: Any,
    manager: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> bool:
    values = _bound_place_order_values(base_place_order, manager, args, kwargs)
    intent = str(values.get("intent") or "").strip().upper()
    if intent:
        return intent in _PROTECTIVE_INTENTS

    # Explicit legacy flags are retained for compatibility with older restored
    # non-live objects. Flags and tags do not prove a live protective intent.
    live_checker = getattr(manager, "is_live_mode", None)
    if not callable(live_checker):
        return False
    try:
        live_mode = live_checker()
    except Exception:  # noqa: BLE001 - unknown mode cannot prove protection
        return False
    if not isinstance(live_mode, bool) or live_mode:
        return False
    if bool(values.get("reduce_only")) or bool(values.get("is_exit")):
        return True

    tag = str(values.get("tag") or "").strip().upper()
    return tag.startswith(_LEGACY_PROTECTIVE_TAG_PREFIXES)


def _normalise_provider_block(result: Any, *, source: str) -> dict[str, Any] | None:
    if not result:
        return None
    if isinstance(result, Mapping):
        reason = (
            result.get("block_reason")
            or result.get("reason")
            or result.get("blocker")
            or source
        )
        details = dict(result)
    else:
        reason = str(result)
        details = {"reason": reason}
    reason_token = str(reason or source).strip() or source
    details.update(
        {
            "block_reason": reason_token,
            "broker_attempted": False,
            "retryable": False,
            "provider_blocker": True,
            "provider_blocker_source": source,
        }
    )
    return details


def _provider_block_details(provider: Any, manager: Any) -> dict[str, Any] | None:
    for method_name in _PROVIDER_BLOCKER_METHODS:
        checker = getattr(provider, method_name, None)
        if not callable(checker):
            continue
        try:
            try:
                result = checker()
            except TypeError:
                result = checker(manager)
        except Exception as exc:
            return {
                "block_reason": "entry_blocker_provider_error",
                "provider_error": f"{type(exc).__name__}: {exc}",
                "provider_blocker": True,
                "provider_blocker_source": method_name,
                "broker_attempted": False,
                "retryable": False,
            }
        details = _normalise_provider_block(result, source=method_name)
        if details is not None:
            return details
    return None


def _refresh_pnl_blocker(
    provider: Any,
    manager: Any,
    details: dict[str, Any],
) -> dict[str, Any] | None:
    """Refresh broker P&L authority once before rejecting a live entry."""

    reason = str(details.get("block_reason") or "").strip()
    if reason not in _REFRESHABLE_PNL_BLOCKERS:
        return details
    position_manager = getattr(manager, "_positions", None) or getattr(
        manager, "_position_manager", None
    )
    reconcile = getattr(position_manager, "reconcile_now", None)
    if not callable(reconcile):
        return details

    reconciled = False
    error: str | None = None
    try:
        reconciled = bool(reconcile())
    except Exception as exc:  # noqa: BLE001 - unresolved authority stays blocked
        error = f"{type(exc).__name__}: {exc}"

    logger = getattr(manager, "_logger", None)
    if reconciled:
        refreshed = _provider_block_details(provider, manager)
        if refreshed is None:
            log = getattr(logger, "info", None)
            if callable(log):
                log(
                    "PNL_ENTRY_RECONCILE_RESOLVED prior_reason=%s",
                    reason,
                    extra={
                        "event": "PNL_ENTRY_RECONCILE_RESOLVED",
                        "prior_reason": reason,
                        "pnl_reconcile_attempted": True,
                    },
                )
            return None
        details = refreshed

    details = dict(details)
    details["pnl_reconcile_attempted"] = True
    details["pnl_reconcile_success"] = reconciled
    if error:
        details["pnl_reconcile_error"] = error
    return details


def unresolved_details(manager: Any) -> dict[str, Any] | None:
    provider = getattr(manager, "_unresolved_exit_provider", None)
    try:
        mode_checker = getattr(manager, "is_live_mode", None)
        if not callable(mode_checker):
            raise TypeError("execution mode unavailable")
        live = mode_checker()
        if not isinstance(live, bool):
            raise TypeError("execution mode invalid")
    except Exception as exc:  # noqa: BLE001 - unknown mode cannot authorize entry
        mode_details = {
            "block_reason": "entry_blocker_provider_error",
            "provider_error_type": type(exc).__name__,
            "broker_attempted": False,
            "retryable": False,
        }
        _record_block(manager, mode_details)
        return mode_details
    provider_block = _provider_block_details(provider, manager)
    if provider_block is not None:
        provider_block = _refresh_pnl_blocker(provider, manager, provider_block)
    if provider_block is not None:
        _record_block(manager, provider_block)
        return provider_block

    checker = getattr(provider, "has_unresolved_exit", None)
    if not callable(checker):
        if live:
            missing_details = {
                "block_reason": "position_safety_provider_unavailable",
                "provider_blocker_source": "bracket_manager",
                "broker_attempted": False,
                "retryable": False,
            }
            _record_block(manager, missing_details)
            return missing_details
        return None
    try:
        result = checker()
        if live and not isinstance(result, bool):
            raise TypeError("unresolved-exit evidence invalid")
        unresolved = bool(result)
        provider_error = None
    except Exception as exc:
        unresolved = True
        provider_error = f"{type(exc).__name__}: {exc}"
    if not unresolved:
        if live and not callable(getattr(provider, "current_entry_blocker", None)):
            missing_details = {
                "block_reason": "position_safety_provider_unavailable",
                "provider_blocker_source": "bracket_manager",
                "broker_attempted": False,
                "retryable": False,
            }
            _record_block(manager, missing_details)
            return missing_details
        return None
    bracket_id = None
    getter = getattr(provider, "get_first_unresolved_exit_bracket_id", None)
    if callable(getter):
        with suppress(Exception):
            bracket_id = getter()
    details: dict[str, Any] = {
        "block_reason": "unresolved_exit_position",
        "bracket_id": bracket_id,
        "broker_attempted": False,
        "retryable": False,
    }
    if provider_error:
        details["provider_error"] = provider_error
    _record_block(manager, details)
    return details


def _record_block(manager: Any, details: Mapping[str, Any]) -> None:
    reason = str(details.get("block_reason") or "entry_blocked")
    manager._last_order_decision = dict(details)
    setter = getattr(manager, "set_last_skip_reason", None)
    if callable(setter):
        with suppress(Exception):
            setter(reason)
    logger = getattr(manager, "_logger", None)
    log = getattr(logger, "critical", None)
    if callable(log):
        log(
            "ENTRY_BLOCKED_NATIVE_GATE reason=%s bracket_id=%s",
            reason,
            details.get("bracket_id"),
            extra={
                "event": "ENTRY_BLOCKED_NATIVE_GATE",
                "block_reason": reason,
                "bracket_id": details.get("bracket_id"),
                "native_gate": True,
            },
        )


def block_result(
    manager: Any,
    base_module: Any,
    base_place_order: Any,
    method_name: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    if method_name == "place_order" and _protective_place_order(
        base_place_order,
        manager,
        args,
        kwargs,
    ):
        return NO_BLOCK
    if method_name in {"submit_trade_plan", "submit_trade_plan_result"}:
        plan = args[0] if args else kwargs.get("plan")
        if (
            str(getattr(plan, "intent", "") or "").strip().upper()
            in _PROTECTIVE_INTENTS
        ):
            return NO_BLOCK
    if method_name in {"place_managed_order", "place_managed_order_result"}:
        owner = getattr(base_module, "OrderManager", None)
        method = getattr(owner, method_name, None)
        values = (
            _bound_place_order_values(method, manager, args, kwargs)
            if callable(method)
            else dict(kwargs)
        )
        if str(values.get("intent") or "").strip().upper() in _PROTECTIVE_INTENTS:
            return NO_BLOCK
    details = unresolved_details(manager)
    if details is None:
        return NO_BLOCK
    reason = str(details.get("block_reason") or "entry_blocked")
    if method_name == "submit_trade_plan_result":
        return base_module.TradePlanSubmitResult(
            accepted=False,
            order_id=None,
            reason=reason,
            details=details,
            broker_attempted=False,
        )
    if method_name == "place_managed_order_result":
        return base_module.ManagedOrderResult(
            accepted=False,
            order_id=None,
            reason=reason,
            details=details,
            broker_attempted=False,
        )
    return None


__all__ = ["NO_BLOCK", "block_result", "configure_provider", "unresolved_details"]
