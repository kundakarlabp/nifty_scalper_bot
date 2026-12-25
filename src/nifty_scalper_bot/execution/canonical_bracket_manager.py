"""Canonical runtime bracket manager for staged BO lifecycle consolidation.

Stage 1 intentionally preserves the established hardened manager behaviour and
adds only fill-integrity invariants:

* confirmed entry slippage re-anchors every unexecuted target;
* a broker FILLED exit cannot close local state while broker exposure remains;
* a confirmed TP1 fill resumes protection only for a broker-verified,
  direction-matched residual position;
* any other FILLED/non-flat mismatch fails closed and blocks new entries;
* rescued exits retain broker-order identity until terminal cancellation and
  signed residual checks establish safe replacement quantity.

Responsibility: Reconcile TP1 fills, residual positions and broker-flat truth.
Ownership: Core bracket manager owns virtual stops and exchange-resident SLs;
this layer enforces canonical broker-position and residual-stop proof.
Safety: Unverified residual broker protection blocks new live entries rather
than being reported as protected. LIVE reconciliation is product-qualified.

The compatibility inheritance is temporary. Later stages will fold these
invariants into the single explicit bracket implementation and remove runtime
class replacement. Escalation reserves inside _lock and dispatches broker
I/O outside _lock.
"""

from __future__ import annotations

import os
import time
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Mapping

from nifty_scalper_bot.execution import bracket_core as _core
from nifty_scalper_bot.execution.broker_position_evidence import (
    BrokerPositionEvidence,
    BrokerPositionState,
    normalize_authoritative_quantity,
)
from nifty_scalper_bot.execution.hardened_bracket_manager import (
    HardenedBracketManager,
)
from nifty_scalper_bot.execution.order_state import (
    DomainOrderState,
    map_broker_order_status,
)


class CanonicalBracketManager(HardenedBracketManager):
    """Single runtime-exported bracket manager with strict fill reconciliation."""

    _FILLED_NONFLAT_PREFIX = "filled_exit_nonflat"
    _FILLED_SYNC_PREFIX = "filled_exit_position_sync_pending"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Broker order status can lead the positions endpoint briefly.  Keep this
        # bounded: we defer a decision, but never declare the position flat.
        self._filled_position_sync_grace_seconds = max(
            0.0,
            _core.parse_float_env(
                os.getenv("EXIT_FILLED_POSITION_SYNC_GRACE_SECONDS"),
                1.5,
            ),
        )
        self._exit_fill_confirmation_grace_seconds = max(
            0.001,
            _core.parse_float_env(
                os.getenv(
                    "EXECUTION_EXIT_FILL_CONFIRMATION_GRACE_SECONDS",
                    os.getenv("EXIT_FILL_CONFIRMATION_GRACE_SECONDS"),
                ),
                10.0,
            ),
        )
        super().__init__(*args, **kwargs)

    def _broker_position_quantity(
        self, symbol: str, *, product: str | None = None
    ) -> int | None:
        """Return product-qualified quantity, or ``None`` when exposure is unknown."""
        try:
            quantity = (
                self._authoritative_position_quantity(symbol)
                if product is None
                else self._authoritative_position_quantity(symbol, product=product)
            )
            return normalize_authoritative_quantity(quantity)
        except Exception as exc:  # noqa: BLE001
            _core.LOGGER.error(
                "BROKER_POSITION_QUANTITY_UNKNOWN symbol=%s error=%s",
                _core.normalize_symbol(symbol),
                exc,
                extra={
                    "event": "BROKER_POSITION_QUANTITY_UNKNOWN",
                    "symbol": _core.normalize_symbol(symbol),
                    "error_type": type(exc).__name__,
                },
            )
            return None

    @staticmethod
    def _matching_partial_target(bracket: Any) -> Any | None:
        reason = str(getattr(bracket, "exit_reason", "") or "").strip().upper()
        for target in getattr(bracket, "tp_levels", []) or []:
            if bool(getattr(target, "executed", False)):
                continue
            name = str(getattr(target, "name", "") or "").strip().upper()
            if name and (reason.startswith(name) or f"{name} HIT" in reason):
                return target
        return None

    @staticmethod
    def _clear_fill_sync_state(bracket: Any) -> None:
        bracket._filled_exit_sync_started_at = 0.0
        bracket._filled_exit_sync_order_id = None

    def _fill_sync_grace_expired(self, bracket: Any, order_id: str) -> bool:
        now = time.time()
        if (
            bracket._filled_exit_sync_order_id != order_id
            or bracket._filled_exit_sync_started_at <= 0
        ):
            bracket._filled_exit_sync_order_id = order_id
            bracket._filled_exit_sync_started_at = now
        return (
            now - bracket._filled_exit_sync_started_at
        ) >= self._filled_position_sync_grace_seconds

    def _defer_filled_position_sync(
        self,
        bracket: Any,
        *,
        residual_quantity: int | None,
        order_id: str,
        requested_by: str,
    ) -> None:
        with self._lock:
            bracket.exit_in_progress = False
            bracket.exit_pending = True
            bracket.exit_executed = False
            bracket.active = True
            bracket.position_flat_confirmed = False
            bracket.exit_state = _core.BracketExitLifecycle.EXIT_PARTIALLY_FILLED.value
            bracket.entry_status = bracket.exit_state
            residual = residual_quantity if residual_quantity is not None else "unknown"
            bracket.last_exit_error = f"{self._FILLED_SYNC_PREFIX}:residual={residual}"
            bracket.updated_at = time.time()

        _core.LOGGER.warning(
            "EXIT_FILLED_POSITION_SYNC_PENDING bracket_id=%s symbol=%s "
            "order_id=%s residual_qty=%s requested_by=%s grace_seconds=%.2f",
            bracket.bracket_id,
            bracket.symbol,
            order_id,
            residual_quantity,
            requested_by,
            self._filled_position_sync_grace_seconds,
            extra={
                "event": "EXIT_FILLED_POSITION_SYNC_PENDING",
                "bracket_id": bracket.bracket_id,
                "symbol": bracket.symbol,
                "order_id": order_id,
                "residual_qty": residual_quantity,
                "requested_by": requested_by,
                "grace_seconds": self._filled_position_sync_grace_seconds,
            },
        )

    def _resume_after_partial_target(
        self,
        bracket: Any,
        *,
        target: Any,
        residual_quantity: int,
        order_id: str,
        status_payload: Mapping[str, Any],
        requested_by: str,
    ) -> bool:
        previous_remaining = int(bracket.remaining_quantity or 0)
        expected_residual = max(previous_remaining - int(target.quantity or 0), 0)
        if (
            residual_quantity >= previous_remaining
            or residual_quantity > expected_residual
        ):
            return False

        # A reversed short or a different broker product must never count as
        # the surviving TP1 residual. Non-live simulation keeps legacy fixtures.
        try:
            signed_residual = int(
                self._authoritative_position_snapshot().quantity_for(
                    bracket.symbol,
                    product=(
                        (bracket.product or "") if self._is_live_execution() else None
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - unknown direction is not proof
            _core.LOGGER.critical(
                "PARTIAL_EXIT_RESIDUAL_DIRECTION_UNVERIFIED "
                "bracket_id=%s symbol=%s error_type=%s",
                bracket.bracket_id,
                bracket.symbol,
                type(exc).__name__,
            )
            return False
        expected_signed = (
            residual_quantity if bracket.side == "BUY" else -residual_quantity
        )
        if signed_residual != expected_signed:
            _core.LOGGER.critical(
                "PARTIAL_EXIT_RESIDUAL_DIRECTION_MISMATCH "
                "bracket_id=%s symbol=%s side=%s broker_signed_qty=%s "
                "expected_signed_qty=%s",
                bracket.bracket_id,
                bracket.symbol,
                bracket.side,
                signed_residual,
                expected_signed,
            )
            return False

        fill_price = self._extract_status_price(status_payload)
        filled_quantity = previous_remaining - residual_quantity
        with self._lock:
            target.executed = True
            bracket.remaining_quantity = residual_quantity
            bracket.exit_order_id = None
            bracket.pending_exit_order_id = None
            bracket.exit_pending = False
            bracket.exit_in_progress = False
            bracket.exit_executed = False
            bracket.active = True
            bracket.entry_confirmed = True
            bracket.position_flat_confirmed = False
            bracket.exit_state = _core.BracketExitLifecycle.OPEN_ACTIVE.value
            bracket.entry_status = "ACTIVE"
            bracket.last_exit_error = None
            bracket.exit_reason = None
            bracket.exit_triggered_at = None
            bracket.exit_attempt_count = 0
            bracket.last_exit_attempt_at = None
            bracket.next_exit_attempt_at = None
            bracket.escalated_at = None
            bracket._market_escalation_fired = False
            bracket.updated_at = time.time()
            self._exit_order_open_since.pop(order_id, None)
            self._exit_rescue_attempts.pop(bracket.bracket_id, None)
            self._clear_fill_sync_state(bracket)

        self._move_sl_to_breakeven(bracket)
        # TP1 retires the old full-quantity exchange stop before the partial
        # exit. Only broker-confirmed residual SL geometry can be described as
        # protected. An unsuccessful arm must remain an explicit entry blocker,
        # not an optimistic "RESIDUAL_PROTECTED" success marker.
        protection_required = bool(
            self._is_live_execution() and self._exchange_protective_stop_enabled
        )
        protection_verified = not protection_required
        if protection_required:
            try:
                confirmed_stop = self._ensure_exchange_protective_stop(bracket)
                protection_verified = bool(confirmed_stop)
            except Exception as exc:  # noqa: BLE001
                _core.LOGGER.critical(
                    "PARTIAL_EXIT_RESIDUAL_STOP_ARM_EXCEPTION "
                    "bracket_id=%s symbol=%s error=%s",
                    bracket.bracket_id,
                    bracket.symbol,
                    exc,
                )
        if protection_required and not protection_verified:
            with self._lock:
                if not self._exchange_stop_protection_degraded(bracket):
                    previous_reason = str(bracket.exchange_stop_degraded_reason or "")
                    bracket.exchange_stop_degraded_reason = (
                        "placement_unverified:partial_target"
                        + (f":{previous_reason}" if previous_reason else "")
                    )
                bracket.updated_at = time.time()
            _core.LOGGER.critical(
                "PARTIAL_EXIT_RESIDUAL_STOP_UNVERIFIED "
                "bracket_id=%s symbol=%s target=%s remaining_qty=%s "
                "order_id=%s reason=%s",
                bracket.bracket_id,
                bracket.symbol,
                target.name,
                residual_quantity,
                bracket.exchange_stop_order_id,
                bracket.exchange_stop_degraded_reason,
                extra={
                    "event": "PARTIAL_EXIT_RESIDUAL_STOP_UNVERIFIED",
                    "bracket_id": bracket.bracket_id,
                    "symbol": bracket.symbol,
                    "remaining_qty": residual_quantity,
                },
            )
            with suppress(Exception):
                self._notify_event(
                    "PARTIAL_EXIT_RESIDUAL_STOP_UNVERIFIED",
                    {
                        "symbol": bracket.symbol,
                        "target": str(target.name),
                        "remaining_qty": residual_quantity,
                        "reason": bracket.exchange_stop_degraded_reason,
                    },
                )
        with suppress(Exception):
            self.save_state()
        event_name = (
            "PARTIAL_EXIT_CONFIRMED_RESIDUAL_PROTECTED"
            if protection_required and protection_verified
            else (
                "PARTIAL_EXIT_CONFIRMED_RESIDUAL_STOP_UNVERIFIED"
                if protection_required
                else "PARTIAL_EXIT_CONFIRMED_RESIDUAL_SIMULATED"
            )
        )
        _core.LOGGER.info(
            "%s bracket_id=%s symbol=%s target=%s filled_qty=%s "
            "remaining_qty=%s fill_price=%s requested_by=%s",
            event_name,
            bracket.bracket_id,
            bracket.symbol,
            target.name,
            filled_quantity,
            residual_quantity,
            fill_price,
            requested_by,
            extra={
                "event": event_name,
                "bracket_id": bracket.bracket_id,
                "symbol": bracket.symbol,
                "target": str(target.name),
                "filled_qty": filled_quantity,
                "remaining_qty": residual_quantity,
                "fill_price": fill_price,
                "requested_by": requested_by,
            },
        )
        with suppress(Exception):
            self._notify_event(
                "PARTIAL_EXIT_CONFIRMED",
                {
                    "symbol": bracket.symbol,
                    "target": str(target.name),
                    "filled_qty": filled_quantity,
                    "remaining_qty": residual_quantity,
                    "fill_price": fill_price,
                    "sl": round(float(bracket.sl_trigger_price), 2),
                },
            )
        return True

    def _latch_filled_nonflat_mismatch(
        self,
        bracket: Any,
        *,
        residual_quantity: int | None,
        order_id: str | None,
        requested_by: str,
    ) -> None:
        now = time.time()
        residual = residual_quantity if residual_quantity is not None else "unknown"
        error = f"{self._FILLED_NONFLAT_PREFIX}:residual={residual}"
        with self._lock:
            if residual_quantity is not None and residual_quantity > 0:
                bracket.remaining_quantity = residual_quantity
            # Retain the completed order id for audit and later reconciliation.
            bracket.exit_in_progress = False
            bracket.exit_pending = True
            bracket.exit_executed = False
            bracket.active = True
            bracket.position_flat_confirmed = False
            bracket.exit_state = _core.BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
            bracket.entry_status = bracket.exit_state
            bracket.last_exit_error = error
            bracket.escalated_at = bracket.escalated_at or now
            # Prevent inherited escalation from sending a guessed extra market exit.
            bracket._market_escalation_fired = True
            bracket.updated_at = now
            if order_id:
                self._exit_order_open_since.pop(order_id, None)

        with suppress(Exception):
            self.save_state()
        _core.LOGGER.critical(
            "EXIT_FILLED_POSITION_MISMATCH bracket_id=%s "
            "symbol=%s order_id=%s residual_qty=%s requested_by=%s",
            bracket.bracket_id,
            bracket.symbol,
            order_id,
            residual_quantity,
            requested_by,
            extra={
                "event": "EXIT_FILLED_POSITION_MISMATCH",
                "bracket_id": bracket.bracket_id,
                "symbol": bracket.symbol,
                "order_id": order_id,
                "residual_qty": residual_quantity,
                "requested_by": requested_by,
            },
        )
        with suppress(Exception):
            self._notify_event(
                "EXIT_FILLED_POSITION_MISMATCH",
                {
                    "symbol": bracket.symbol,
                    "order_id": order_id,
                    "remaining_qty": residual_quantity,
                    "message": (
                        "Exit order filled but broker position remains. "
                        "New entries are blocked pending reconciliation."
                    ),
                },
            )

    def _reconcile_exit_state(self, bracket: Any, *, requested_by: str) -> bool:
        """Reconcile filled exits without allowing optimistic local closure."""

        with self._lock:
            order_id = bracket.exit_order_id or bracket.pending_exit_order_id
            mismatch_latched = str(bracket.last_exit_error or "").startswith(
                self._FILLED_NONFLAT_PREFIX
            )

        if mismatch_latched and not order_id:
            residual = self._broker_position_quantity(
                bracket.symbol,
                product=bracket.product if self._is_live_execution() else None,
            )
            if residual == 0:
                self._clear_fill_sync_state(bracket)
                self._close_bracket(
                    bracket,
                    close_source="filled_nonflat_reconciled_flat",
                )
                return True
            return False

        if order_id:
            try:
                status_payload = self._get_broker_order_status(str(order_id))
                status = str((status_payload or {}).get("status") or "").strip().upper()
            except Exception:
                return super()._reconcile_exit_state(
                    bracket,
                    requested_by=requested_by,
                )

            mapped_status = map_broker_order_status(status)
            if mapped_status.state is not DomainOrderState.FILLED:
                flat_evidence = self._broker_position_evidence(
                    bracket.symbol,
                    product=bracket.product if self._is_live_execution() else None,
                )
                if flat_evidence.state is not BrokerPositionState.FLAT_CONFIRMED:
                    bracket.flat_nonterminal_since_monotonic = None
                    bracket.flat_nonterminal_since_utc = None
                strict_live = bool(getattr(self, "_is_live_execution", lambda: True)())
                if strict_live and flat_evidence.state not in {
                    BrokerPositionState.FLAT_CONFIRMED,
                    BrokerPositionState.NON_FLAT_CONFIRMED,
                }:
                    with self._lock:
                        bracket.exit_pending = True
                        bracket.exit_in_progress = False
                        bracket.position_flat_confirmed = False
                        bracket.last_exit_error = (
                            f"broker_position_{flat_evidence.state.value}"
                        )
                        age_basis = float(
                            bracket.last_exit_attempt_at
                            or bracket.exit_triggered_at
                            or time.time()
                        )
                        age = time.time() - age_basis
                        if age >= float(
                            getattr(
                                self,
                                "_exit_unresolved_escalation_seconds",
                                0.0,
                            )
                            or 0.0
                        ):
                            bracket.exit_state = (
                                _core.BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
                            )
                            bracket.entry_status = bracket.exit_state
                            bracket.escalated_at = bracket.escalated_at or time.time()
                            bracket._market_escalation_fired = True
                        bracket.updated_at = time.time()
                    _core.LOGGER.warning(
                        "EXIT_RECONCILE_DEFERRED_BROKER_POSITION_UNKNOWN "
                        "bracket_id=%s symbol=%s order_id=%s state=%s",
                        bracket.bracket_id,
                        bracket.symbol,
                        order_id,
                        flat_evidence.state.value,
                        extra={
                            "event": "EXIT_RECONCILE_DEFERRED_BROKER_POSITION_UNKNOWN",
                            "bracket_id": bracket.bracket_id,
                            "symbol": bracket.symbol,
                            "order_id": str(order_id),
                            "broker_position_state": flat_evidence.state.value,
                            "error": flat_evidence.error,
                        },
                    )
                    return False
                if flat_evidence.state is BrokerPositionState.FLAT_CONFIRMED:
                    now_monotonic = time.monotonic()
                    since = getattr(bracket, "flat_nonterminal_since_monotonic", None)
                    if since is None:
                        bracket.flat_nonterminal_since_monotonic = now_monotonic
                        bracket.flat_nonterminal_since_utc = datetime.now(
                            timezone.utc
                        ).isoformat()
                        age = 0.0
                    else:
                        age = now_monotonic - float(since)
                    with self._lock:
                        bracket.exit_pending = True
                        bracket.exit_in_progress = False
                        bracket.position_flat_confirmed = False
                        bracket.exit_state = (
                            _core.BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
                        )
                        bracket.entry_status = "EXIT_PENDING"
                        bracket.updated_at = time.time()
                    log = (
                        _core.LOGGER.info
                        if age < self._exit_fill_confirmation_grace_seconds
                        else _core.LOGGER.warning
                    )
                    log(
                        "EXIT_FLAT_BUT_ORDER_NOT_TERMINAL bracket_id=%s "
                        "symbol=%s order_id=%s order_status=%s age_seconds=%.3f "
                        "grace_seconds=%.3f close_deferred=True",
                        bracket.bracket_id,
                        bracket.symbol,
                        order_id,
                        mapped_status.raw_status or "UNKNOWN",
                        age,
                        self._exit_fill_confirmation_grace_seconds,
                        extra={
                            "event": "EXIT_FLAT_BUT_ORDER_NOT_TERMINAL",
                            "bracket_id": bracket.bracket_id,
                            "symbol": bracket.symbol,
                            "order_id": str(order_id),
                            "order_status": mapped_status.raw_status or "UNKNOWN",
                            "broker_position_state": flat_evidence.state.value,
                            "age_seconds": age,
                            "grace_seconds": self._exit_fill_confirmation_grace_seconds,
                        },
                    )
                    return False

            if mapped_status.state is DomainOrderState.FILLED:
                residual = self._broker_position_quantity(
                    bracket.symbol,
                    product=bracket.product if self._is_live_execution() else None,
                )
                target = self._matching_partial_target(bracket)
                if residual == 0 and (
                    target is None
                    or int(target.quantity or 0) >= int(bracket.remaining_quantity or 0)
                ):
                    self._clear_fill_sync_state(bracket)
                    return super()._reconcile_exit_state(
                        bracket,
                        requested_by=requested_by,
                    )
                if (
                    residual is not None
                    and residual > 0
                    and target is not None
                    and self._resume_after_partial_target(
                        bracket,
                        target=target,
                        residual_quantity=residual,
                        order_id=str(order_id),
                        status_payload=status_payload,
                        requested_by=requested_by,
                    )
                ):
                    return False

                if not self._fill_sync_grace_expired(bracket, str(order_id)):
                    self._defer_filled_position_sync(
                        bracket,
                        residual_quantity=residual,
                        order_id=str(order_id),
                        requested_by=requested_by,
                    )
                    return False

                self._latch_filled_nonflat_mismatch(
                    bracket,
                    residual_quantity=residual,
                    order_id=str(order_id),
                    requested_by=requested_by,
                )
                return False

        return super()._reconcile_exit_state(
            bracket,
            requested_by=requested_by,
        )

    def _process_exit_state(
        self,
        bracket: Any,
        action: Mapping[str, Any],
        *,
        now: float,
    ) -> None:
        """Keep a filled/non-flat mismatch frozen until broker truth is resolved."""

        if str(bracket.last_exit_error or "").startswith(self._FILLED_NONFLAT_PREFIX):
            self._reconcile_exit_state(
                bracket,
                requested_by="filled_nonflat_followup",
            )
            if bracket.exit_state != _core.BracketExitLifecycle.CLOSED.value:
                with self._lock:
                    self._log_exit_pending_summary_locked(bracket, now)
            return
        super()._process_exit_state(bracket, action, now=now)

    def _broker_position_evidence(
        self, symbol: str, *, product: str | None = None
    ) -> BrokerPositionEvidence:
        """Return typed broker-position truth; unknown/API errors fail closed."""
        now = datetime.now(timezone.utc)
        try:
            qty = (
                self._authoritative_position_quantity(symbol)
                if product is None
                else self._authoritative_position_quantity(symbol, product=product)
            )
        except Exception as exc:  # noqa: BLE001 - broker boundary
            _core.LOGGER.error(
                "BROKER_POSITION_EVIDENCE_API_ERROR symbol=%s error_type=%s",
                _core.normalize_symbol(symbol),
                type(exc).__name__,
                extra={
                    "event": "BROKER_POSITION_EVIDENCE_API_ERROR",
                    "symbol": _core.normalize_symbol(symbol),
                    "error_type": type(exc).__name__,
                },
            )
            return BrokerPositionEvidence(
                BrokerPositionState.API_ERROR,
                _core.normalize_symbol(symbol),
                None,
                now,
                0.0,
                "authoritative_position_quantity",
                type(exc).__name__,
            )
        parsed_qty = normalize_authoritative_quantity(qty)
        if parsed_qty is None:
            _core.LOGGER.warning(
                "BROKER_POSITION_EVIDENCE_UNKNOWN symbol=%s raw_type=%s",
                _core.normalize_symbol(symbol),
                type(qty).__name__,
                extra={
                    "event": "BROKER_POSITION_EVIDENCE_UNKNOWN",
                    "symbol": _core.normalize_symbol(symbol),
                    "raw_type": type(qty).__name__,
                },
            )
            return BrokerPositionEvidence(
                BrokerPositionState.UNKNOWN,
                _core.normalize_symbol(symbol),
                None,
                now,
                0.0,
                "authoritative_position_quantity",
                "invalid_quantity",
            )
        state = (
            BrokerPositionState.FLAT_CONFIRMED
            if parsed_qty == 0
            else BrokerPositionState.NON_FLAT_CONFIRMED
        )
        return BrokerPositionEvidence(
            state,
            _core.normalize_symbol(symbol),
            parsed_qty,
            now,
            0.0,
            "authoritative_position_quantity",
        )

    def _safe_position_flat(self, symbol: str, *, product: str | None = None) -> bool:
        return (
            self._broker_position_evidence(symbol, product=product).state
            is BrokerPositionState.FLAT_CONFIRMED
        )

    def _rescue_stale_exit_order(
        self,
        bracket: Any,
        *,
        order_id: str,
        qty: int,
        status: str,
    ) -> None:
        """Cancel/replace stale exits without treating a non-flat fill as closure."""

        flat_evidence = self._broker_position_evidence(
            bracket.symbol,
            product=bracket.product if self._is_live_execution() else None,
        )
        strict_live = bool(getattr(self, "_is_live_execution", lambda: True)())
        if strict_live and flat_evidence.state not in {
            BrokerPositionState.FLAT_CONFIRMED,
            BrokerPositionState.NON_FLAT_CONFIRMED,
        }:
            with self._lock:
                bracket.exit_in_progress = False
                bracket.exit_pending = True
                bracket.position_flat_confirmed = False
                bracket.last_exit_error = f"broker_position_{flat_evidence.state.value}"
                bracket.updated_at = time.time()
            _core.LOGGER.warning(
                "EXIT_RESCUE_DEFERRED_BROKER_POSITION_UNKNOWN "
                "bracket_id=%s symbol=%s order_id=%s state=%s",
                bracket.bracket_id,
                bracket.symbol,
                order_id,
                flat_evidence.state.value,
                extra={
                    "event": "EXIT_RESCUE_DEFERRED_BROKER_POSITION_UNKNOWN",
                    "bracket_id": bracket.bracket_id,
                    "symbol": bracket.symbol,
                    "order_id": str(order_id),
                    "broker_position_state": flat_evidence.state.value,
                    "error": flat_evidence.error,
                },
            )
            return
        if flat_evidence.state is BrokerPositionState.NON_FLAT_CONFIRMED:
            bracket.flat_nonterminal_since_monotonic = None
            bracket.flat_nonterminal_since_utc = None
        if flat_evidence.state is BrokerPositionState.FLAT_CONFIRMED:
            now_monotonic = time.monotonic()
            _since = getattr(bracket, "flat_nonterminal_since_monotonic", None)
            if _since is None:
                bracket.flat_nonterminal_since_monotonic = now_monotonic
                bracket.flat_nonterminal_since_utc = datetime.now(
                    timezone.utc
                ).isoformat()
                _flat_age = 0.0
            else:
                _flat_age = now_monotonic - float(_since)

            if _flat_age < self._exit_fill_confirmation_grace_seconds:
                # Broker already FLAT: the exit filled and only the order
                # status is propagating. Cancel-racing a filled order is pure
                # churn ('Skipping cancel: Already FILLED', 2026-07-10);
                # the reconcile loop confirms and closes within the grace.
                _core.LOGGER.info(
                    "EXIT_RESCUE_SKIPPED_FLAT_LATENCY "
                    "bracket_id=%s order_id=%s status=%s",
                    bracket.bracket_id,
                    order_id,
                    status,
                    extra={
                        "event": "EXIT_RESCUE_SKIPPED_FLAT_LATENCY",
                        "bracket_id": bracket.bracket_id,
                        "order_id": order_id,
                    },
                )
                return
        escalation_plan: dict[str, Any] | None = None
        with self._lock:
            if bracket.exit_in_progress:
                return
            attempts = self._exit_rescue_attempts.get(bracket.bracket_id, 0)
            if attempts >= self._exit_rescue_max_attempts:
                escalation_plan = self._reserve_exit_escalation_locked(
                    bracket, "rescue_attempts_exhausted"
                )
            else:
                bracket.exit_in_progress = True
                self._exit_rescue_attempts[bracket.bracket_id] = attempts + 1
        if escalation_plan is not None:
            self._dispatch_reserved_exit_escalation(escalation_plan)
            return

        _core.LOGGER.critical(
            "EXIT_STALE_ORDER_RESCUE bracket_id=%s "
            "order_id=%s status=%s qty=%s rescue_attempt=%s",
            bracket.bracket_id,
            order_id,
            status,
            qty,
            attempts + 1,
            extra={
                "event": "EXIT_STALE_ORDER_RESCUE",
                "bracket_id": bracket.bracket_id,
                "order_id": order_id,
                "status": status,
                "qty": qty,
                "rescue_attempt": attempts + 1,
            },
        )

        cancel_requested = self._cancel_exit_order(order_id)
        try:
            terminal = (
                self._wait_for_cancel_or_fill(order_id)
                if cancel_requested
                else "unconfirmed"
            )
        except Exception as exc:  # noqa: BLE001 - broker outcome unknown
            _core.LOGGER.error(
                "EXIT_RESCUE_CANCEL_STATUS_UNAVAILABLE bracket_id=%s "
                "order_id=%s error_type=%s",
                bracket.bracket_id,
                order_id,
                type(exc).__name__,
            )
            terminal = "unconfirmed"
        if terminal == "filled":
            with self._lock:
                bracket.exit_in_progress = False
            self._reconcile_exit_state(
                bracket,
                requested_by="stale_rescue_filled",
            )
            return
        flat_evidence = self._broker_position_evidence(
            bracket.symbol,
            product=bracket.product if self._is_live_execution() else None,
        )
        if (
            terminal == "cancelled"
            and flat_evidence.state is BrokerPositionState.FLAT_CONFIRMED
        ):
            with self._lock:
                bracket.exit_in_progress = False
            self._close_bracket(
                bracket,
                close_source="rescue_reconciled_flat",
            )
            return
        if terminal != "cancelled":
            with self._lock:
                bracket.exit_in_progress = False
                bracket.last_exit_error = "stale_exit_cancel_unconfirmed"
                escalation_plan = self._reserve_exit_escalation_locked(
                    bracket,
                    "stale_exit_cancel_unconfirmed",
                )
            if escalation_plan is not None:
                self._dispatch_reserved_exit_escalation(escalation_plan)
            return

        with self._lock:
            bracket.exit_in_progress = False
        # Preserve the cancelled order identity until the inherited rescue
        # submit helper independently validates signed broker residual.
        self._submit_rescue_exit(
            bracket,
            qty=qty,
            prior_order_id=order_id,
        )


__all__ = ["CanonicalBracketManager"]
