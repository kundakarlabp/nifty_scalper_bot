# fmt: off
# ruff: noqa: E501,I001,F401,F841,E402
# mypy: ignore-errors
"""Purpose: Keep the protective bracket lifecycle tied to durable fill evidence.

Responsibilities:
- LedgerBracketManager coordinates canonical bracket state and fill-ledger storage.
- Reconcile confirmed fills, exit state and product-qualified LIVE broker-flat
  evidence before rearming.
- Apply cumulative entry VWAP revisions to the existing ledger entry identity,
  then update the active bracket without a second entry activation.
- Keep trading ledger persistence distinct from the live protective mechanism.
- Attribute broker-realized net P&L separately from observed full-lot option
  bid excursions; quote-to-fill gaps are research proxies, never missed fills.
  Retain per-sample depth and age proof for independent exit research.
- Preserve the optional-trailing owner, evaluation count and bounded skip
  reasons at confirmed closure without granting them trading authority.

Boundaries: BoundBracket/core remain authoritative for protective broker actions.
Safety: Ledger failure cannot suppress SL/TP exits; uncertain fills block new entries.
A delayed smaller explicit cumulative fill cannot revise the confirmed ledger leg.
All _ledger_blocked state reads, writes, and snapshots are guarded by self._lock.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from nifty_scalper_bot.core.orderflow_shadow_bus import read_orderflow_research
from nifty_scalper_bot.execution import bracket_core as _core
from nifty_scalper_bot.execution.canonical_bracket_manager import (
    CanonicalBracketManager,
)
from nifty_scalper_bot.execution.fill_ledger import (
    BracketFillLedgerStore,
    FillLedgerError,
    FillLeg,
    FillValidationError,
)
from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost
from nifty_scalper_bot.execution.trade_quality_shadow import (
    compare_profit_retention,
    evaluate_adverse_flow_shadow,
)


class _LedgerReleaseStore:
    """Persist entry-freeze markers independently of in-memory bracket state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS bracket_ledger_blocks (
                    bracket_id TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def block(self, bracket_id: str, reason: str, payload: Mapping[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO bracket_ledger_blocks (
                    bracket_id, reason, payload_json, updated_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(bracket_id) DO UPDATE SET
                    reason = excluded.reason,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(bracket_id),
                    str(reason),
                    json.dumps(dict(payload), sort_keys=True, default=str),
                    time.time(),
                ),
            )

    def clear(self, bracket_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM bracket_ledger_blocks WHERE bracket_id = ?",
                (str(bracket_id),),
            )

    def load(self) -> dict[str, dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT bracket_id, reason, payload_json FROM bracket_ledger_blocks"
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for bracket_id, reason, payload_json in rows:
            try:
                payload = json.loads(str(payload_json or "{}"))
            except json.JSONDecodeError:
                payload = {}
            result[str(bracket_id)] = {
                "reason": str(reason),
                "payload": payload if isinstance(payload, Mapping) else {},
            }
        return result


class LedgerBracketManager(CanonicalBracketManager):
    """Runtime bracket authority with durable fills and release gating."""

    _LEDGER_ERROR_PREFIX = "fill_ledger_degraded"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        configured = os.getenv("BRACKET_FILL_LEDGER_PATH")
        self._ledger_path = Path(configured) if configured else data_dir / "bot_state.db"
        self._fill_ledger: BracketFillLedgerStore | None = None
        self._release_store: _LedgerReleaseStore | None = None
        self._ledger_blocked: dict[str, dict[str, Any]] = {}
        try:
            self._fill_ledger = BracketFillLedgerStore(self._ledger_path)
            self._release_store = _LedgerReleaseStore(self._ledger_path)
            self._ledger_blocked = self._release_store.load()
        except Exception as exc:  # noqa: BLE001 - protection must still initialize
            _core.LOGGER.critical(
                "FILL_LEDGER_INIT_FAILED path=%s error=%s",
                self._ledger_path,
                exc,
                extra={
                    "event": "FILL_LEDGER_INIT_FAILED",
                    "path": str(self._ledger_path),
                    "error_type": type(exc).__name__,
                },
            )
        super().__init__(*args, **kwargs)

    @staticmethod
    def _entry_fill_id(order_id: str) -> str:
        return f"ENTRY:{order_id}"

    @staticmethod
    def _exit_fill_id(order_id: str) -> str:
        return f"EXIT:{order_id}"

    def _find_bracket_by_id(self, bracket_id: str) -> Any | None:
        with self._lock:
            for bracket in self._brackets.values():
                if str(bracket.bracket_id) == str(bracket_id):
                    return bracket
        return None

    def _block_ledger_release(
        self,
        bracket: Any,
        *,
        reason: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        details = {"reason": str(reason), "payload": dict(payload or {})}
        with self._lock:
            self._ledger_blocked[str(bracket.bracket_id)] = details
            bracket.last_exit_error = f"{self._LEDGER_ERROR_PREFIX}:{reason}"
            bracket.updated_at = time.time()
        if self._release_store is not None:
            with suppress(Exception):
                self._release_store.block(
                    str(bracket.bracket_id),
                    str(reason),
                    dict(payload or {}),
                )
        _core.LOGGER.critical(
            "FILL_LEDGER_RELEASE_BLOCKED bracket_id=%s symbol=%s reason=%s payload=%s",
            bracket.bracket_id,
            bracket.symbol,
            reason,
            dict(payload or {}),
            extra={
                "event": "FILL_LEDGER_RELEASE_BLOCKED",
                "bracket_id": bracket.bracket_id,
                "symbol": bracket.symbol,
                "reason": reason,
            },
        )
        with suppress(Exception):
            self._notify_event(
                "FILL_LEDGER_DEGRADED",
                {
                    "symbol": bracket.symbol,
                    "bracket_id": bracket.bracket_id,
                    "reason": reason,
                    "message": "Broker protection remains active; new entries are blocked until fill accounting is reconciled.",
                },
            )

    def _clear_ledger_release(self, bracket: Any) -> None:
        with self._lock:
            self._ledger_blocked.pop(str(bracket.bracket_id), None)
            if str(bracket.last_exit_error or "").startswith(self._LEDGER_ERROR_PREFIX):
                bracket.last_exit_error = None
        if self._release_store is not None:
            with suppress(Exception):
                self._release_store.clear(str(bracket.bracket_id))

    def _record_fill(self, leg: FillLeg) -> bool:
        if self._fill_ledger is None:
            raise FillLedgerError("fill ledger is unavailable")
        inserted = self._fill_ledger.record_fill(leg)
        _core.LOGGER.info(
            "FILL_LEDGER_RECORDED bracket_id=%s fill_id=%s "
            "kind=%s side=%s qty=%s price=%.2f inserted=%s",
            leg.bracket_id,
            leg.fill_id,
            leg.kind,
            leg.side,
            leg.quantity,
            leg.price,
            inserted,
            extra={
                "event": "FILL_LEDGER_RECORDED",
                "bracket_id": leg.bracket_id,
                "fill_id": leg.fill_id,
                "kind": leg.kind,
                "qty": leg.quantity,
                "price": leg.price,
                "inserted": inserted,
            },
        )
        return inserted

    def _record_entry_fill(self, bracket: Any, fill_price: float) -> None:
        self._record_fill(
            FillLeg(
                fill_id=self._entry_fill_id(str(bracket.entry_order_id)),
                bracket_id=str(bracket.bracket_id),
                order_id=str(bracket.entry_order_id),
                kind="ENTRY",
                side="BUY" if bracket.side == "BUY" else "SELL",
                quantity=int(bracket.quantity),
                price=float(fill_price),
                reason="ENTRY_CONFIRMED",
                metadata={"symbol": bracket.symbol},
            )
        )

    def _record_exit_fill(
        self,
        bracket: Any,
        *,
        order_id: str,
        quantity: int,
        price: float,
        target: str | None,
        reason: str | None,
    ) -> None:
        self._record_fill(
            FillLeg(
                fill_id=self._exit_fill_id(str(order_id)),
                bracket_id=str(bracket.bracket_id),
                order_id=str(order_id),
                kind="EXIT",
                side="SELL" if bracket.side == "BUY" else "BUY",
                quantity=int(quantity),
                price=float(price),
                target=target,
                reason=reason,
                metadata={"symbol": bracket.symbol},
            )
        )

    @staticmethod
    def _positive_filled_quantity(value: Any) -> int | None:
        try:
            quantity = int(float(value or 0))
        except (TypeError, ValueError):
            return None
        return quantity if quantity > 0 else None

    def _reconcile_confirmed_entry_quantity(
        self,
        order_id: str,
        bracket: Any,
        filled_qty: int | None,
        *,
        fill_price: float | None = None,
    ) -> bool:
        """Reconcile cumulative broker fills before entry-ledger persistence."""
        reported = self._positive_filled_quantity(filled_qty)
        if bracket is None or reported is None:
            return False
        intent = str(
            getattr(bracket, "entry_order_intent", "ENTRY") or "ENTRY"
        ).upper()
        if intent not in {"ENTRY", "SCALE_IN", "REVERSAL"}:
            return False
        try:
            registered = int(getattr(bracket, "quantity", 0) or 0)
            requested = int(
                getattr(bracket, "requested_entry_quantity", 0) or registered
            )
        except (TypeError, ValueError):
            return False
        if registered <= 0 or requested <= 0 or reported > requested:
            return False
        with self._lock:
            evidence_before = bracket.broker_confirmed_entry_quantity
            reconciled = self._reconcile_entry_fill_quantity(bracket, reported)
            evidence_changed = (
                bracket.broker_confirmed_entry_quantity != evidence_before
            )
        if not reconciled:
            if evidence_changed and bracket.entry_confirmed:
                self.save_state()
            return False

        if bool(getattr(bracket, "entry_confirmed", False)):
            ledger = self._fill_ledger
            ledger_reconcile = getattr(ledger, "reconcile_entry_quantity", None)
            if callable(ledger_reconcile):
                try:
                    ledger_reconcile(
                        self._entry_fill_id(str(order_id)),
                        reported,
                        maximum_quantity=requested,
                        fill_price=fill_price,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._block_ledger_release(
                        bracket,
                        reason="entry_fill_quantity_reconcile_failed",
                        payload={
                            "order_id": str(order_id),
                            "filled_qty": reported,
                            "error": str(exc),
                        },
                    )
                    # The authoritative broker fill already increased held
                    # quantity. A broken fill ledger must block NEW entries,
                    # not interrupt resize of the EXISTING protective stop.
                    # Keep the original ledger exception visible after an
                    # independent best-effort broker-protection attempt.
                    try:
                        covered = self._ensure_exchange_protective_stop(bracket)
                    except Exception as stop_exc:  # noqa: BLE001
                        covered = False
                        _core.LOGGER.critical(
                            "ENTRY_FILL_LEDGER_FAILURE_STOP_SYNC_EXCEPTION "
                            "order_id=%s symbol=%s error=%s",
                            order_id,
                            bracket.symbol,
                            stop_exc,
                        )
                    if not covered:
                        _core.LOGGER.critical(
                            "ENTRY_FILL_LEDGER_FAILURE_STOP_UNVERIFIED "
                            "order_id=%s symbol=%s filled_qty=%s",
                            order_id,
                            bracket.symbol,
                            reported,
                        )
                    raise
            _core.LOGGER.warning(
                "FILL_LEDGER_ENTRY_QTY_RECONCILED order_id=%s symbol=%s "
                "requested=%s previous=%s filled=%s",
                order_id,
                bracket.symbol,
                requested,
                registered,
                reported,
                extra={
                    "event": "FILL_LEDGER_ENTRY_QTY_RECONCILED",
                    "order_id": str(order_id),
                    "symbol": bracket.symbol,
                    "requested_qty": requested,
                    "previous_filled_qty": registered,
                    "filled_qty": reported,
                },
            )
        return True

    def confirm_entry_fill(
        self, order_id: str, fill_price: float, filled_qty: int | None = None
    ) -> None:
        bracket = self.get_bracket(order_id)
        reported = self._positive_filled_quantity(filled_qty)
        with self._lock:
            if (
                bracket is not None
                and reported is not None
                and reported < bracket.broker_confirmed_entry_quantity
            ):
                _core.LOGGER.warning(
                    "BRACKET_REGRESSIVE_ENTRY_FILL_IGNORED "
                    "order_id=%s reported=%s confirmed=%s",
                    order_id,
                    reported,
                    bracket.broker_confirmed_entry_quantity,
                )
                return
        quantity_reconciled = self._reconcile_confirmed_entry_quantity(
            order_id,
            bracket,
            filled_qty,
            fill_price=fill_price,
        )
        try:
            price = float(fill_price)
            prior = float(bracket.entry_fill_price) if bracket is not None else None
        except (TypeError, ValueError):
            price = prior = None
        if (
            bracket is not None
            and bracket.entry_confirmed
            and prior is not None
            and price is not None
            and abs(prior - price) < 1e-9
        ):
            event = (
                "BRACKET_DUPLICATE_FILL_QTY_RECONCILED"
                if quantity_reconciled
                else "BRACKET_ACTIVATION_DUPLICATE_IGNORED"
            )
            _core.LOGGER.info(
                "%s order_id=%s symbol=%s fill_price=%.2f filled_qty=%s",
                event,
                order_id,
                bracket.symbol,
                price,
                self._positive_filled_quantity(filled_qty),
                extra={
                    "event": event,
                    "order_id": str(order_id),
                    "symbol": bracket.symbol,
                    "fill_price": price,
                    "filled_qty": self._positive_filled_quantity(filled_qty),
                },
            )
            if quantity_reconciled and bracket is not None:
                # A later cumulative fill changes actual exposure without
                # reactivating the bracket. Reconcile its existing broker SL.
                self._ensure_exchange_protective_stop(bracket)
            return True  # type: ignore[return-value]

        # A later cumulative broker fill can revise the confirmed entry
        # VWAP without creating a new order/fill ID. The existing entry leg
        # must be revised atomically, not inserted again (which raises a
        # false FillConflictError and latches the ledger gate). Preserve the
        # active bracket lifecycle while its stop is resynchronized.
        if (
            bracket is not None
            and bracket.entry_confirmed
            and prior is not None
            and price is not None
            and math.isfinite(price)
            and price > 0
            and abs(price - prior) >= 1e-9
        ):
            vwap_persisted = True
            try:
                if self._fill_ledger is None:
                    raise FillLedgerError("fill ledger unavailable for cumulative VWAP")
                self._fill_ledger.reconcile_entry_quantity(
                    self._entry_fill_id(str(order_id)),
                    int(bracket.quantity),
                    maximum_quantity=int(
                        bracket.requested_entry_quantity or bracket.quantity
                    ),
                    fill_price=price,
                )
            except Exception as exc:  # noqa: BLE001
                vwap_persisted = False
                self._block_ledger_release(
                    bracket,
                    reason="cumulative_entry_vwap_reconcile_failed",
                    payload={"order_id": order_id, "error": str(exc)},
                )
            super().confirm_entry_fill(order_id, fill_price, filled_qty)
            if vwap_persisted:
                self._clear_ledger_release(bracket)
            return

        ledger_ok = True
        if bracket is not None:
            entry_intent = str(
                getattr(bracket, "entry_order_intent", "ENTRY") or "ENTRY"
            ).upper()
            if entry_intent not in {"ENTRY", "SCALE_IN", "REVERSAL"}:
                super().confirm_entry_fill(order_id, fill_price, filled_qty)
                return
            try:
                self._record_entry_fill(bracket, float(fill_price))
            except Exception as exc:  # noqa: BLE001
                ledger_ok = False
                setattr(bracket, "_ledger_pending_entry_price", float(fill_price))
                self._block_ledger_release(
                    bracket,
                    reason="entry_fill_persist_failed",
                    payload={"order_id": order_id, "error": str(exc)},
                )
        super().confirm_entry_fill(order_id, fill_price, filled_qty)
        bracket = self.get_bracket(order_id)
        if bracket is not None and ledger_ok:
            self._clear_ledger_release(bracket)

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
        filled_quantity = previous_remaining - int(residual_quantity)
        fill_price = self._extract_status_price(status_payload)
        ledger_ok = True
        try:
            if filled_quantity <= 0 or fill_price is None:
                raise FillValidationError("partial exit fill quantity/price unavailable")
            self._record_exit_fill(
                bracket,
                order_id=order_id,
                quantity=filled_quantity,
                price=fill_price,
                target=str(target.name),
                reason=str(bracket.exit_reason or requested_by),
            )
        except Exception as exc:  # noqa: BLE001
            ledger_ok = False
            setattr(bracket, "_ledger_pending_exit_order_id", str(order_id))
            setattr(bracket, "_ledger_pending_exit_quantity", max(filled_quantity, 0))
            setattr(bracket, "_ledger_pending_exit_price", fill_price)
            setattr(bracket, "_ledger_pending_exit_target", str(target.name))
            self._block_ledger_release(
                bracket,
                reason="partial_exit_persist_failed",
                payload={"order_id": order_id, "error": str(exc)},
            )

        resumed = super()._resume_after_partial_target(
            bracket,
            target=target,
            residual_quantity=residual_quantity,
            order_id=order_id,
            status_payload=status_payload,
            requested_by=requested_by,
        )
        if resumed and ledger_ok and self._fill_ledger is not None:
            pnl = self._fill_ledger.realized_pnl(str(bracket.bracket_id))
            self._clear_ledger_release(bracket)
            with suppress(Exception):
                self._notify_event(
                    "PARTIAL_EXIT_ACCOUNTED",
                    {
                        "symbol": bracket.symbol,
                        "target": str(target.name),
                        "remaining_qty": residual_quantity,
                        "realized_gross_pnl": pnl.gross_pnl,
                        "realized_net_pnl": pnl.net_pnl,
                    },
                )
        return resumed

    def _resolved_exit_price(self, bracket: Any, exit_price: float | None) -> float | None:
        if exit_price is not None and float(exit_price) > 0:
            return float(exit_price)
        order_id = bracket.exit_order_id or bracket.pending_exit_order_id
        if not order_id:
            return None
        with suppress(Exception):
            return self._extract_status_price(
                self._get_broker_order_status(str(order_id))
            )
        return None

    def _broker_costs_for_confirmed_fills(
        self,
        bracket: Any,
        fills: list[FillLeg],
    ) -> dict[str, Any] | None:
        """Return broker-calculated charges for the exact confirmed fill orders."""

        broker = getattr(self.order_manager, "_broker", None)
        getter = getattr(broker, "get_order_charges", None) if broker is not None else None
        if not callable(getter) or not fills:
            return None

        grouped: dict[str, list[FillLeg]] = {}
        for fill in fills:
            order_id = str(fill.order_id or "").strip()
            if order_id:
                grouped.setdefault(order_id, []).append(fill)
        if not grouped:
            return None

        symbol = str(getattr(bracket, "symbol", "") or "").strip()
        if ":" in symbol:
            exchange_hint, tradingsymbol_hint = symbol.split(":", 1)
        else:
            exchange_hint, tradingsymbol_hint = "NFO", symbol
        orders: list[dict[str, Any]] = []
        for order_id, legs in grouped.items():
            quantity = sum(int(leg.quantity) for leg in legs)
            if quantity <= 0:
                return None
            sides = {str(leg.side).upper() for leg in legs}
            if len(sides) != 1:
                return None
            average_price = sum(
                float(leg.price) * int(leg.quantity) for leg in legs
            ) / quantity
            status: Mapping[str, Any] = {}
            with suppress(Exception):
                status = self._get_broker_order_status(order_id)
            exchange = str(status.get("exchange") or exchange_hint or "NFO").upper()
            tradingsymbol = str(
                status.get("tradingsymbol") or tradingsymbol_hint
            ).strip()
            if not tradingsymbol:
                return None
            orders.append(
                {
                    "order_id": order_id,
                    "exchange": exchange,
                    "tradingsymbol": tradingsymbol,
                    "transaction_type": next(iter(sides)),
                    "variety": str(status.get("variety") or "regular"),
                    "product": str(status.get("product") or "MIS"),
                    "order_type": str(status.get("order_type") or "MARKET").upper(),
                    "quantity": quantity,
                    "average_price": round(average_price, 8),
                }
            )

        try:
            charged_orders = getter(orders)
        except Exception as exc:  # noqa: BLE001 - closed-trade accounting fallback
            _core.LOGGER.warning(
                "BROKER_COST_RECONCILIATION_UNAVAILABLE bracket_id=%s error=%s",
                getattr(bracket, "bracket_id", None),
                exc,
                extra={
                    "event": "BROKER_COST_RECONCILIATION_UNAVAILABLE",
                    "bracket_id": str(getattr(bracket, "bracket_id", "") or ""),
                    "error_type": type(exc).__name__,
                },
            )
            return None
        if not isinstance(charged_orders, list) or len(charged_orders) != len(orders):
            return None

        totals = {
            "transaction_tax": 0.0,
            "exchange_turnover_charge": 0.0,
            "sebi_turnover_charge": 0.0,
            "brokerage": 0.0,
            "stamp_duty": 0.0,
            "gst": 0.0,
            "total": 0.0,
        }
        for item in charged_orders:
            if not isinstance(item, Mapping):
                return None
            charges = item.get("charges")
            if not isinstance(charges, Mapping):
                return None
            gst = charges.get("gst")
            gst_total = gst.get("total") if isinstance(gst, Mapping) else None
            values = {
                "transaction_tax": charges.get("transaction_tax"),
                "exchange_turnover_charge": charges.get("exchange_turnover_charge"),
                "sebi_turnover_charge": charges.get("sebi_turnover_charge"),
                "brokerage": charges.get("brokerage"),
                "stamp_duty": charges.get("stamp_duty"),
                "gst": gst_total,
                "total": charges.get("total"),
            }
            for key, value in values.items():
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    return None
                if not math.isfinite(number) or number < 0:
                    return None
                totals[key] += number
        return {
            **{key: round(value, 6) for key, value in totals.items()},
            "order_count": len(orders),
            "source": "zerodha_virtual_contract_note",
        }

    def _completed_trade_outcome(
        self,
        bracket: Any,
        *,
        ledger_pnl: Any | None,
        gross_pnl: float | None,
        exit_price: float | None,
        ledger_complete: bool,
    ) -> dict[str, Any]:
        """Build the strategy-facing outcome from confirmed bracket economics."""
        entry_price = (
            ledger_pnl.entry_vwap
            if ledger_pnl is not None
            else getattr(bracket, "entry_fill_price", None)
            or getattr(bracket, "entry_price", None)
        )
        resolved_exit = (
            ledger_pnl.exit_vwap
            if ledger_pnl is not None and ledger_pnl.exit_vwap is not None
            else exit_price
        )
        quantity = int(
            getattr(ledger_pnl, "entry_quantity", 0)
            or getattr(bracket, "quantity", 0)
            or 0
        )
        fills: list[FillLeg] = []
        executed_orders = 2
        if self._fill_ledger is not None:
            with suppress(Exception):
                fills = self._fill_ledger.load_fills(str(bracket.bracket_id))
                executed_orders = max(
                    2,
                    len(
                        {
                            str(fill.order_id)
                            for fill in fills
                            if str(getattr(fill, "order_id", "") or "").strip()
                        }
                    ),
                )
        costs = None
        broker_costs = self._broker_costs_for_confirmed_fills(bracket, fills)
        effective_costs: Mapping[str, Any] | None = broker_costs
        cost_source = (
            "broker_virtual_contract_note"
            if broker_costs is not None
            else "estimated_model"
        )
        net_pnl = gross_pnl
        if (
            gross_pnl is not None
            and entry_price is not None
            and resolved_exit is not None
            and quantity > 0
        ):
            costs = estimate_round_trip_cost(
                entry_price=float(entry_price),
                exit_price=float(resolved_exit),
                quantity=quantity,
                executed_orders=executed_orders,
            )
            if effective_costs is None:
                effective_costs = asdict(costs)
            effective_total = float(effective_costs.get("total") or 0.0)
            net_pnl = round(float(gross_pnl) - effective_total, 2)

        side = str(getattr(bracket, "side", "BUY") or "BUY").upper()
        high = float(
            getattr(bracket, "highest_ltp", entry_price) or entry_price or 0.0
        )
        low = float(
            getattr(bracket, "lowest_ltp", entry_price) or entry_price or 0.0
        )
        entry = float(entry_price or 0.0)

        # Excursion telemetry must include the confirmed executable exit fill.
        # Protection can fire on bid/ask while LTP remains inside the entry,
        # otherwise a real losing trade can be reported with MAE=0.
        if resolved_exit is not None:
            exit_value = float(resolved_exit)
            high = max(high, exit_value)
            low = min(low, exit_value)

        if side == "SELL":
            mfe_points = max(0.0, entry - low)
            mae_points = max(0.0, high - entry)
        else:
            mfe_points = max(0.0, high - entry)
            mae_points = max(0.0, entry - low)
        initial_sl = float(
            getattr(bracket, "initial_sl_trigger_price", None)
            or getattr(bracket, "sl_trigger_price", 0.0)
            or 0.0
        )
        # R-multiple normalisation: MAE/MFE in premium points cannot be compared
        # across trades with different stop distances, so exit tuning needs them
        # expressed in units of the risk actually taken.
        initial_risk = abs(entry - initial_sl) if entry > 0 and initial_sl > 0 else 0.0
        closed_at = float(getattr(bracket, "closed_at", None) or time.time())
        opened_at = float(
            getattr(bracket, "entry_fill_ts", None)
            or getattr(bracket, "created_at", closed_at)
            or closed_at
        )
        provenance = dict(getattr(bracket, "trade_provenance", {}) or {})

        def _finite(value: Any) -> float | None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) and number > 0 else None

        def _elapsed(start: Any, end: Any) -> float | None:
            start_value = _finite(start)
            end_value = _finite(end)
            if start_value is None or end_value is None:
                return None
            return round(max(0.0, end_value - start_value), 3)

        entry_arrival = _finite(provenance.get("entry_arrival_price"))
        entry_bid = _finite(provenance.get("entry_quote_bid"))
        entry_ask = _finite(provenance.get("entry_quote_ask"))
        exit_arrival = _finite(getattr(bracket, "exit_arrival_price", None))
        exit_bid = _finite(getattr(bracket, "exit_quote_bid", None))
        exit_ask = _finite(getattr(bracket, "exit_quote_ask", None))
        entry_slippage = None
        exit_slippage = None
        if entry_arrival is not None and entry_price is not None:
            entry_slippage = (
                float(entry_price) - entry_arrival
                if side == "BUY"
                else entry_arrival - float(entry_price)
            )
        if exit_arrival is not None and resolved_exit is not None:
            exit_slippage = (
                exit_arrival - float(resolved_exit)
                if side == "BUY"
                else float(resolved_exit) - exit_arrival
            )
        trail_activation_r = None
        with suppress(Exception):
            trail_activation_r = round(float(self._trail_activation_r(bracket)), 4)
        trail_revision = int(getattr(bracket, "trail_revision", 0) or 0)
        final_stop_price = _finite(getattr(bracket, "sl_trigger_price", None))
        broker_stop_trigger = _finite(
            getattr(bracket, "exchange_stop_trigger_price", None)
        )
        stop_fill_deviation = None
        if (
            str(getattr(bracket, "exit_order_type", "") or "").upper() == "SL"
            and broker_stop_trigger is not None
            and resolved_exit is not None
        ):
            # Signed loss of fill quality against the resting exchange trigger,
            # *not* quote-arrival slippage. Positive means a worse fill.
            stop_fill_deviation = (
                broker_stop_trigger - float(resolved_exit)
                if side == "BUY"
                else float(resolved_exit) - broker_stop_trigger
            )

        # Retain causal executable observations, without mistaking a quote at
        # close for a broker fill/arrival quote. No quote is manufactured when
        # the cache was stale or the on-tick handler only had LTP.
        research_config = getattr(bracket, "trailing_config", {}) or {}
        raw_quality_path = research_config.get("_research_executable_path", [])
        quality_path = raw_quality_path if isinstance(raw_quality_path, list) else []
        skip_reasons = research_config.get("_adaptive_skip_reasons")
        if not isinstance(skip_reasons, dict):
            skip_reasons = {}
        bid_path = [
            obs for obs in quality_path
            if isinstance(obs, Mapping) and obs.get("source") == "bid"
        ]
        final_quote = bid_path[-1] if bid_path else None
        quote_at = _finite(final_quote.get("ts")) if final_quote else None
        quote_near_exit = bool(
            quote_at is not None and 0 <= closed_at - quote_at <= 3.0
        )
        observed_exit_quote = (
            {
                "source": "last_verified_cached_quote_before_close",
                "bid": final_quote.get("bid"),
                "ask": final_quote.get("ask"),
                "quote_at_epoch": quote_at,
                "age_at_close_ms": round((closed_at - quote_at) * 1000.0, 2),
                "sampled_quote_age_ms": final_quote.get("quote_age_ms"),
                "not_a_broker_execution_arrival_quote": True,
            }
            if final_quote and quote_near_exit
            else None
        )
        shadow = {"ready": False, "reason": "missing_verified_executable_path"}
        if (
            ledger_complete
            and side == "BUY"
            and initial_risk > 0
            and entry > 0
            and quantity > 0
            and effective_costs is not None
        ):
            with suppress(Exception):
                shadow = compare_profit_retention(
                    quality_path,
                    entry=entry,
                    initial_stop=initial_sl,
                    quantity=quantity,
                    round_trip_cost=float(effective_costs.get("total") or 0.0),
                    samples_truncated=bool(
                        research_config.get("_research_executable_path_truncated")
                    ),
                    entry_at=opened_at,
                    exit_at=closed_at,
                    realized_net_pnl=net_pnl,
                    cost_source=cost_source,
                )
        # The original temporal OFI series comes from the already-running
        # strategy evaluation, not a broker poll or a fabricated quote.
        flow_observations = read_orderflow_research(
            str(bracket.symbol), since=opened_at, until=closed_at
        )
        for observation in flow_observations:
            timestamp = float(observation["ts"])
            causal_bid = next(
                (
                    candidate.get("bid")
                    for candidate in reversed(bid_path)
                    if (
                        float(candidate.get("ts") or 0) <= timestamp
                        and timestamp - float(candidate.get("ts") or 0) <= 2.0
                    )
                ),
                None,
            )
            observation["exit_bid"] = causal_bid
        contract_side = str(provenance.get("contract_side") or "").upper()
        if contract_side not in {"CE", "PE"}:
            option_symbol = str(bracket.symbol or "").upper()
            contract_side = (
                "CE" if option_symbol.endswith("CE")
                else "PE" if option_symbol.endswith("PE")
                else ""
            )
        flow_shadow = evaluate_adverse_flow_shadow(
            flow_observations,
            contract_side=contract_side,
            max_window_seconds=15.0,
        )

        execution_quality = {
            "exit_observed_cached_quote": observed_exit_quote,
            "exit_quote_evidence_source": (
                "cached_bid_observation" if observed_exit_quote else "unavailable"
            ),
            "exchange_stop_trigger_price": broker_stop_trigger,
            "stop_trigger_fill_deviation_points": (
                round(stop_fill_deviation, 4)
                if stop_fill_deviation is not None
                else None
            ),
            "entry_arrival_price": entry_arrival,
            "entry_quote_bid": entry_bid,
            "entry_quote_ask": entry_ask,
            "entry_spread_points": (
                round(entry_ask - entry_bid, 4)
                if entry_bid is not None and entry_ask is not None
                else None
            ),
            "entry_slippage_points": (
                round(entry_slippage, 4) if entry_slippage is not None else None
            ),
            "entry_slippage_bps": (
                round(entry_slippage / entry_arrival * 10000.0, 3)
                if entry_slippage is not None and entry_arrival
                else None
            ),
            "entry_slippage_cost": (
                round(entry_slippage * quantity, 2)
                if entry_slippage is not None
                else None
            ),
            "decision_to_entry_fill_seconds": _elapsed(
                provenance.get("decision_ts"),
                getattr(bracket, "entry_fill_ts", None),
            ),
            "entry_submit_to_fill_seconds": _elapsed(
                provenance.get("entry_submit_ts"),
                getattr(bracket, "entry_fill_ts", None),
            ),
            "exit_arrival_price": exit_arrival,
            "exit_quote_bid": exit_bid,
            "exit_quote_ask": exit_ask,
            "exit_quote_age_ms": _finite(getattr(bracket, "exit_quote_age_ms", None)),
            "exit_spread_points": (
                round(exit_ask - exit_bid, 4)
                if exit_bid is not None and exit_ask is not None
                else None
            ),
            "exit_slippage_points": (
                round(exit_slippage, 4) if exit_slippage is not None else None
            ),
            "exit_slippage_bps": (
                round(exit_slippage / exit_arrival * 10000.0, 3)
                if exit_slippage is not None and exit_arrival
                else None
            ),
            "exit_slippage_cost": (
                round(exit_slippage * quantity, 2)
                if exit_slippage is not None
                else None
            ),
            "exit_trigger_to_fill_seconds": _elapsed(
                getattr(bracket, "exit_triggered_at", None), closed_at
            ),
            "exit_submit_to_fill_seconds": _elapsed(
                getattr(bracket, "exit_submitted_at", None), closed_at
            ),
            "exit_order_type": getattr(bracket, "exit_order_type", None),
            "exit_market_fallback": bool(
                getattr(bracket, "exit_market_fallback", False)
            ),
            "exit_rejected_attempts": int(
                getattr(bracket, "exit_rejected_attempts", 0) or 0
            ),
        }
        return {
            **provenance,
            "bracket_id": str(bracket.bracket_id),
            "symbol": str(bracket.symbol),
            "side": side,
            "quantity": quantity,
            "entry_price": float(entry_price) if entry_price is not None else None,
            "exit_price": (
                float(resolved_exit) if resolved_exit is not None else None
            ),
            "gross_pnl": gross_pnl,
            "estimated_costs": asdict(costs) if costs is not None else None,
            "broker_costs": broker_costs,
            "effective_costs": (
                dict(effective_costs) if effective_costs is not None else None
            ),
            "cost_source": cost_source if costs is not None else None,
            "cost_reconciliation": (
                {
                    "estimated_total": round(float(costs.total), 6),
                    "broker_total": round(float(broker_costs["total"]), 6),
                    "difference": round(
                        float(broker_costs["total"]) - float(costs.total), 6
                    ),
                }
                if costs is not None and broker_costs is not None
                else None
            ),
            "net_pnl": net_pnl,
            "initial_risk_points": (
                round(initial_risk, 4) if initial_risk > 0 else None
            ),
            "r_multiple": (
                round(float(net_pnl) / (initial_risk * quantity), 4)
                if initial_risk > 0 and quantity > 0 and net_pnl is not None
                else None
            ),
            "mfe_r": round(mfe_points / initial_risk, 4) if initial_risk > 0 else None,
            "mae_r": round(mae_points / initial_risk, 4) if initial_risk > 0 else None,
            "mfe_points": round(mfe_points, 4),
            "mae_points": round(mae_points, 4),
            "mfe_pnl": round(mfe_points * quantity, 2),
            "mae_pnl": round(mae_points * quantity, 2),
            "holding_seconds": round(max(0.0, closed_at - opened_at), 3),
            "trail_revision": trail_revision,
            "trailing_history": list(
                (getattr(bracket, "trailing_config", None) or {}).get(
                    "trail_history", []
                )
            )[-64:],
            "exchange_stop_evidence": {
                "order_id": getattr(bracket, "exchange_stop_order_id", None),
                "trigger_price": getattr(bracket, "exchange_stop_trigger_price", None),
                "quantity": getattr(bracket, "exchange_stop_quantity", 0),
                "modifications": getattr(bracket, "exchange_stop_modify_count", 0),
                "degraded_reason": getattr(
                    bracket, "exchange_stop_degraded_reason", None
                ),
            },
            "trail_activation_r": trail_activation_r,
            "final_stop_price": final_stop_price,
            "trade_quality_shadow": shadow,
            # This is an audit of optional policy *decisions*, not evidence
            # of broker stop acceptance or of a full-lot missed fill.
            "optional_trailing_evidence": {
                "owner": research_config.get("_optional_trail_owner"),
                "evaluations": research_config.get("_optional_trail_eval_count"),
                "skip_reason_counts": dict(skip_reasons),
                "last_skip_reason": research_config.get("_adaptive_last_skip_reason"),
                "last_skip_bid": _finite(
                    research_config.get("_adaptive_last_skip_bid")
                ),
                "last_skip_at_epoch": _finite(
                    research_config.get("_adaptive_last_skip_at")
                ),
                "adaptive_has_ratcheted": (
                    research_config.get("_adaptive_profit_has_ratcheted") is True
                ),
                "highest_adaptive_qualified_bid": _finite(
                    research_config.get("_adaptive_profit_executable_high")
                ),
                "missing_skip_reason_does_not_prove_success": True,
                "skip_traces_require_recent_cached_bid_above_0p6r": True,
            },
            "adverse_orderflow_shadow": {
                **flow_shadow,
                "sample_count": len(flow_observations),
                "source": "existing_orderflow_3s_causal_research",
                "not_live_exit_authority": True,
            },
            "research_orderflow_path": [
                {
                    "ts": item["ts"],
                    "ofi_3s_norm": item["ofi_3s_norm"],
                    "fresh": item["fresh"],
                    "exit_bid": item.get("exit_bid"),
                }
                for item in flow_observations
            ],
            "research_quote_path": {
                "source": "sampled_cached_option_bid_no_broker_poll",
                "complete": not bool(
                    research_config.get("_research_executable_path_truncated")
                ),
                "quote_samples": len(quality_path),
                "verified_bid_samples": len(bid_path),
                "full_lot_bid_samples": sum(
                    1 for item in bid_path
                    if item.get("full_lot_bid_proven") is True
                ),
                "top_bid_without_full_lot_proof": sum(
                    1 for item in bid_path
                    if item.get("full_lot_bid_proven") is not True
                ),
                "best_bid_not_a_full_lot_fill": True,
                "first_sample_epoch": (
                    quality_path[0].get("ts") if quality_path else None
                ),
                "last_sample_epoch": (
                    quality_path[-1].get("ts") if quality_path else None
                ),
                # Retain the existing first six fields for historical readers.
                # Proof fields allow independent full-quantity and freshness checks.
                "sample_fields": [
                    "ts", "bid", "ask", "source", "virtual_stop", "exchange_stop",
                    "full_lot_bid_proven", "top_bid_qty", "required_qty",
                    "quote_age_ms", "market_age_ms",
                ],
                "samples": [
                    [
                        item.get("ts"), item.get("bid"), item.get("ask"),
                        item.get("source"), item.get("virtual_stop"),
                        item.get("exchange_stop"),
                        item.get("full_lot_bid_proven"),
                        item.get("top_bid_qty"),
                        item.get("required_qty"),
                        item.get("quote_age_ms"),
                        item.get("market_age_ms"),
                    ]
                    for item in quality_path
                    if isinstance(item, Mapping)
                ],
            },
            "entry_market_quality_evidence": provenance.get(
                "smc_entry_extension_audit"
            ),
            "execution_quality": execution_quality,
            "exit_reason": str(
                getattr(bracket, "exit_reason", None) or bracket.close_source or ""
            ),
            "close_source": str(bracket.close_source or ""),
            "ledger_complete": bool(ledger_complete),
        }

    def _close_bracket(
        self,
        bracket: Any,
        *,
        close_source: str,
        exit_price: float | None = None,
    ) -> None:
        # Idempotency + single-flight for FINAL accounting.
        #
        # A second closure of an already-accounted bracket re-entered the
        # accounting block with remaining_quantity already 0, raised
        # "final exit identity, quantity or fill price unavailable", and
        # latched ledger_blocked=True with
        # fill_ledger_degraded:final_exit_accounting_failed. That latch does
        # not self-heal: _retry_ledger_block() sees a pending exit marker with
        # quantity 0 and returns before reaching its closed-and-complete
        # recovery, so entries stayed blocked with
        # ENTRY_BLOCKED_NATIVE_GATE reason=unresolved_exit_position even after
        # position reconciliation succeeded.
        #
        # Both orderings must be covered: a sequential re-close, and two
        # callers (watchdog / tick processing / reconciliation) beginning
        # final accounting concurrently.
        with self._lock:
            already_accounted = bool(
                getattr(bracket, "exit_executed", False)
                and int(getattr(bracket, "remaining_quantity", 0) or 0) <= 0
            )
            if already_accounted or getattr(bracket, "_final_close_in_progress", False):
                _core.LOGGER.info(
                    "BRACKET_CLOSE_ALREADY_ACCOUNTED bracket_id=%s close_source=%s",
                    getattr(bracket, "bracket_id", None),
                    close_source,
                    extra={
                        "event": "BRACKET_CLOSE_ALREADY_ACCOUNTED",
                        "bracket_id": str(getattr(bracket, "bracket_id", "") or ""),
                        "symbol": getattr(bracket, "symbol", None),
                        "close_source": close_source,
                        "concurrent": not already_accounted,
                    },
                )
                return
            setattr(bracket, "_final_close_in_progress", True)

        order_id = str(bracket.exit_order_id or bracket.pending_exit_order_id or "")
        closing_quantity = int(bracket.remaining_quantity or 0)
        resolved_price = self._resolved_exit_price(bracket, exit_price)
        ledger_complete = False
        ledger_pnl = None
        try:
            if not order_id or closing_quantity <= 0 or resolved_price is None:
                raise FillValidationError("final exit identity, quantity or fill price unavailable")
            self._record_exit_fill(
                bracket,
                order_id=order_id,
                quantity=closing_quantity,
                price=resolved_price,
                target="FINAL",
                reason=str(bracket.exit_reason or close_source),
            )
            if self._fill_ledger is None:
                raise FillLedgerError("fill ledger unavailable after final fill")
            ledger_pnl = self._fill_ledger.realized_pnl(str(bracket.bracket_id))
            if not ledger_pnl.complete:
                raise FillValidationError(
                    f"ledger incomplete entry={ledger_pnl.entry_quantity} exit={ledger_pnl.exit_quantity}"
                )
            ledger_complete = True
        except Exception as exc:  # noqa: BLE001
            setattr(bracket, "_ledger_pending_exit_order_id", order_id or None)
            setattr(bracket, "_ledger_pending_exit_quantity", closing_quantity)
            setattr(bracket, "_ledger_pending_exit_price", resolved_price)
            setattr(bracket, "_ledger_pending_exit_target", "FINAL")
            self._block_ledger_release(
                bracket,
                reason="final_exit_accounting_failed",
                payload={"order_id": order_id, "error": str(exc)},
            )

        with self._lock:
            setattr(bracket, "_final_close_in_progress", False)
            bracket.remaining_quantity = 0
            bracket.exit_executed = True
            bracket.exit_pending = False
            bracket.exit_in_progress = False
            bracket.active = False
            bracket.position_flat_confirmed = True
            bracket.exit_state = _core.BracketExitLifecycle.CLOSED.value
            bracket.entry_status = "CLOSED"
            bracket.pending_exit_order_id = None
            positions = getattr(self.order_manager, "_positions", None)
            position_zero = True
            unresolved_exit = False
            if positions is not None:
                getter = getattr(positions, "get_position", None)
                if callable(getter):
                    with suppress(Exception):
                        position_zero = getter(bracket.symbol) is None
                checker = getattr(positions, "is_exit_converging", None)
                if callable(checker):
                    with suppress(Exception):
                        unresolved_exit = bool(checker(bracket.symbol))
            if position_zero and not unresolved_exit:
                bracket.exit_submission_inflight = False
                bracket.exit_intent = None
                bracket.expected_exit_side = None
                bracket.expected_exit_qty = 0
                bracket.exit_correlation_id = None
            bracket.close_source = close_source
            bracket.closed_at = time.time()
            if resolved_price is not None:
                bracket.exit_price = resolved_price
            bracket.updated_at = bracket.closed_at
            self._exit_cooldowns.pop(bracket.entry_order_id, None)
            setattr(
                bracket,
                "ledger_realized_pnl",
                ledger_pnl.to_dict() if ledger_pnl is not None else None,
            )

        snapshot_persisted = True
        try:
            self.save_state()
        except Exception as exc:  # noqa: BLE001
            snapshot_persisted = False
            self._block_ledger_release(
                bracket,
                reason="closed_snapshot_persist_failed",
                payload={"error": str(exc)},
            )

        gross_pnl = (
            ledger_pnl.gross_pnl
            if ledger_complete and ledger_pnl is not None
            else None
        )
        net_pnl = (
            ledger_pnl.net_pnl
            if ledger_complete and ledger_pnl is not None
            else None
        )
        outcome = self._completed_trade_outcome(
            bracket,
            ledger_pnl=ledger_pnl,
            gross_pnl=gross_pnl,
            exit_price=resolved_price,
            ledger_complete=ledger_complete,
        )
        setattr(bracket, "_completed_trade_outcome", outcome)
        net_pnl = outcome["net_pnl"]
        _core.LOGGER.info(
            "BRACKET_CLOSED bracket_id=%s symbol=%s close_source=%s side=%s "
            "qty=%s entry=%s exit=%s pnl=%s net_pnl=%s r=%s mfe_r=%s mae_r=%s "
            "trail_rev=%s final_sl=%s exit_reason=%s ledger_complete=%s "
            "cost_source=%s charged_total=%s cost_model_delta=%s",
            bracket.bracket_id,
            bracket.symbol,
            close_source,
            bracket.side,
            int(bracket.quantity or 0),
            ledger_pnl.entry_vwap if ledger_pnl is not None else bracket.entry_price,
            ledger_pnl.exit_vwap if ledger_pnl is not None else resolved_price,
            gross_pnl,
            net_pnl,
            outcome.get("r_multiple"),
            outcome.get("mfe_r"),
            outcome.get("mae_r"),
            outcome.get("trail_revision"),
            outcome.get("final_stop_price"),
            outcome.get("exit_reason"),
            ledger_complete,
            outcome.get("cost_source"),
            (outcome.get("effective_costs") or {}).get("total"),
            (outcome.get("cost_reconciliation") or {}).get("difference"),
        )
        self._log_bracket_event(
            "BRACKET_CLOSED",
            bracket,
            meta={
                "close_source": close_source,
                "exit_order_id": order_id,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "ledger_complete": ledger_complete,
                "completed_trade": outcome,
            },
        )
        self._notify_open_position_priority("close", bracket.symbol)
        with suppress(Exception):
            self._notify_event(
                "BRACKET_CLOSED",
                {
                    "symbol": bracket.symbol,
                    "quantity": int(bracket.quantity or 0),
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "ledger_complete": ledger_complete,
                    "close_source": close_source,
                    "completed_trade": outcome,
                },
            )

        if ledger_complete and snapshot_persisted:
            self._clear_ledger_release(bracket)
            hook = self._on_exit_complete_hook
            if hook is not None and not getattr(bracket, "_ledger_release_hook_fired", False):
                try:
                    hook(bracket.symbol)
                    setattr(bracket, "_ledger_release_hook_fired", True)
                except Exception:
                    _core.LOGGER.exception(
                        "BRACKET_EXIT_COMPLETE_HOOK_FAILED symbol=%s", bracket.symbol
                    )

    def _retry_ledger_block(self, bracket: Any) -> bool:
        try:
            replayed = False
            pending_entry = getattr(bracket, "_ledger_pending_entry_price", None)
            if pending_entry is not None:
                self._record_entry_fill(bracket, float(pending_entry))
                delattr(bracket, "_ledger_pending_entry_price")
                replayed = True

            pending_order = getattr(bracket, "_ledger_pending_exit_order_id", None)
            if pending_order:
                quantity = int(getattr(bracket, "_ledger_pending_exit_quantity", 0) or 0)
                price = getattr(bracket, "_ledger_pending_exit_price", None)
                target = getattr(bracket, "_ledger_pending_exit_target", None)
                if quantity <= 0 or price is None:
                    return False
                self._record_exit_fill(
                    bracket,
                    order_id=str(pending_order),
                    quantity=quantity,
                    price=float(price),
                    target=str(target or "RECOVERED"),
                    reason="LEDGER_RECONCILIATION",
                )
                for name in (
                    "_ledger_pending_exit_order_id",
                    "_ledger_pending_exit_quantity",
                    "_ledger_pending_exit_price",
                    "_ledger_pending_exit_target",
                ):
                    with suppress(AttributeError):
                        delattr(bracket, name)
                replayed = True

            if (
                bracket.exit_state != _core.BracketExitLifecycle.CLOSED.value
                and not replayed
            ):
                # Durable block on a still-open bracket with nothing to replay
                # (markers lost, e.g. the state snapshot itself failed to persist
                # before a restart). Keep the entry freeze latched; closure
                # reconciliation clears it once flat + ledger-complete.
                return False

            if bracket.exit_state == _core.BracketExitLifecycle.CLOSED.value:
                if not self._safe_position_flat(
                    bracket.symbol,
                    product=bracket.product if self._is_live_execution() else None,
                ):
                    return False
                if self._fill_ledger is None:
                    return False
                pnl = self._fill_ledger.realized_pnl(str(bracket.bracket_id))
                if not pnl.complete:
                    return False
                setattr(bracket, "ledger_realized_pnl", pnl.to_dict())
                self.save_state()
                hook = self._on_exit_complete_hook
                if hook is not None and not getattr(
                    bracket, "_ledger_release_hook_fired", False
                ):
                    setattr(
                        bracket,
                        "_completed_trade_outcome",
                        self._completed_trade_outcome(
                            bracket,
                            ledger_pnl=pnl,
                            gross_pnl=pnl.gross_pnl,
                            exit_price=pnl.exit_vwap,
                            ledger_complete=True,
                        ),
                    )
                    hook(bracket.symbol)
                    setattr(bracket, "_ledger_release_hook_fired", True)
            self._clear_ledger_release(bracket)
            return True
        except Exception as exc:  # noqa: BLE001
            _core.LOGGER.error(
                "FILL_LEDGER_RECONCILE_FAILED bracket_id=%s error=%s",
                bracket.bracket_id,
                exc,
            )
            return False

    def _retry_blocked_releases(self) -> None:
        with self._lock:
            bracket_ids = list(self._ledger_blocked)
        for bracket_id in bracket_ids:
            bracket = self._find_bracket_by_id(bracket_id)
            if bracket is not None:
                self._retry_ledger_block(bracket)

    def has_unresolved_exit(self) -> bool:
        self._retry_blocked_releases()
        with self._lock:
            blocked = bool(self._ledger_blocked)
        return blocked or super().has_unresolved_exit()

    def get_first_unresolved_exit_bracket_id(self) -> str | None:
        self._retry_blocked_releases()
        with self._lock:
            if self._ledger_blocked:
                return next(iter(self._ledger_blocked))
        return super().get_first_unresolved_exit_bracket_id()


__all__ = ["LedgerBracketManager"]
