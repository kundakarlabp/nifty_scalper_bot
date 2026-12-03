"""Read-only ledger-to-broker tradebook reconciliation.

Accept Kite fills directly, or match Console fills through the saved identity bridge.
This is not a live broker
connection, account-position check, or final contract-note charge authority.
Only exact entry/exit order-ID matches are eligible for fill verification.
Historical CLOSED rows with incomplete ledger evidence are counted explicitly as
unverified and cannot become broker-reconciled P&L.
Safety: Missing fill identity or settled charges cannot become confirmed net P&L.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_REQUIRED = {
    "trade_id": ("trade_id", "broker_trade_id"),
    "order_id": ("order_id",),
    "symbol": ("tradingsymbol", "symbol"),
    "side": ("transaction_type", "side"),
    "quantity": ("quantity",),
    "price": ("average_price", "price"),
}


def _valid_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _console_order_links(
    path: Path,
) -> dict[tuple[date, str, str, str], set[str]]:
    """Index exact Kite/Console links, rejecting conflicts."""
    with path.expanduser().open(encoding="utf-8") as handle:
        state = json.load(handle)
    ledger = state.get("broker_order_ledger") if isinstance(state, dict) else None
    if not isinstance(ledger, dict):
        raise ValueError("broker_order_state_ledger_missing")
    links: dict[tuple[date, str, str, str], set[str]] = defaultdict(set)
    conflicting: set[tuple[date, str, str]] = set()
    for kite_id, row in ledger.items():
        if not isinstance(row, dict) or row.get("order_id") != kite_id or not kite_id:
            continue
        exchange_id = row.get("exchange_order_id")
        symbol = str(row.get("symbol") or "").upper()
        side = str(row.get("side") or "").upper()
        if (
            not isinstance(exchange_id, str)
            or not exchange_id
            or exchange_id == kite_id
            or not symbol.startswith("NFO:")
            or side not in {"BUY", "SELL"}
        ):
            continue
        try:
            stamp = datetime.fromisoformat(str(row.get("broker_order_timestamp") or ""))
        except ValueError:
            continue
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(timezone(timedelta(hours=5, minutes=30)))
        group = (stamp.date(), _normalized_symbol(symbol), side)
        if row.get("exchange_order_id_conflict") is not False:
            conflicting.add(group)
        links[(*group, exchange_id)].add(kite_id)
    return {key: ids for key, ids in links.items() if key[:3] not in conflicting}


def read_broker_tradebook_csv(
    path: Path, *, console_order_state: Path | None = None
) -> list[dict[str, Any]]:
    """Read direct Kite IDs or opt in to a date-scoped Console order bridge."""
    links = _console_order_links(console_order_state) if console_order_state else None
    with path.expanduser().open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        columns = {
            key: next((option for option in aliases if option in headers), None)
            for key, aliases in _REQUIRED.items()
        }
        if links is not None and columns["side"] is None and "trade_type" in headers:
            columns["side"] = "trade_type"
        missing = [key for key, column in columns.items() if column is None]
        if links is not None and "trade_date" not in headers:
            missing.append("trade_date")
        if missing:
            raise ValueError(
                "broker_tradebook_missing_columns:" + ",".join(sorted(missing))
            )
        resolved: list[dict[str, Any]] = []
        seen_trade_ids: set[str] = set()
        for number, raw in enumerate(reader, start=2):
            row = {
                key: str(raw.get(column) or "").strip()
                for key, column in columns.items()
                if column is not None
            }
            quantity_value = _valid_number(row["quantity"])
            price_value = _valid_number(row["price"])
            if (
                any(not row[key] for key in ("trade_id", "order_id", "symbol", "side"))
                or row["side"].upper() not in {"BUY", "SELL"}
                or quantity_value is None
                or quantity_value <= 0
                or not quantity_value.is_integer()
                or price_value is None
                or price_value <= 0
            ):
                raise ValueError(f"broker_tradebook_invalid_row:{number}")
            if row["trade_id"] in seen_trade_ids:
                raise ValueError(f"broker_tradebook_duplicate_trade_id:{number}")
            seen_trade_ids.add(row["trade_id"])
            fill = {
                "trade_id": row["trade_id"],
                "order_id": row["order_id"],
                "symbol": row["symbol"].upper(),
                "side": row["side"].upper(),
                "quantity": int(quantity_value),
                "price": price_value,
            }
            if links is not None:
                try:
                    fill_day = date.fromisoformat(
                        str(raw.get("trade_date") or "").strip()
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"broker_tradebook_invalid_trade_date:{number}"
                    ) from exc
                key = (
                    fill_day,
                    _normalized_symbol(fill["symbol"]),
                    row["side"].upper(),
                    row["order_id"],
                )
                ids = links.get(key, ())
                if len(ids) == 1:
                    fill["order_id"] = next(iter(ids))
                else:
                    fill["order_identity_unmapped"] = True
            resolved.append(fill)
    if not resolved:
        raise ValueError("broker_tradebook_empty")
    return resolved


def _normalized_symbol(value: Any) -> str:
    return str(value or "").strip().upper().rsplit(":", 1)[-1]


def _order_fill_evidence(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_symbol: str,
    expected_side: str,
    expected_quantity: int,
    expected_price: float,
    price_tolerance: float,
) -> str:
    if not rows:
        return "missing_order_fills"
    if any(
        _normalized_symbol(row["symbol"]) != expected_symbol
        or row["side"] != expected_side
        for row in rows
    ):
        return "symbol_or_side_mismatch"
    quantity = sum(int(row["quantity"]) for row in rows)
    if quantity < expected_quantity:
        return "partial_order_fills"
    if quantity > expected_quantity:
        return "quantity_mismatch"
    vwap = sum(float(row["price"]) * int(row["quantity"]) for row in rows) / quantity
    if abs(vwap - expected_price) > price_tolerance + 1e-9:
        return "fill_price_mismatch"
    return "matched"


def summarize_broker_tradebook_reconciliation(
    ledger_rows: Sequence[Mapping[str, Any]],
    broker_fills: Sequence[Mapping[str, Any]],
    *,
    price_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Verify exact order-fill evidence, never infer charges or live positions."""
    if not math.isfinite(price_tolerance) or price_tolerance < 0:
        raise ValueError("invalid_price_tolerance")
    by_order: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    broker_trade_ids: set[str] = set()
    unmapped_fill_rows = 0
    for fill in broker_fills:
        trade_id = str(fill.get("trade_id") or "").strip()
        order_id = str(fill.get("order_id") or "").strip()
        if not trade_id or not order_id or trade_id in broker_trade_ids:
            raise ValueError("broker_tradebook_duplicate_or_missing_fill_identity")
        broker_trade_ids.add(trade_id)
        if fill.get("order_identity_unmapped") is True:
            unmapped_fill_rows += 1
            continue
        by_order[order_id].append(fill)

    results: list[dict[str, str]] = []
    status_counts: dict[str, int] = defaultdict(int)
    referenced_order_ids: set[str] = set()
    complete_rows = 0
    incomplete_closed_rows = 0
    for ledger in ledger_rows:
        if str(ledger.get("state") or "").upper() != "CLOSED":
            continue
        trade_id = str(ledger.get("trade_id") or "")
        if ledger.get("ledger_complete") not in (1, True):
            # Do not silently exclude CLOSED historical rows with missing
            # broker evidence: they remain explicitly unverified, never P&L.
            incomplete_closed_rows += 1
            status_counts["ledger_incomplete"] += 1
            results.append(
                {"trade_id": trade_id, "fill_verification": "ledger_incomplete"}
            )
            continue
        complete_rows += 1
        entry_order_id = str(ledger.get("entry_order_id") or "").strip()
        exit_order_id = str(ledger.get("exit_order_id") or "").strip()
        quantity_value = _valid_number(ledger.get("quantity"))
        entry_price = _valid_number(ledger.get("entry_price"))
        exit_price = _valid_number(ledger.get("exit_price"))
        symbol = _normalized_symbol(ledger.get("symbol"))
        side = str(ledger.get("side") or "").strip().upper()
        if (
            not trade_id
            or not entry_order_id
            or not exit_order_id
            or entry_order_id == exit_order_id
            or not symbol
            or side != "BUY"
            or quantity_value is None
            or quantity_value <= 0
            or not quantity_value.is_integer()
            or entry_price is None
            or exit_price is None
        ):
            status = "insufficient_ledger_identity"
        else:
            referenced_order_ids.update((entry_order_id, exit_order_id))
            entry_status = _order_fill_evidence(
                by_order.get(entry_order_id, ()),
                expected_symbol=symbol,
                expected_side="BUY",
                expected_quantity=int(quantity_value),
                expected_price=entry_price,
                price_tolerance=price_tolerance,
            )
            exit_status = _order_fill_evidence(
                by_order.get(exit_order_id, ()),
                expected_symbol=symbol,
                expected_side="SELL",
                expected_quantity=int(quantity_value),
                expected_price=exit_price,
                price_tolerance=price_tolerance,
            )
            status = (
                "fills_matched"
                if entry_status == exit_status == "matched"
                else f"entry:{entry_status};exit:{exit_status}"
            )
        status_counts[status] += 1
        results.append({"trade_id": trade_id, "fill_verification": status})

    matched = status_counts.get("fills_matched", 0)
    return {
        "source": "explicit_user_supplied_broker_tradebook_csv",
        "broker_tradebook_fill_rows": len(broker_fills),
        "unmapped_console_fill_rows": unmapped_fill_rows,
        "completed_ledger_rows": complete_rows,
        "incomplete_closed_ledger_rows": incomplete_closed_rows,
        "all_closed_ledger_rows": complete_rows + incomplete_closed_rows,
        "fills_verified_trade_count": matched,
        "unverified_completed_trade_count": complete_rows - matched,
        "unverified_closed_trade_count": (
            complete_rows + incomplete_closed_rows - matched
        ),
        "statuses": dict(sorted(status_counts.items())),
        "trades": results,
        "unreferenced_broker_order_count": len(
            set(by_order).difference(referenced_order_ids)
        ),
        "actual_contract_note_charges_verified": False,
        "final_net_pnl_broker_reconciled": False,
        "live_positions_inferred": False,
        "limitations": (
            "Fill-only verification; missing or split exit orders cannot be "
            "assumed flat. Final net P&L requires separate settled contract "
            "notes and charge attribution."
        ),
    }
