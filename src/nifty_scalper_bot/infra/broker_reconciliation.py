"""Read-only NIFTY broker evidence for the existing private market-day archive.

Safety: No calls to order mutation, authentication, strategy or risk controls.
Only aggregate counts and fixed status codes leave the process.
Order and fill identity must agree on contract, product and transaction side.
Local terminal lifecycle counts and exact local journal links are reported
separately from broker exposure; a journal link is not broker fill proof.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo

from nifty_scalper_bot.config.paths import get_data_dir
from nifty_scalper_bot.execution.exchange_stop_proof import verify_exchange_stop_order
from nifty_scalper_bot.execution.order_state import (
    DomainOrderState,
    map_broker_order_status,
)
from nifty_scalper_bot.execution.position_snapshot import decode_position_snapshot
from nifty_scalper_bot.journal.trade_ledger import load_trade_ledger_rows
from nifty_scalper_bot.utils.market_hours import is_nifty_option_symbol
from nifty_scalper_bot.utils.symbols import is_strategy_instrument, normalize_symbol

_IST = ZoneInfo("Asia/Kolkata")
_TERMINAL = {
    DomainOrderState.FILLED,
    DomainOrderState.REJECTED,
    DomainOrderState.CANCELLED,
}


def _in_scope(symbol: str) -> bool:
    return (
        bool(is_strategy_instrument(symbol) and is_nifty_option_symbol(symbol))
        and symbol.removeprefix("NFO:NIFTY")[:1].isdigit()
    )


def _symbol(row: Mapping[str, Any]) -> str:
    instrument = str(row.get("tradingsymbol") or row.get("symbol") or "")
    exchange = str(row.get("exchange") or "")
    if not instrument or (not exchange and ":" not in instrument):
        raise ValueError("missing_instrument")
    return str(
        normalize_symbol(
            instrument if ":" in instrument else f"{exchange}:{instrument}"
        )
    )


def _quantity(value: object) -> int:
    # Reject missing, fractional, boolean and negative quantities rather than
    # converting malformed data to zero.
    text = str(value).strip()
    if not text.isdecimal():
        raise ValueError("invalid_quantity")
    return int(text)


def _rows(raw: object) -> list[Mapping[str, Any]]:
    if not isinstance(raw, list) or any(not isinstance(row, Mapping) for row in raw):
        raise ValueError("invalid_collection")
    return [row for row in raw if _in_scope(_symbol(row))]


def _uncovered_positions(
    positions: Any, orders: Mapping[str, Any], manager: Any
) -> int:
    """Require unique, exact exchange stop proof for each nonzero product row."""
    uncovered = 0
    for position in positions:
        if not position.quantity:
            continue
        product = str(position.raw.get("product") or "").strip().upper()
        side = "BUY" if position.quantity > 0 else "SELL"
        covered: dict[str, int] = {}
        brackets = (
            manager.get_all_brackets_for_symbol(position.symbol)
            if manager is not None
            else ()
        )
        for bracket in brackets:
            if (
                str(bracket.product).upper() != product
                or bracket.side != side
                or bracket.position_flat_confirmed
                or bracket.remaining_quantity <= 0
            ):
                continue
            order_id = str(bracket.exchange_stop_order_id or "")
            qty = min(bracket.exchange_stop_quantity or 0, bracket.remaining_quantity)
            if not order_id or qty <= 0 or not product:
                continue
            ok, _ = verify_exchange_stop_order(
                orders.get(order_id, {}),
                order_id=order_id,
                symbol=position.symbol,
                entry_side=side,
                product=product,
                quantity=qty,
                trigger_price=bracket.exchange_stop_trigger_price,
                limit_price=bracket.exchange_stop_limit_price,
            )
            if ok:
                covered[order_id] = qty
        if sum(covered.values()) != abs(position.quantity):
            uncovered += 1
    return uncovered


def _local_lifecycle_counts(ctx: Any) -> dict[str, int]:
    """Archive aggregate local lifecycle debt, separate from broker truth."""
    manager = getattr(ctx, "position_manager", None)
    getter = getattr(manager, "unresolved_terminal_summary", None)
    if not callable(getter):
        return {}
    try:
        snapshot = getter()
    except Exception:
        return {}
    if not isinstance(snapshot, Mapping):
        return {}
    return {
        f"local_unresolved_terminal_{key}": value
        for key in ("count", "current_session_count", "prior_session_count")
        if type(value := snapshot.get(key)) is int and value >= 0
    }


def _local_terminal_ledger_links(
    ctx: Any, journal: list[dict[str, Any]] | None, *, journal_limit: int
) -> dict[str, str | int | bool]:
    """Join exact local order IDs without archiving IDs or treating links as proof."""
    getter = getattr(
        getattr(ctx, "position_manager", None),
        "read_unresolved_terminal_order_ids",
        None,
    )
    if not callable(getter):
        return {"status": "terminal_snapshot_unavailable"}
    try:
        order_ids = getter()
    except Exception:
        return {"status": "terminal_snapshot_unavailable"}
    if not isinstance(order_ids, tuple) or any(
        not isinstance(order_id, str) or not order_id for order_id in order_ids
    ):
        return {"status": "terminal_snapshot_unavailable"}
    if order_ids and not journal:
        return {"status": "journal_unavailable"}

    exact_links: dict[str, list[bool]] = defaultdict(list)
    for row in journal or ():
        closed = row.get("state") == "CLOSED" and row.get("ledger_complete") is True
        for field in ("entry_order_id", "exit_order_id"):
            order_id = row.get(field)
            if isinstance(order_id, str) and order_id:
                exact_links[order_id].append(closed)

    checked = {
        "linked_to_complete_closed_row": 0,
        "linked_to_other_row": 0,
        "ambiguous_order_links": 0,
        "not_in_sampled_journal": 0,
    }
    for order_id in order_ids:
        candidates = exact_links.get(order_id, [])
        if not candidates:
            key = "not_in_sampled_journal"
        elif len(candidates) != 1:
            key = "ambiguous_order_links"
        elif candidates[0]:
            key = "linked_to_complete_closed_row"
        else:
            key = "linked_to_other_row"
        checked[key] += 1
    return {
        "status": "observed",
        "terminal_records_checked": len(order_ids),
        **checked,
        "journal_limit_reached": journal is not None and len(journal) >= journal_limit,
    }


def read_broker_reconciliation(ctx: Any) -> dict[str, Any]:
    """Sample orders, fills and positions using the existing broker session.

    Independent reads are not atomic. Inconsistent quantities are reported,
    not repaired; a failed, stale or malformed read cannot produce a flat result.
    """
    started = monotonic()
    observed_at = datetime.now(timezone.utc)
    status: dict[str, Any] = {
        "v": 1,
        "scope": "nifty_options",
        "source": "zerodha_rest",
        "observed_at": observed_at.isoformat(),
        "status": "unavailable",
        **_local_lifecycle_counts(ctx),
    }
    provider = getattr(ctx, "broker_client", None)
    broker = getattr(provider, "client", getattr(provider, "_broker", provider))
    if broker is None:
        return {**status, "reason": "broker_unavailable"}
    try:
        orders = _rows(broker.get_orders(allow_cache_fallback=False))
        trades = _rows(broker.get_day_trades())
        snapshot = decode_position_snapshot(broker.get_positions())
        positions = [row for row in snapshot.rows if _in_scope(row.symbol)]
    except Exception:  # diagnostic failure must not interrupt archive publication
        return {**status, "reason": "broker_read_unverified"}
    if (
        monotonic() - started > 15
        or datetime.now(_IST).date() != observed_at.astimezone(_IST).date()
    ):
        return {**status, "reason": "snapshot_window_exceeded"}

    try:
        by_id = {str(order["order_id"] or "").strip(): order for order in orders}
        if len(by_id) != len(orders) or "" in by_id:
            raise ValueError("ambiguous_order_identity")
        order_fills = {
            key: qty
            for key, order in by_id.items()
            if (qty := _quantity(order.get("filled_quantity"))) > 0
        }
        fill_qty: Counter[str] = Counter()
        trade_ids: set[str] = set()
        fill_identity_consistent = True
        for row in trades:
            order_id = str(row["order_id"] or "").strip()
            trade_id = str(row["trade_id"] or "").strip()
            qty = _quantity(row.get("quantity"))
            if not order_id or not trade_id or trade_id in trade_ids or not qty:
                raise ValueError("invalid_trade_identity")
            trade_ids.add(trade_id)
            order = by_id.get(order_id)
            product = str(row.get("product") or "").strip().upper()
            side = str(row.get("transaction_type") or "").strip().upper()
            if (
                order is None
                or _symbol(row) != _symbol(order)
                or not product
                or product != str(order.get("product") or "").strip().upper()
                or side not in {"BUY", "SELL"}
                or side != str(order.get("transaction_type") or "").strip().upper()
            ):
                fill_identity_consistent = False
            fill_qty[order_id] += qty
        states = [map_broker_order_status(row.get("status")).state for row in orders]
        uncovered = _uncovered_positions(
            positions, by_id, getattr(ctx, "bracket_manager", None)
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return {**status, "reason": "broker_evidence_invalid"}

    # Broker day trade IDs and local ledger IDs never leave the host. Only
    # order identity is compared here; this is not a P&L/cost audit.
    journal_limit = 1000
    journal = None
    try:
        path = get_data_dir() / "trades.db"
        journal = (
            load_trade_ledger_rows(path, limit=journal_limit, closed_only=False)
            if path.is_file()
            else None
        )
        local_ids = {
            str(row[key])
            for row in journal or ()
            for key in ("entry_order_id", "exit_order_id")
            if row.get(key)
        }
        fills_without_ledger = (
            len(set(fill_qty) - local_ids) if journal is not None else None
        )
    except Exception:  # local journal absence is unknown, not an empty ledger
        journal = None
        fills_without_ledger = None

    consistent = (
        fill_identity_consistent
        and order_fills == dict(fill_qty)
        and DomainOrderState.UNKNOWN not in states
    )
    return {
        **status,
        "status": "observed" if consistent else "inconsistent",
        "orders": len(orders),
        "nonterminal_orders": sum(state not in _TERMINAL for state in states),
        "unknown_order_states": states.count(DomainOrderState.UNKNOWN),
        "fills": len(trades),
        "filled_orders_without_ledger_id": fills_without_ledger,
        "local_terminal_ledger_links": _local_terminal_ledger_links(
            ctx, journal, journal_limit=journal_limit
        ),
        "nonflat_positions": sum(row.quantity != 0 for row in positions),
        "positions_without_exact_broker_stop": uncovered,
    }
