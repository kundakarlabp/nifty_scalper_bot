#!/usr/bin/env python3
"""Purpose: Audit original captured replay epochs and same-epoch quote outcomes.

Responsibilities: Verify writer sidecars and isolate original process epochs;
optionally exclude explicitly unprovable upstream epochs from a pinned partial
research report without changing strict default behavior or writer checks;
reconcile every IST-day decision through candidate-inclusion and setup-ID
denominators, report missing selected quote context by role, and measure exact-
contract forward quote coverage without crossing a restart or basket change.
Independently classify recorded five-level WS FULL observations using the
shared recorded WS and broker CSV catalog provenance, selected phase and depth.
Also pass original completed histories and exact-token WS receive-time minutes
to the independent market-first benchmark, distinct from journal candidates.
Optional predeclared session-local quote anchors reuse the same strict full-lot
paths for timing and adverse/favourable excursion evidence, never trade votes.
These stricter quote markouts are NOT exchange fill or live execution evidence.
Boundaries: Offline SHADOW-only, no broker or network calls and no live changes.
Safety: Missing quote paths, incomplete segment fidelity and absent fills never
become synthesized outcomes or a strategy-promotion recommendation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from scripts.reporting.market_first_epoch import (
    _quote_outcome,
    _strike_pair,
    analyze_market_first,
    captured_lots,
    captured_otm_neighbors,
    completed_history,
    observed_futures_tick,
    source_quote_fresh,
)
from scripts.reporting.rejected_setup_forward_markout import (
    load_archive_quotes,
    observed_markout,
    recorded_catalog_positive_int,
    recorded_ws_full_source,
)

from nifty_scalper_bot.backtesting.replay_fidelity import _selected, audit_session
from nifty_scalper_bot.backtesting.runtime_research import validate_replay_epochs
from nifty_scalper_bot.backtesting.setup_opportunity_analysis import (
    _research_context,
    canonicalize_setup_opportunities,
)
from nifty_scalper_bot.infra.market_research_report import (
    _cost_model,
    _quote_path_dense,
    _session_decision_rows,
)
from nifty_scalper_bot.journal.trade_ledger import load_candidate_decision_rows
from nifty_scalper_bot.ops.research_jobs import (
    normalize_quote_anchors,
    partition_replay_runs,
)
from nifty_scalper_bot.storage.replay_archive import archive_fingerprint, iter_session
from nifty_scalper_bot.utils.symbols import normalize_symbol

_IST = ZoneInfo("Asia/Kolkata")
_HORIZONS = (60, 180, 300, 600, 900)
_STRESS_BPS = (10.0, 25.0, 50.0)
_DEFAULT_LOT = 65  # Research assumption, not an exchange or broker fill.


def _semantic_sha256(path: Path) -> str:
    """Pin uncompressed JSONL bytes across validated gzip compaction."""
    digest = hashlib.sha256()
    reader = gzip.open if path.name.endswith(".gz") else Path.open
    with reader(path, "rb") as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def _day_from_filename(path: Path) -> date:
    name = path.name
    if name.endswith(".jsonl.gz"):
        day_text = name.removesuffix(".jsonl.gz")
    elif name.endswith(".jsonl"):
        day_text = name.removesuffix(".jsonl")
    else:
        raise ValueError("epoch_audit_invalid_archive_name")
    return date.fromisoformat(day_text)


def _recorded_option_tokens(snapshot: Mapping[str, Any]) -> dict[str, int]:
    """Use captured NFO catalog identity; never infer an option token."""
    tokens: dict[str, int] = {}
    conflicted: set[str] = set()
    for row in snapshot.get("instruments") or []:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("exchange") or "").upper() != "NFO":
            continue
        symbol = normalize_symbol(f"NFO:{row.get('tradingsymbol') or ''}")
        token = recorded_catalog_positive_int(row.get("instrument_token"))
        if not symbol.endswith(("CE", "PE")) or token is None:
            continue
        if symbol in tokens and tokens[symbol] != token:
            conflicted.add(symbol)
        tokens[symbol] = token
    for symbol in conflicted:
        tokens.pop(symbol, None)
    return tokens


def _selected_snapshot_token(
    symbol: str, snapshot: Mapping[str, Any], catalog: Mapping[str, int]
) -> int | None:
    token = catalog.get(symbol)
    if token is None:
        return None
    mapping = (snapshot.get("basket") or {}).get("token_by_symbol")
    if mapping is not None:
        if not isinstance(mapping, Mapping):
            return None
        if type(mapping.get(symbol)) is not int or mapping.get(symbol) != token:
            return None
    return token


def _recorded_full_book_quote(
    tick: Mapping[str, Any], expected_token: int | None
) -> tuple[str, tuple[float, float] | None]:
    """Approve only exact-token, two-sided five-level original WS FULL books."""
    if not recorded_ws_full_source(tick):
        return "non_full_ws_source", None
    if tick.get("depth_available") is not True:
        return "depth_unavailable", None
    if tick.get("tradable_quote") is not True:
        return "quote_not_tradable", None
    if expected_token is None:
        return "selected_catalog_token_unverified", None
    if type(tick.get("instrument_token")) is not int:
        return "tick_instrument_token_missing", None
    if tick["instrument_token"] != expected_token:
        return "tick_instrument_token_mismatch", None
    depth = tick.get("depth")
    if not isinstance(depth, Mapping):
        return "five_level_depth_missing", None
    books: list[list[float]] = []
    for side in ("buy", "sell"):
        levels = depth.get(side)
        if not isinstance(levels, list) or len(levels) < 5:
            return "five_level_depth_missing", None
        prices = []
        for level in levels[:5]:
            if not isinstance(level, Mapping):
                return "five_level_depth_invalid", None
            price, quantity = level.get("price"), level.get("quantity")
            if (
                type(price) not in (float, int)
                or not math.isfinite(price)
                or price <= 0
                or type(quantity) is not int
                or quantity <= 0
            ):
                return "five_level_depth_invalid", None
            prices.append(float(price))
        books.append(prices)
    bid_levels, ask_levels = books
    if (
        bid_levels[0] >= ask_levels[0]
        or any(a >= b for a, b in zip(bid_levels[1:], bid_levels[:-1]))
        or any(a <= b for a, b in zip(ask_levels[1:], ask_levels[:-1]))
    ):
        return "five_level_order_invalid", None
    top_bid, top_ask = tick.get("bid"), tick.get("ask")
    if (
        type(top_bid) not in (int, float)
        or type(top_ask) not in (int, float)
        or not math.isfinite(top_bid)
        or not math.isfinite(top_ask)
        or not math.isclose(top_bid, bid_levels[0], abs_tol=1e-6)
        or not math.isclose(top_ask, ask_levels[0], abs_tol=1e-6)
    ):
        return "top_of_book_depth_conflict", None
    return "recorded_full_book_token_verified", (bid_levels[0], ask_levels[0])


def _epoch_context(path: Path, run_id: str) -> dict[str, Any]:
    """Take all evidence from existing validated original epoch and sidecar."""
    event_count, first, snapshots = validate_replay_epochs(path)
    fidelity = audit_session(path)
    if fidelity.get("archive_integrity_verified") is not True:
        raise ValueError("epoch_audit_fidelity_not_verified")
    first_ts: float | None = None
    last_ts: float | None = None
    selections: list[tuple[float, str, str, int]] = []
    catalog = _recorded_option_tokens(first)
    catalog_rows = [
        row for row in first.get("instruments") or [] if isinstance(row, Mapping)
    ]
    catalog_csv_token_rows = sum(
        isinstance(row.get("instrument_token"), str)
        and recorded_catalog_positive_int(row["instrument_token"]) is not None
        for row in catalog_rows
    )
    full_book_quotes: dict[tuple[int, str], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    market_first_snapshots = []
    verified_future_snapshots = 0
    market_first_futures_ticks: dict[
        tuple[str, datetime], list[tuple[float, float, int] | None]
    ] = defaultdict(list)
    market_first_lots = captured_lots(first, catalog)
    market_first_full_lot_quotes: dict[
        tuple[int, str], list[tuple[float, float, float]]
    ] = defaultdict(list)
    neighbors = captured_otm_neighbors(first, catalog, market_first_lots)
    strike_scopes: list[
        tuple[float, int, int, dict[str, tuple[str, str, int, int, int, int]]]
    ] = []
    strike_full_lot_quotes: dict[tuple[int, str], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    strike_scope_id = -1
    active_neighbors: dict[str, tuple[str, str, int, int, int, int]] = {}
    full_book_reasons: Counter[str] = Counter()
    selected_full_book_ticks = 0
    unselected_option_ticks = 0
    phase_id = -1
    phase_key: tuple[str, str, str, int | None, int | None] | None = None
    active: dict[str, int | str | None] = {}
    for event in iter_session(path):
        instant = datetime.fromisoformat(event["available_at"])
        timestamp = instant.timestamp()
        if instant.astimezone(_IST).date() != _day_from_filename(path):
            raise ValueError("epoch_audit_cross_session_event")
        if first_ts is None:
            first_ts = timestamp
        last_ts = timestamp
        if event["kind"] == "snapshot":
            chosen = _selected(event["payload"])
            if not chosen:
                raise ValueError("epoch_audit_selected_contracts_unproven")
            selection = tuple(
                normalize_symbol(chosen[side]) for side in ("CE", "PE", "FUT")
            )
            ce_token = _selected_snapshot_token(selection[0], event["payload"], catalog)
            pe_token = _selected_snapshot_token(selection[1], event["payload"], catalog)
            selection_identity = (*selection, ce_token, pe_token)
            # The same CE/PE symbols can temporarily lose token provenance.
            # A later restoration must never bridge quotes across that gap.
            if selection_identity != phase_key:
                phase_id += 1
                phase_key = selection_identity
            selections.append((timestamp, selection[0], selection[1], phase_id))
            # A nearby alternative must be subscribed in the original basket,
            # not merely listed in an instrument dump. Any mapping/generation
            # change starts a separate comparison scope.
            basket = event["payload"].get("basket") or {}
            generation_map = event["payload"].get("subscription_generations")
            option_symbols = basket.get("option_symbols")
            option_mapping = basket.get("token_by_symbol")
            current_neighbors: dict[str, tuple[str, str, int, int, int, int]] = {}
            if (
                isinstance(option_symbols, list)
                and isinstance(generation_map, Mapping)
                and isinstance(option_mapping, Mapping)
            ):
                for side, selected, selected_token in (
                    ("CE", selection[0], ce_token),
                    ("PE", selection[1], pe_token),
                ):
                    neighbor = neighbors.get(selected)
                    if (
                        selected_token is None
                        or neighbor is None
                        or neighbor not in option_symbols
                    ):
                        continue
                    token = catalog[neighbor]
                    generation = generation_map.get(neighbor)
                    selected_generation = generation_map.get(selected)
                    if (
                        isinstance(selected_generation, list)
                        and len(selected_generation) == 2
                        and type(selected_generation[0]) is int
                        and selected_generation[0] == selected_token
                        and type(selected_generation[1]) is int
                        and selected_generation[1] >= 0
                        and type(option_mapping.get(neighbor)) is int
                        and option_mapping[neighbor] == token
                        and isinstance(generation, list)
                        and len(generation) == 2
                        and type(generation[0]) is int
                        and generation[0] == token
                        and type(generation[1]) is int
                        and generation[1] >= 0
                    ):
                        current_neighbors[side] = (
                            selected,
                            neighbor,
                            token,
                            generation[1],
                            selected_token,
                            selected_generation[1],
                        )
            if (
                not strike_scopes
                or strike_scopes[-1][1] != phase_id
                or active_neighbors != current_neighbors
            ):
                strike_scope_id += 1
            active_neighbors = current_neighbors
            strike_scopes.append(
                (timestamp, phase_id, strike_scope_id, current_neighbors)
            )

            # Independent history is bound to the selected futures contract
            # in the same immutable original instrument catalog.
            future_tokens = {
                token
                for row in first.get("instruments") or []
                if isinstance(row, Mapping)
                and normalize_symbol(
                    f"{row.get('exchange')}:{row.get('tradingsymbol')}"
                )
                == selection[2]
                and (
                    token := recorded_catalog_positive_int(row.get("instrument_token"))
                )
                is not None
            }
            mapping = (event["payload"].get("basket") or {}).get("token_by_symbol")
            future_verified = (
                len(future_tokens) == 1
                and isinstance(mapping, Mapping)
                and type(mapping.get(selection[2])) is int
                and mapping.get(selection[2]) in future_tokens
            )
            verified_future_snapshots += int(future_verified)
            market_first_snapshots.append(
                (
                    timestamp,
                    selection[2],
                    (
                        completed_history(event["payload"], selection[2], timestamp)
                        if future_verified
                        else []
                    ),
                    completed_history(
                        event["payload"], normalize_symbol(chosen["SPOT"]), timestamp
                    ),
                )
            )
            future_token = next(iter(future_tokens)) if future_verified else None
            if active and (
                active.get("FUT") != selection[2]
                or active.get("FUT_token") != future_token
            ):
                minute = instant.astimezone(_IST).replace(second=0, microsecond=0)
                previous_future = str(active["FUT"])
                market_first_futures_ticks[(previous_future, minute)].append(None)
                market_first_futures_ticks[(selection[2], minute)].append(None)
            active = {
                "phase": phase_id,
                "CE": selection[0],
                "PE": selection[1],
                "CE_token": ce_token,
                "PE_token": pe_token,
                "FUT": selection[2],
                "FUT_token": future_token,
            }
        elif event["kind"] == "tick" and active:
            tick = event["payload"]
            symbol = normalize_symbol(str(tick.get("symbol") or ""))
            if symbol == active["FUT"]:
                if str(tick.get("source") or "").lower() in {"ws", "ws_full"}:
                    minute = instant.astimezone(_IST).replace(second=0, microsecond=0)
                    token = active["FUT_token"]
                    market_first_futures_ticks[(symbol, minute)].append(
                        observed_futures_tick(
                            tick, timestamp, token if type(token) is int else None
                        )
                    )
                continue
            if not symbol.startswith("NFO:") or not symbol.endswith(("CE", "PE")):
                continue
            side = symbol[-2:]
            if symbol != active[side]:
                unselected_option_ticks += 1
                neighbor = active_neighbors.get(side)
                if neighbor is not None and symbol == neighbor[1]:
                    generation = tick.get("_mdm_subscription_generation")
                    _, book = _recorded_full_book_quote(tick, neighbor[2])
                    lot = market_first_lots.get(symbol)
                    if (
                        book is not None
                        and lot is not None
                        and (
                            generation is None
                            or (type(generation) is int and generation == neighbor[3])
                        )
                        and source_quote_fresh(tick, timestamp)
                        and tick["depth"]["buy"][0]["quantity"] >= lot
                        and tick["depth"]["sell"][0]["quantity"] >= lot
                    ):
                        strike_full_lot_quotes[(strike_scope_id, symbol)].append(
                            (timestamp, *book)
                        )
                continue
            selected_full_book_ticks += 1
            reason, book = _recorded_full_book_quote(tick, active[f"{side}_token"])
            full_book_reasons[reason] += 1
            if book is not None:
                full_book_quotes[(phase_id, symbol)].append((timestamp, *book))
                lot = market_first_lots.get(symbol)
                if (
                    lot is not None
                    and source_quote_fresh(tick, timestamp)
                    and tick["depth"]["buy"][0]["quantity"] >= lot
                    and tick["depth"]["sell"][0]["quantity"] >= lot
                ):
                    market_first_full_lot_quotes[(phase_id, symbol)].append(
                        (timestamp, *book)
                    )
                    neighbor = active_neighbors.get(side)
                    generation = tick.get("_mdm_subscription_generation")
                    if neighbor is not None and (
                        generation is None
                        or type(generation) is int
                        and generation == neighbor[5]
                    ):
                        strike_full_lot_quotes[(strike_scope_id, symbol)].append(
                            (timestamp, *book)
                        )
    if first_ts is None or last_ts is None or not selections:
        raise ValueError("epoch_audit_empty_epoch")
    if sum(full_book_reasons.values()) != selected_full_book_ticks:
        raise ValueError("epoch_audit_full_book_denominator_mismatch")
    quotes, quote_sha, quote_count = load_archive_quotes(path)
    return {
        "run_id": run_id,
        "start": first_ts,
        "end": last_ts,
        "event_count": event_count,
        "snapshot_count": snapshots,
        "archive_sha256": quote_sha,
        "quote_count": quote_count,
        "fidelity": fidelity,
        "selections": selections,
        "quotes": quotes,
        "full_book_quotes": dict(full_book_quotes),
        "market_first_snapshots": market_first_snapshots,
        "market_first_verified_future_snapshots": verified_future_snapshots,
        "market_first_catalog_rows": len(catalog_rows),
        "market_first_catalog_csv_token_rows": catalog_csv_token_rows,
        "market_first_futures_ticks": dict(market_first_futures_ticks),
        "market_first_lots": market_first_lots,
        "strike_scopes": strike_scopes,
        "strike_full_lot_quotes": dict(strike_full_lot_quotes),
        "market_first_full_lot_quotes": dict(market_first_full_lot_quotes),
        "selected_option_full_book_candidate_ticks": selected_full_book_ticks,
        "unselected_option_tick_count": unselected_option_ticks,
        "full_book_tick_reasons": dict(sorted(full_book_reasons.items())),
        "full_book_token_verified_ticks": full_book_reasons[
            "recorded_full_book_token_verified"
        ],
        "captured_revision": first.get("code_revision"),
    }


def _exact_selected(
    context: Mapping[str, Any],
    *,
    symbol: str,
    side: str,
    at: float,
    horizon: int,
) -> str | None:
    """Require matching original selection at decision and through exit horizon."""
    if side not in {"CE", "PE"}:
        return "unsupported_option_side"
    selections = context["selections"]
    active: tuple[float, str, str, int] | None = None
    for snapshot in selections:
        if snapshot[0] <= at:
            active = snapshot
        else:
            break
    if active is None:
        return "selected_contract_before_first_snapshot_unknown"
    selected = active[1] if side == "CE" else active[2]
    if selected != symbol:
        return "contract_not_selected_at_decision"
    for snapshot in selections:
        if at < snapshot[0] <= at + horizon:
            current = snapshot[1] if side == "CE" else snapshot[2]
            if current != symbol:
                return "selected_contract_rotated_during_horizon"
    return None


def _epoch_for_decision(
    contexts: list[dict[str, Any]], timestamp: float
) -> dict[str, Any] | None:
    matches = [c for c in contexts if c["start"] <= timestamp <= c["end"]]
    if len(matches) > 1:
        raise ValueError("epoch_audit_ambiguous_epoch_timestamp")
    return matches[0] if matches else None


def _label(opportunity: Any, context: dict[str, Any], horizon: int) -> dict[str, Any]:
    ts = float(opportunity.decision_ts)
    symbol = normalize_symbol(str(opportunity.symbol))
    entry: dict[str, Any] = {
        "run_id": context["run_id"],
        "opportunity_id": opportunity.opportunity_id,
        "strategy": opportunity.strategy,
        "approved": bool(opportunity.approved),
        "reason": opportunity.final_reason,
        "symbol": symbol,
        "decision_timestamp": ts,
        "horizon_seconds": horizon,
        "status": "unavailable",
        "markout": None,
        "cost_scenarios": None,
        "cost_quantity_provenance": None,
        "strict_full_depth_markout": None,
        "strict_full_depth_status": "not_attempted",
        "independent_setup": True,
    }
    if not symbol.startswith("NFO:") or not symbol.endswith(("CE", "PE")):
        entry["status"] = "missing_exact_option_contract"
        return entry
    recorded = {normalize_symbol(x) for x in opportunity.observed_symbols}
    if recorded != {symbol}:
        entry["status"] = "contract_rotation_or_missing_identity"
        return entry
    if ts + horizon > context["end"]:
        entry["status"] = "horizon_crosses_epoch_end"
        return entry
    selection_failure = _exact_selected(
        context, symbol=symbol, side=symbol[-2:], at=ts, horizon=horizon
    )
    if selection_failure:
        entry["status"] = selection_failure
        return entry
    latest_selection = next(
        (s for s in reversed(context["selections"]) if s[0] <= ts),
        None,
    )
    if latest_selection is not None:
        identity_changes_within_horizon = any(
            ts < selection[0] <= ts + horizon and selection[3] != latest_selection[3]
            for selection in context["selections"]
        )
        if identity_changes_within_horizon:
            entry["strict_full_depth_status"] = (
                "selected_quote_identity_phase_changed_during_horizon"
            )
        else:
            strict_quotes = context["full_book_quotes"].get(
                (latest_selection[3], symbol), ()
            )
            if strict_quotes:
                strict_markout, strict_status = observed_markout(
                    strict_quotes, decision_ts=ts, horizon_s=horizon
                )
                entry["strict_full_depth_markout"] = strict_markout
                entry["strict_full_depth_status"] = strict_status
            else:
                entry["strict_full_depth_status"] = (
                    "no_token_verified_full_depth_quotes"
                )
    quotes = context["quotes"].get(symbol, ())
    timestamps = [row[0] for row in quotes]
    markout, status = observed_markout(
        quotes, decision_ts=ts, horizon_s=horizon, timestamps=timestamps
    )
    entry["status"] = status
    entry["markout"] = markout
    if markout is None:
        return entry
    if not _quote_path_dense(timestamps, decision_ts=ts, horizon_s=horizon):
        entry["cost_label_status"] = "sparse_or_gapped_quote_path"
        return entry
    lot = opportunity.research_context.get("lot_size")
    verified_lot = type(lot) is int and 0 < lot < 10000
    quantity = lot if verified_lot else _DEFAULT_LOT
    entry["cost_scenarios"] = {
        str(int(bps)): _cost_model(
            markout, quantity=quantity, adverse_slippage_bps=bps
        )["terminal"]
        for bps in _STRESS_BPS
    }
    entry["cost_label_status"] = "modeled_not_broker_fill"
    entry["cost_quantity_provenance"] = (
        "recorded_decision_lot_size" if verified_lot else "unverified_default_lot"
    )
    return entry


def _candidate_inclusion_funnel(
    rows: list[dict[str, Any]], opportunities: Any
) -> dict[str, Any]:
    """Account for journal decisions excluded before unique-setup attribution."""
    excluded: Counter[str] = Counter()
    eligible = 0
    for row in rows:
        if row.get("event_name") not in {"candidate.approved", "candidate.blocked"}:
            excluded["not_candidate_decision_event"] += 1
            continue
        context = _research_context(row)
        setup_id = str(
            context.get("setup_id") or context.get("setup_structure_id") or ""
        ).strip()
        if not setup_id:
            excluded["missing_owned_setup_id"] += 1
            continue
        if not str(context.get("strategy") or "").strip():
            excluded["missing_owned_strategy"] += 1
            continue
        side = (
            str(
                context.get("contract_side")
                or context.get("trade_side")
                or row.get("direction")
                or ""
            )
            .strip()
            .upper()
        )
        if side not in {"CE", "PE"}:
            excluded["invalid_option_side"] += 1
            continue
        eligible += 1

    included = sum(int(item.decision_count) for item in opportunities)
    if included != eligible or included + sum(excluded.values()) != len(rows):
        raise ValueError("epoch_audit_canonical_candidate_count_conflict")
    return {
        "source_decision_rows": len(rows),
        "canonicalized_decision_rows": included,
        "excluded_before_canonicalization": sum(excluded.values()),
        "exclusion_reasons": dict(sorted(excluded.items())),
        "independent_setup_count": len(opportunities),
        "repeated_decisions_collapsed": included - len(opportunities),
    }


def _report_grouped(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["strategy"], row["horizon_seconds"])].append(row)
    report = []
    for (strategy, horizon), observed in sorted(groups.items()):
        statuses = Counter(row["status"] for row in observed)
        quote_valid = sum(row["markout"] is not None for row in observed)
        cost_valid = sum(row["cost_scenarios"] is not None for row in observed)
        strict_valid = sum(
            row.get("strict_full_depth_markout") is not None for row in observed
        )
        strict_statuses = Counter(
            row.get("strict_full_depth_status", "not_attempted") for row in observed
        )
        report.append(
            {
                "strategy": strategy,
                "horizon_seconds": horizon,
                "independent_setup_outcomes": len(observed),
                "quote_valid": quote_valid,
                "quote_missing": len(observed) - quote_valid,
                "strict_full_depth_valid": strict_valid,
                "strict_full_depth_missing": len(observed) - strict_valid,
                "strict_full_depth_status_counts": dict(
                    sorted(strict_statuses.items())
                ),
                "cost_modelled": cost_valid,
                "cost_unavailable": len(observed) - cost_valid,
                "status_counts": dict(sorted(statuses.items())),
                "complete_trade_outcome_count": 0,
                "comparison_eligible": False,
            }
        )
    return report


def audit_quote_anchors(
    contexts: list[dict[str, Any]], day: date, anchors: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Price fixed observed clocks without hindsight selection or broker orders."""
    rows: list[dict[str, Any]] = []
    for anchor in normalize_quote_anchors(anchors):
        at = (
            datetime.fromisoformat(f"{day.isoformat()}T{anchor['time']}")
            .replace(tzinfo=_IST)
            .timestamp()
        )
        side = anchor["side"]
        context = _epoch_for_decision(contexts, at)
        row: dict[str, Any] = {**anchor, "status": "valid_epoch_unavailable"}
        if context is not None:
            row.update(status="epoch_observed", epoch_index=context["epoch_index"])
            selection = next(
                (s for s in reversed(context["selections"]) if s[0] <= at), None
            )
            if selection is not None:
                row["symbol"] = selection[1 if side == "CE" else 2]
            row["horizons"] = {}
            for seconds in (60, 180, 300, 600):
                outcome = _quote_outcome(context, side, at, horizon_seconds=seconds)
                mark = outcome.get("markout")
                result: dict[str, Any] = {"status": outcome["quote_status"]}
                if mark is not None:
                    result.update(
                        entry_ask=mark["entry_ask"],
                        terminal_bid=mark["terminal_bid"],
                        mfe_pct=mark["mfe_markout_pct"],
                        mae_pct=mark["mae_markout_pct"],
                        entry_age_s=mark["entry_quote_age_seconds"],
                        terminal_age_s=mark["terminal_quote_age_seconds"],
                        forward_quotes=mark["forward_quote_count"],
                        lot=outcome["lot"],
                        net_25bps=outcome["costs"]["25"]["net_rupees"],
                        net_50bps=outcome["costs"]["50"]["net_rupees"],
                    )
                row["horizons"][str(seconds)] = result
            row["strike_pair_5m"] = _strike_pair(context, side, at)
        rows.append(row)
    return rows


def audit_original_session(
    session: Path,
    trade_db: Path,
    *,
    expected_uncompressed_sha256: str | None = None,
    allow_partial_epochs: bool = False,
    quote_anchors: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Strict or explicitly partial pinned research; preserve every source file."""
    if os.getenv("EXECUTION_MODE", "").strip().upper() != "SHADOW":
        raise ValueError("epoch_audit_requires_shadow")
    if not session.is_file():
        raise ValueError("epoch_audit_original_tape_missing")
    if not trade_db.is_file():
        raise ValueError("epoch_audit_canonical_trade_db_missing")
    if allow_partial_epochs and not expected_uncompressed_sha256:
        raise ValueError("epoch_audit_partial_requires_source_sha256")
    if quote_anchors is not None:
        if not expected_uncompressed_sha256:
            raise ValueError("quote_anchor_audit_requires_source_sha256")
        quote_anchors = normalize_quote_anchors(quote_anchors)
    day = _day_from_filename(session)
    physical_sha = archive_fingerprint(session)
    semantic_sha = _semantic_sha256(session)
    if expected_uncompressed_sha256 and semantic_sha != expected_uncompressed_sha256:
        raise ValueError("epoch_audit_pinned_uncompressed_sha256_mismatch")
    raw_decisions = load_candidate_decision_rows(trade_db)
    day_decisions = _session_decision_rows(raw_decisions, day)
    with tempfile.TemporaryDirectory(prefix="nifty-epoch-audit-") as work:
        unavailable: dict[str, dict[str, str | float]] = {}
        epochs = partition_replay_runs(
            session,
            Path(work) / "epochs",
            unavailable=unavailable if allow_partial_epochs else None,
        )
        contexts = [_epoch_context(path, run_id) for run_id, path in epochs]
        unavailable_epochs = [
            {"run_id": run_id, **meta} for run_id, meta in unavailable.items()
        ]
        original_epoch_count = len(contexts) + len(unavailable_epochs)
        excluded_indexes = {int(meta["epoch_index"]) for meta in unavailable_epochs}
        available_indexes = [
            index
            for index in range(1, original_epoch_count + 1)
            if index not in excluded_indexes
        ]
        for context, index in zip(contexts, available_indexes, strict=True):
            context["epoch_index"] = index
        if not contexts:
            raise ValueError("epoch_audit_no_valid_epochs")
        spans = sorted(
            [(c["start"], c["end"]) for c in contexts]
            + [
                (float(meta["first_observed_ts"]), float(meta["last_observed_ts"]))
                for meta in unavailable_epochs
            ]
        )
        if any(spans[i][1] >= spans[i + 1][0] for i in range(len(spans) - 1)):
            raise ValueError("epoch_audit_overlapping_epoch_windows")
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        unassigned: Counter[str] = Counter()
        for row in day_decisions:
            try:
                raw = row["timestamp"]
                if raw is None or isinstance(raw, bool):
                    raise ValueError("invalid_timestamp")
                timestamp = float(raw)
                if not math.isfinite(timestamp):
                    raise ValueError("invalid_timestamp")
                epoch = _epoch_for_decision(contexts, timestamp)
            except (ValueError, TypeError, KeyError, OverflowError):
                unassigned["invalid_decision_timestamp"] += 1
                continue
            if epoch is None:
                reason = (
                    "decision_in_unavailable_recording_epoch"
                    if any(
                        float(meta["first_observed_ts"])
                        <= timestamp
                        <= float(meta["last_observed_ts"])
                        for meta in unavailable_epochs
                    )
                    else "decision_outside_valid_recording_epochs"
                )
                unassigned[reason] += 1
            else:
                grouped[epoch["run_id"]].append(row)
        outcomes: list[dict[str, Any]] = []
        epoch_meta: list[dict[str, Any]] = []
        setup_total = 0
        for c in contexts:
            decisions = grouped[c["run_id"]]
            opportunities = canonicalize_setup_opportunities(decisions)
            funnel = _candidate_inclusion_funnel(decisions, opportunities)
            setup_total += len(opportunities)
            for opportunity in opportunities:
                if not c["fidelity"].get("observed_selected_context_available"):
                    for horizon in _HORIZONS:
                        outcomes.append(
                            {
                                "run_id": c["run_id"],
                                "opportunity_id": opportunity.opportunity_id,
                                "strategy": opportunity.strategy,
                                "approved": bool(opportunity.approved),
                                "reason": opportunity.final_reason,
                                "symbol": normalize_symbol(opportunity.symbol),
                                "decision_timestamp": opportunity.decision_ts,
                                "horizon_seconds": horizon,
                                "status": "epoch_selected_quote_context_incomplete",
                                "markout": None,
                                "cost_scenarios": None,
                                "strict_full_depth_markout": None,
                                "strict_full_depth_status": (
                                    "epoch_selected_quote_context_incomplete"
                                ),
                                "independent_setup": True,
                            }
                        )
                else:
                    outcomes.extend(
                        _label(opportunity, c, horizon) for horizon in _HORIZONS
                    )
            epoch_meta.append(
                {
                    "run_id": c["run_id"],
                    "epoch_index": c["epoch_index"],
                    "first_observed_ts": c["start"],
                    "last_observed_ts": c["end"],
                    "start_ist": datetime.fromtimestamp(c["start"], _IST).isoformat(),
                    "end_ist": datetime.fromtimestamp(c["end"], _IST).isoformat(),
                    "event_count": c["event_count"],
                    "snapshot_count": c["snapshot_count"],
                    "quote_count": c["quote_count"],
                    "selected_option_full_book_candidate_ticks": c[
                        "selected_option_full_book_candidate_ticks"
                    ],
                    "full_book_token_verified_ticks": c[
                        "full_book_token_verified_ticks"
                    ],
                    "full_book_tick_reasons": c["full_book_tick_reasons"],
                    "unselected_option_tick_count": c["unselected_option_tick_count"],
                    "archive_sha256": c["archive_sha256"],
                    "captured_revision": c["captured_revision"],
                    "basket_segments": c["fidelity"]["basket_segments"],
                    "verified_basket_segments": c["fidelity"][
                        "basket_segments_with_quote_context"
                    ],
                    "writer_integrity_verified": True,
                    "selected_quote_context_available": c["fidelity"][
                        "observed_selected_context_available"
                    ],
                    "canonical_decision_rows": len(decisions),
                    "canonical_inclusion_funnel": funnel,
                    "selected_quote_context_missing_by_requirement": c["fidelity"][
                        "basket_segments_missing_by_requirement"
                    ],
                    "independent_setups": len(opportunities),
                    "market_first": analyze_market_first(c, opportunities),
                }
            )
        anchored = (
            audit_quote_anchors(contexts, day, quote_anchors)
            if quote_anchors is not None
            else None
        )
    if archive_fingerprint(session) != physical_sha:
        raise ValueError("epoch_audit_source_mutated_during_research")
    counts = Counter(
        row["strategy"] for row in outcomes if row["horizon_seconds"] == 900
    )
    assigned = sum(
        item["canonical_inclusion_funnel"]["source_decision_rows"]
        for item in epoch_meta
    )
    if assigned + sum(unassigned.values()) != len(day_decisions):
        raise ValueError("epoch_audit_session_decision_denominator_conflict")
    return {
        "scope": "original_captured_epochs_exact_contract_observational_markout",
        "session_date_ist": day.isoformat(),
        "status": (
            "analysed_partial_research_only"
            if unavailable_epochs
            else "analysed_research_only"
        ),
        "source_bytes_sha256": physical_sha,
        "source_uncompressed_sha256": semantic_sha,
        "source_hash_pinned": expected_uncompressed_sha256 is not None,
        "original_writer_integrity_verified": True,
        "original_epoch_count": original_epoch_count,
        "analysed_epoch_count": len(epoch_meta),
        "unavailable_epochs": unavailable_epochs,
        "epochs": epoch_meta,
        "journal_total_decision_rows": len(raw_decisions),
        "journal_same_day_decision_rows": len(day_decisions),
        "journal_out_of_day_decision_rows": len(raw_decisions) - len(day_decisions),
        "journal_unassigned_same_day_decision_rows": dict(unassigned),
        "journal_assigned_same_epoch_decision_rows": sum(
            item["canonical_inclusion_funnel"]["source_decision_rows"]
            for item in epoch_meta
        ),
        "journal_excluded_before_canonicalization": sum(
            item["canonical_inclusion_funnel"]["excluded_before_canonicalization"]
            for item in epoch_meta
        ),
        "journal_canonicalized_decision_rows": sum(
            item["canonical_inclusion_funnel"]["canonicalized_decision_rows"]
            for item in epoch_meta
        ),
        "independent_same_epoch_setups": setup_total,
        "independent_setup_counts_by_strategy": dict(sorted(counts.items())),
        "grouped_outcomes": _report_grouped(outcomes),
        **({"quote_anchor_audit": anchored} if anchored is not None else {}),
        "outcomes": outcomes,
        "comparison": {
            "status": "BLOCKED_NO_MATCHED_FAILED_BREAKOUT_TRADE_EVIDENCE",
            "reason": (
                "VWAP/ORB/SMC canonical setup decisions and observed quote "
                "markouts cannot be compared causally with an unregistered "
                "failed-breakout hypothesis. Align underlying events and "
                "obtain executable quotes, fees, stops and fill evidence."
            ),
            "profitability_inference_allowed": False,
        },
        "live_equivalent": False,
        "promotion_eligible": False,
        "actual_broker_fills_verified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--trade-db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-uncompressed-sha256")
    parser.add_argument("--allow-partial-epochs", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite any previous report")
    result = audit_original_session(
        args.session,
        args.trade_db,
        expected_uncompressed_sha256=args.expected_uncompressed_sha256,
        allow_partial_epochs=args.allow_partial_epochs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
