"""Read-only quote markouts from independently verified prequeue WS receipts.

Safety: only writer-verified normalized snapshot identities and upstream-invalid epoch
bounds are used; no normalized price path, runtime reconstruction or strategy
decisions. Raw receipt timestamps and exact catalog/selection/token/generation
scope govern hypothetical full-lot quotes. Both source files remain immutable.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from scripts.reporting.market_first_epoch import captured_lots
from scripts.validate_epoch_structural_markouts import (
    _day_from_filename,
    _recorded_full_book_quote,
    _recorded_option_tokens,
    _selected_snapshot_token,
    _semantic_sha256,
    audit_quote_anchors,
)

from nifty_scalper_bot.backtesting.replay_fidelity import _selected
from nifty_scalper_bot.ops.research_jobs import normalize_quote_anchors
from nifty_scalper_bot.storage.replay_archive import (
    archive_fingerprint,
    iter_session,
    verify_raw_ingress_session,
)
from nifty_scalper_bot.utils.symbols import normalize_symbol

_IST = ZoneInfo("Asia/Kolkata")


def _file_identity(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def _time_stamp(value: Any) -> float | None:
    try:
        stamp = datetime.fromisoformat(str(value))
        return stamp.timestamp() if stamp.tzinfo is not None else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _raw_book(
    wire: Mapping[str, Any], token: int, lot: int, at: float
) -> tuple[float, float] | None:
    """Use an actual raw FULL packet, not a normalized provenance claim."""
    exchange = _time_stamp(wire.get("exchange_timestamp"))
    depth = wire.get("depth")
    if (
        wire.get("mode") != "full"
        or wire.get("source_timestamp_valid") is False
        or exchange is None
        or not 0 <= at - exchange <= 3
        or not isinstance(depth, Mapping)
    ):
        return None
    buy, sell = depth.get("buy"), depth.get("sell")
    if not (
        isinstance(buy, list)
        and buy
        and isinstance(buy[0], Mapping)
        and isinstance(sell, list)
        and sell
        and isinstance(sell[0], Mapping)
    ):
        return None
    # Some raw producers also carry explicit BBO. Do not select depth
    # over a contradictory scalar from that same packet.
    for keys, top in ((("bid", "best_bid"), buy[0]), (("ask", "best_ask"), sell[0])):
        for key in keys:
            if key in wire and wire[key] is not None and wire[key] != top.get("price"):
                return None
    # Reuse the existing strict five-level book validator; these scalar
    # flags describe the raw packet's independently verified depth only.
    _, book = _recorded_full_book_quote(
        {
            "source": "ws_full",
            "instrument_token": token,
            "depth_available": True,
            "tradable_quote": True,
            "depth": depth,
            "bid": buy[0].get("price"),
            "ask": sell[0].get("price"),
        },
        token,
    )
    if book is None or min(buy[0]["quantity"], sell[0]["quantity"]) < lot:
        return None
    return book


def _inventory(normalized: Path) -> tuple[list[dict[str, Any]], int]:
    """Exhaust the writer integrity check before using any recorded selections."""
    runs: dict[str, dict[str, Any]] = {}
    issues: dict[str, str] = {}
    day = _day_from_filename(normalized)
    for event in iter_session(normalized, upstream_issues=issues):
        instant = datetime.fromisoformat(event["available_at"])
        if instant.astimezone(_IST).date() != day:
            raise ValueError("raw_gap_cross_session_event")
        at = instant.timestamp()
        run = event["run_id"]
        if not isinstance(run, str) or re.fullmatch(r"[a-f0-9]{32}", run) is None:
            raise ValueError("raw_gap_invalid_normalized_run")
        context = runs.setdefault(
            run,
            {
                "run_id": run,
                "start": at,
                "end": at,
                "selections": [],
                "identities": {},
                "market_first_lots": {},
                "last_phase": None,
                "phase": -1,
                "catalog": None,
            },
        )
        context["end"] = at
        if event["kind"] != "snapshot":
            continue
        snapshot = event["payload"]
        chosen = _selected(snapshot)
        if context["catalog"] is None:
            context["catalog"] = _recorded_option_tokens(snapshot)
            context["market_first_lots"] = captured_lots(snapshot, context["catalog"])
        catalog = context["catalog"]
        ce, pe = (
            normalize_symbol(chosen[side]) if chosen else "" for side in ("CE", "PE")
        )
        current: dict[str, tuple[int, int, int]] = {}
        generation_map = snapshot.get("subscription_generations")
        basket_map = (snapshot.get("basket") or {}).get("token_by_symbol")
        if (
            chosen
            and isinstance(generation_map, Mapping)
            and isinstance(basket_map, Mapping)
        ):
            latest_catalog = _recorded_option_tokens(snapshot)
            latest_lots = captured_lots(snapshot, latest_catalog)
            for symbol in (ce, pe):
                token = _selected_snapshot_token(symbol, snapshot, catalog)
                generation = generation_map.get(symbol)
                lot = context["market_first_lots"].get(symbol)
                if (
                    token is not None
                    and latest_catalog.get(symbol) == token
                    and lot is not None
                    and latest_lots.get(symbol) == lot
                    and type(basket_map.get(symbol)) is int
                    and basket_map[symbol] == token
                    and isinstance(generation, list)
                    and len(generation) == 2
                    and type(generation[0]) is int
                    and generation[0] == token
                    and type(generation[1]) is int
                    and generation[1] >= 0
                ):
                    current[symbol] = (token, generation[1], lot)
        # A missing, changed or restored subscription/selection breaks phase;
        # never backfill an earlier phase from a subsequent snapshot.
        key = (ce, pe, chosen.get("FUT"), tuple(sorted(current.items())))
        if key != context["last_phase"]:
            context["phase"] += 1
            context["last_phase"] = key
        phase = context["phase"]
        context["selections"].append((at, ce, pe, phase))
        context["identities"][phase] = current
    ordered = sorted(runs.values(), key=lambda c: c["start"])
    if any(a["end"] >= b["start"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("raw_gap_ambiguous_normalized_epochs")
    gaps = []
    for index, context in enumerate(ordered, 1):
        if issues.get(context["run_id"]) == "replay_capture_upstream_loss":
            context["epoch_index"] = index
            context["selection_times"] = [s[0] for s in context["selections"]]
            gaps.append(context)
    return gaps, len(ordered)


def audit_raw_gap_quotes(
    normalized: Path,
    raw: Path,
    *,
    expected_uncompressed_sha256: str,
    anchors: list[dict[str, str]],
) -> dict[str, Any]:
    """Recover only requested quote paths within original invalid epochs."""
    anchors = normalize_quote_anchors(anchors)
    day = _day_from_filename(normalized)
    if _day_from_filename(raw) != day:
        raise ValueError("raw_gap_session_mismatch")
    if normalized.is_symlink() or raw.is_symlink():
        raise ValueError("raw_gap_source_symlink")
    if _semantic_sha256(normalized) != expected_uncompressed_sha256:
        raise ValueError("epoch_audit_pinned_uncompressed_sha256_mismatch")
    raw_before = _file_identity(raw)
    proof = verify_raw_ingress_session(raw)
    # Seal the independently verified raw bytes before extracting prices.
    digest = proof["sha256"]
    if proof.get("verified") is not True or _file_identity(raw) != raw_before:
        raise ValueError("raw_gap_integrity_unverified")
    gaps, original_count = _inventory(normalized)
    starts = [g["start"] for g in gaps]
    raw_runs: dict[str, list[float]] = {}
    books: dict[tuple[str, int, int, str], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    conflicts: dict[tuple[str, int, int, str], float] = {}
    anchor_times = [
        datetime.fromisoformat(f"{day.isoformat()}T{a['time']}")
        .replace(tzinfo=_IST)
        .timestamp()
        for a in anchors
    ]
    # The raw archive still receives full receipt/writer validation. Store
    # only exact selected quotes near the fixed clocks (not an all-day replay).
    for event in iter_session(raw):
        instant = datetime.fromisoformat(event["available_at"])
        if instant.astimezone(_IST).date() != day:
            raise ValueError("raw_gap_cross_session_event")
        at = instant.timestamp()
        run = event["run_id"]
        if not isinstance(run, str) or re.fullmatch(r"[a-f0-9]{32}", run) is None:
            raise ValueError("raw_gap_invalid_raw_run")
        raw_runs.setdefault(run, [at, at])[1] = at
        idx = bisect_right(starts, at) - 1
        if idx < 0 or event["kind"] != "tick":
            continue
        context = gaps[idx]
        if at > context["end"] or not any(t - 3 <= at <= t + 600 for t in anchor_times):
            continue
        selection_index = bisect_right(context["selection_times"], at) - 1
        if selection_index < 0:
            continue
        _, ce, pe, phase = context["selections"][selection_index]
        receipt = event["payload"]["receipt"]
        symbol = receipt.get("symbol")
        if symbol not in (ce, pe):
            continue
        identity = context["identities"][phase].get(symbol)
        if identity is None:
            continue
        token, generation, lot = identity
        key = (run, context["epoch_index"], phase, symbol)
        if receipt.get("token") != token or receipt.get("generation") != generation:
            conflicts.setdefault(key, at)
            continue
        book = _raw_book(event["payload"]["wire"], token, lot, at)
        if book is not None:
            books[key].append((at, *book))
    if _file_identity(raw) != raw_before or archive_fingerprint(raw) != digest:
        raise ValueError("raw_gap_raw_source_changed")
    if _semantic_sha256(normalized) != expected_uncompressed_sha256:
        raise ValueError("raw_gap_normalized_source_changed")
    # Independent raw recorder runs have distinct IDs; align by observed
    # clock spans and never assume equivalence to normalized run IDs.
    raw_spans = sorted(raw_runs.items(), key=lambda pair: pair[1][0])
    if any(a[1][1] >= b[1][0] for a, b in zip(raw_spans, raw_spans[1:])):
        raise ValueError("raw_gap_ambiguous_raw_epochs")
    rows = []
    raw_run_by_anchor = []
    for anchor, at in zip(anchors, anchor_times):
        context = next((g for g in gaps if g["start"] <= at <= g["end"]), None)
        if context is None:
            rows.append({**anchor, "status": "valid_epoch_unavailable"})
            continue
        scoped = {**context, "market_first_full_lot_quotes": {}}
        raw_run = next((r for r, span in raw_spans if span[0] <= at <= span[1]), None)
        if raw_run is not None:
            scoped["end"] = min(scoped["end"], raw_runs[raw_run][1])
            pos = bisect_right(context["selection_times"], at) - 1
            if pos >= 0:
                _, ce, pe, phase = context["selections"][pos]
                symbol = ce if anchor["side"] == "CE" else pe
                key = (raw_run, context["epoch_index"], phase, symbol)
                conflict = conflicts.get(key)
                if conflict is None or conflict > at:
                    if conflict is not None:
                        scoped["end"] = min(scoped["end"], conflict - 0.000001)
                    scoped["market_first_full_lot_quotes"] = {
                        (phase, symbol): books.get(key, [])
                    }
        row = audit_quote_anchors([scoped], day, [anchor])[0]
        # A fixed raw observation is not a selected-vs-neighbor comparison.
        row.pop("strike_pair_5m", None)
        if not row.get("symbol"):
            row.pop("symbol", None)
        rows.append(row)
        raw_run_by_anchor.append({**anchor, "raw_run_id": raw_run})
    return {
        "scope": "raw_ws_receipt_markout_not_runtime_replay",
        "session_date_ist": day.isoformat(),
        "source_uncompressed_sha256": expected_uncompressed_sha256,
        "original_writer_integrity_verified": True,
        "original_epoch_count": original_count,
        "raw_ingress": {
            "status": "verified",
            "sha256": digest,
            "wire_events": proof["wire_events"],
            "recording_runs": len(proof["counts_by_run_and_contract_epoch"]),
        },
        "raw_gap_epochs": [
            {
                "epoch_index": g["epoch_index"],
                "run_id": g["run_id"],
                "first_observed_ts": g["start"],
                "last_observed_ts": g["end"],
                "writer_integrity_verified": True,
            }
            for g in gaps
        ],
        "raw_run_by_anchor": raw_run_by_anchor,
        "raw_gap_quote_anchor_audit": rows,
        "runtime_replay_completed": False,
        "actual_broker_fills_verified": False,
        "promotion_eligible": False,
    }
