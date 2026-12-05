"""Purpose: Read-only observation-quality audit for recorded market-data events.

Responsibilities: Validate archive integrity with the existing replay validators;
audit_session inspects selected CE/PE quote provenance, two-sided books and five-level
depth within each basket segment. _missing_market_minute_ranges reports exact IST
minutes without observed quote updates, without reconstructing or inventing ticks.
Observation-only inventory can span independent process runs with explicit upstream
loss labels; executable replay validation remains strict.
Ownership stays with the offline replay-audit layer.
Safety: Missing or partial depth cannot certify quote context; this audit never
recovers exchange messages, proves fills, or changes live trading decisions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from nifty_scalper_bot.backtesting.runtime_research import (
    validate_replay_epochs,
    validate_snapshot,
)
from nifty_scalper_bot.storage.replay_archive import archive_fingerprint, iter_session

IST = ZoneInfo("Asia/Kolkata")


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _depth(tick: Mapping[str, Any]) -> tuple[bool, bool]:
    depth = tick.get("depth")
    if not isinstance(depth, dict):
        return False, False
    counts = []
    first = []
    for side in ("buy", "sell"):
        levels = depth.get(side)
        if not isinstance(levels, list) or not levels:
            return False, False
        valid = [
            row
            for row in levels[:5]
            if isinstance(row, dict)
            and _number(row.get("price"))
            and type(row.get("quantity")) is int
            and row["quantity"] > 0
        ]
        if len(valid) != min(len(levels), 5):
            return False, False
        counts.append(len(valid))
        first.append(valid[0]["price"])
    top = first[0] < first[1]
    return top, top and counts == [5, 5]


def _selected(snapshot: Mapping[str, Any]) -> dict[str, str]:
    basket = snapshot.get("basket")
    if not isinstance(basket, dict):
        return {}
    ce = basket.get("selected_ce")
    pe = basket.get("selected_pe")
    future = basket.get("futures_symbol")
    if not (
        isinstance(ce, str)
        and ce
        and isinstance(pe, str)
        and pe
        and isinstance(future, str)
        and future
    ):
        return {}
    selected: dict[str, str] = {
        "CE": ce,
        "PE": pe,
        "FUT": future,
        "SPOT": "NSE:NIFTY 50",
    }
    if not all(
        selected[k].startswith("NFO:") and selected[k].endswith(k)
        for k in ("CE", "PE", "FUT")
    ):
        return {}
    return selected


def _missing_market_minute_ranges(observed: set[str]) -> list[dict[str, Any]]:
    """Lossless grouped timestamps of market minutes with no observed quote."""
    start_minute = 9 * 60 + 15
    missing = [
        offset
        for offset in range(375)
        if f"{(start_minute + offset) // 60:02d}:{(start_minute + offset) % 60:02d}"
        not in observed
    ]
    if not missing:
        return []
    groups: list[tuple[int, int]] = []
    first = previous = missing[0]
    for index in missing[1:]:
        if index != previous + 1:
            groups.append((first, previous))
            first = index
        previous = index
    groups.append((first, previous))

    def clock(offset: int) -> str:
        minute = start_minute + offset
        return f"{minute // 60:02d}:{minute % 60:02d}"

    return [
        {"start_ist": clock(a), "end_ist": clock(b), "minutes": b - a + 1}
        for a, b in groups
    ]


def audit_session(
    path: Path, *, gap_seconds: float = 120, observation_only: bool = False
) -> dict[str, Any]:
    """Audit observed coverage without treating restart epochs as continuous state."""
    if not math.isfinite(gap_seconds) or not 0 < gap_seconds <= 900:
        raise ValueError("replay_audit_invalid_gap")
    upstream_issues: dict[str, str] | None = {} if observation_only else None
    if not observation_only:
        _, first, _ = validate_replay_epochs(path)
        if not _selected(first):
            raise ValueError("replay_audit_missing_selected_contracts")
    events = snapshots = 0
    active: dict[str, str] = {}
    run_ids: set[str] = set()
    current_run: str | None = None
    symbol_minutes: dict[str, set[str]] = defaultdict(set)
    symbol_ticks: Counter[str] = Counter()
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    minutes: dict[str, set[str]] = defaultdict(set)
    # WS two-sided quote minutes are stricter than all delivered tick minutes.
    # REST, LTP-only and depth-free updates cannot establish quote coverage.
    websocket_quote_minutes: dict[str, set[str]] = defaultdict(set)
    seconds_observed: dict[str, set[str]] = defaultdict(set)
    first_market: dict[str, datetime] = {}
    last_market: dict[str, datetime] = {}
    previous: dict[str, datetime] = {}
    max_gap: dict[str, float] = defaultdict(float)
    basket_versions: set[tuple[str, str, str]] = set()
    # A snapshot can replace the selected CE/PE while preserving replay
    # configuration. Validate each recorded segment rather than treating all
    # quote coverage as if one basket were active for the entire process run.
    basket_segments: list[dict[str, Counter[str]]] = []
    current_segment: dict[str, Counter[str]] | None = None
    current_selection: tuple[str, str, str] | None = None
    unmatched = 0
    missing_symbol = 0
    session_date = (
        path.name.removesuffix(".jsonl.gz")
        if path.name.endswith(".jsonl.gz")
        else path.stem
    )
    for event in iter_session(path, upstream_issues=upstream_issues):
        events += 1
        run = str(event["run_id"])
        if run != current_run:
            if run in run_ids:
                raise ValueError("replay_audit_interleaved_runs")
            run_ids.add(run)
            current_run = run
            current_segment = None
            current_selection = None
            active = {}
            previous.clear()
        t = datetime.fromisoformat(event["available_at"]).astimezone(IST)
        if t.date().isoformat() != session_date:
            raise ValueError("replay_audit_session_date_mismatch")
        if event["kind"] == "snapshot":
            snapshots += 1
            if observation_only:
                validate_snapshot(event["payload"])
            active = _selected(event["payload"])
            if not active:
                raise ValueError("replay_audit_snapshot_basket_unidentified")
            selection = (active["CE"], active["PE"], active["FUT"])
            basket_versions.add(selection)
            # A repeated snapshot of the SAME selected basket is not a new
            # selection epoch and cannot create a synthetic zero-tick segment.
            if current_segment is None or selection != current_selection:
                current_segment = defaultdict(Counter)
                basket_segments.append(current_segment)
                previous.clear()
            current_selection = selection
            continue
        tick = event["payload"]
        symbol = tick.get("symbol")
        if not isinstance(symbol, str):
            missing_symbol += 1
            continue
        in_market = 9 * 60 + 15 <= t.hour * 60 + t.minute < 15 * 60 + 30
        if observation_only:
            symbol_ticks[symbol] += 1
            if in_market:
                symbol_minutes[symbol].add(t.strftime("%H:%M"))
        role = next((k for k, v in active.items() if v == symbol), None)
        if role is None and symbol == "NSE:NIFTY":
            role = "SPOT"
        if role is None:
            unmatched += 1
            continue
        c = counts[role]
        c["ticks"] += 1
        if current_segment is not None:
            current_segment[role]["ticks"] += 1
        if in_market:
            c["market_session_ticks"] += 1
            minutes[role].add(t.strftime("%H:%M"))
            seconds_observed[role].add(t.strftime("%H:%M:%S"))
            first_market.setdefault(role, t)
            last_market[role] = t
        if str(tick.get("source") or "").lower() in ("ws", "ws_full", "websocket"):
            c["websocket_ticks"] += 1
            if current_segment is not None:
                current_segment[role]["websocket_ticks"] += 1
        if _number(tick.get("ltp")):
            c["positive_ltp_ticks"] += 1
        top, full = _depth(tick)
        if role in {"CE", "PE"} and (
            str(tick.get("source") or "").lower() in {"ws", "ws_full", "websocket"}
        ):
            bid, ask = tick.get("bid"), tick.get("ask")
            valid_top = _number(bid) and _number(ask) and bid <= ask
            if (top or valid_top) and in_market:
                websocket_quote_minutes[role].add(t.strftime("%H:%M"))
        if top:
            c["uncrossed_two_sided_depth_ticks"] += 1
            if current_segment is not None:
                current_segment[role]["uncrossed_two_sided_depth_ticks"] += 1
        if full:
            c["five_level_depth_ticks"] += 1
            if current_segment is not None:
                current_segment[role]["five_level_depth_ticks"] += 1
        if type(tick.get("instrument_token")) is int and tick["instrument_token"] > 0:
            c["token_identified_ticks"] += 1
        prior = previous.get(role)
        if prior:
            seconds = (t - prior).total_seconds()
            max_gap[role] = max(max_gap[role], seconds)
            if seconds > gap_seconds:
                c["gaps_over_threshold"] += 1
        previous[role] = t
    roles: dict[str, dict[str, Any]] = {}
    for role in ("CE", "PE", "FUT", "SPOT"):
        c = counts[role]
        n = c["ticks"]
        roles[role] = {
            "observed_ticks": n,
            "first_market_tick_ist": (
                first_market[role].isoformat() if role in first_market else None
            ),
            "last_market_tick_ist": (
                last_market[role].isoformat() if role in last_market else None
            ),
            "distinct_seconds_with_updates": len(seconds_observed[role]),
            "total_market_session_seconds": 22500,
            "seconds_without_observed_updates": (22500 - len(seconds_observed[role])),
            "missing_market_minutes": 375 - len(minutes[role]),
            "missing_market_minute_ranges": _missing_market_minute_ranges(
                minutes[role]
            ),
            "market_session_ticks": c["market_session_ticks"],
            "observed_market_minutes": len(minutes[role]),
            "websocket_ticks": c["websocket_ticks"],
            "uncrossed_two_sided_depth_ticks": c["uncrossed_two_sided_depth_ticks"],
            "five_level_depth_ticks": c["five_level_depth_ticks"],
            "token_identified_ticks": c["token_identified_ticks"],
            "positive_ltp_ticks": c["positive_ltp_ticks"],
            "gaps_over_threshold": c["gaps_over_threshold"],
            "longest_observed_intertick_gap_seconds": max_gap[role] if n > 1 else None,
            "share_with_five_level_depth": (
                c["five_level_depth_ticks"] / n if n else None
            ),
        }
    for role in ("CE", "PE"):
        quote_minutes = websocket_quote_minutes[role]
        roles[role]["observed_ws_two_sided_quote_minutes"] = len(quote_minutes)
        roles[role]["missing_ws_two_sided_quote_minutes"] = 375 - len(quote_minutes)
        roles[role]["missing_ws_two_sided_quote_minute_ranges"] = (
            _missing_market_minute_ranges(quote_minutes)
        )
    # Rotation itself is not a data-quality defect. A snapshot creates a
    # fresh coverage obligation for the new selected contracts, even if the
    # same basket was seen previously. Incomplete segments remain blocked.
    missing_requirements: Counter[str] = Counter()
    verified_segments = 0
    for segment in basket_segments:
        segment_missing = []
        for role in ("CE", "PE", "FUT", "SPOT"):
            if segment[role]["ticks"] == 0:
                segment_missing.append(f"{role}_no_ticks")
        for role in ("CE", "PE", "FUT"):
            if segment[role]["websocket_ticks"] == 0:
                segment_missing.append(f"{role}_no_websocket_ticks")
        for role in ("CE", "PE"):
            if segment[role]["uncrossed_two_sided_depth_ticks"] == 0:
                segment_missing.append(f"{role}_no_two_sided_depth")
            if segment[role]["five_level_depth_ticks"] == 0:
                segment_missing.append(f"{role}_no_five_level_depth")
        if segment_missing:
            missing_requirements.update(segment_missing)
        else:
            verified_segments += 1
    # Verified *observations* do not establish complete exchange message
    # delivery, simulated broker fill feasibility or executable alpha.
    usable_context = bool(basket_segments) and (
        verified_segments == len(basket_segments)
    )
    return {
        "profile": "replay_capture_fidelity_v1",
        "evidence_label": "RESEARCH_CANDIDATE",
        "session_date": session_date,
        "capture_sha256": archive_fingerprint(path),
        "event_count": events,
        "snapshot_count": snapshots,
        "recording_runs": len(run_ids),
        "observation_only": observation_only,
        "upstream_issues": dict(upstream_issues or {}),
        "symbol_quote_update_coverage": (
            {
                symbol: {
                    "observed_ticks": count,
                    "observed_market_minutes": len(symbol_minutes[symbol]),
                    "observed_minute_labels_ist": sorted(symbol_minutes[symbol]),
                }
                for symbol, count in sorted(symbol_ticks.items())
            }
            if observation_only
            else {}
        ),
        "basket_versions": len(basket_versions),
        "basket_segments": len(basket_segments),
        "basket_segments_with_quote_context": verified_segments,
        "basket_segments_missing_quote_context": (
            len(basket_segments) - verified_segments
        ),
        "basket_segments_missing_by_requirement": dict(missing_requirements),
        "unselected_ticks": unmatched,
        "missing_symbol_ticks": missing_symbol,
        "gap_threshold_seconds": gap_seconds,
        "quote_update_coverage_is_not_exchange_completeness": True,
        "full_session_selected_coverage_proven": False,
        "roles": roles,
        "writer_integrity_verified": True,
        "archive_integrity_verified": not bool(upstream_issues),
        "observed_selected_context_available": usable_context,
        "actual_exchange_stream_completeness_proven": False,
        "historical_exchange_fills_available": False,
        "live_equivalent": False,
        "promotion_eligible": False,
        "account_pnl": None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gap-seconds", type=float, default=120)
    args = p.parse_args()
    report = audit_session(args.session, gap_seconds=args.gap_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "events": report["event_count"],
                "context_available": report["observed_selected_context_available"],
                "live_equivalent": False,
            }
        )
    )


if __name__ == "__main__":
    main()
