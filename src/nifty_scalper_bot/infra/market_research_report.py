"""Post-session, broker-free analysis of authoritative replay plus journal samples.

Responsibilities: validate archived quote provenance, report canonical
first-observed RangeVWAP futures excursions with 5/10/15-minute futures and
full-lot option bid outcomes stressed at the same default slippage as live,
with frozen local/session target touch and prior-session clock-matched ATR
research, while preserving the existing structural decisions,
regime and causal shadow-candidate-stratified minute-sampled rejections
including RangeVWAPReclaim, paired replay timeout policy and stress,
date-scoped unique logged setup stages (independent of replay or ledger coverage),
cost/MAE labels and option volume
parity evidence. Range admission cohorts distinguish observed markouts from
risk-verified outcomes and are mirrored in bounded archive telemetry.
Independent rolling-VWAP reclaims are separate from session-VWAP excursions.
Join signed local breakout observations to later same-bar non-entry watches;
missing or unmatched observations are not executable setups.
Range markouts consume causal catalog lots scoped to the observed contract phase.
Trend VWAP samples require matched full-lot books within one selection phase
and apply 25 bps per side. Preserve completed rebreak evidence for review.
Ownership: SQLite journal and the replay archive remain sole evidence owners;
this reader persists an atomic local report and bounded Supabase journal lines.
Runtime worker summaries expose allowlisted paired and three-policy OFI metrics,
retained readiness/evaluation counters, original-epoch audit status, bounded
full-book rejection counts, canonical decision exclusions and tape digests,
explicitly unavailable original
epoch identities/spans in partial audits, and recovered timely-only episode
rows with reconciled full-epoch quote markout sums and bounded paired sweep
entry-delay aggregates. Export bounded selected-versus-fixed-OTM strike
aggregates for common cash-eligible quote paths and bounded predeclared
quote-anchor markouts, not risk eligibility, raw tapes or fills. Separate raw
receipt gap markouts use writer-verified selection scope, never runtime replay.
Safety: No broker orders or network calls, missing evidence fails closed, and
observational quotes cannot authorize changing any live entry or risk policy.
Date-scoped journal decisions must match the replay session's IST calendar date.
All markout passes must read the same immutable replay bytes.
Observation-only quote coverage is independent of executable replay eligibility.

Independent raw-ingress receipt integrity is exported as bounded evidence only.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from nifty_scalper_bot.config.defaults import DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB
from nifty_scalper_bot.config.regime_ontology import regime_label
from nifty_scalper_bot.core.research_observability import REJECTION_STRATEGIES
from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost
from nifty_scalper_bot.storage.replay_archive import archive_fingerprint
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    RangeVWAPReclaimStrategyConfig,
)
from nifty_scalper_bot.utils.logging import get_logger
from nifty_scalper_bot.utils.symbols import normalize_symbol

LOGGER = get_logger(__name__)
_IST = ZoneInfo("Asia/Kolkata")
_HORIZONS = (60, 180, 300, 600, 900)
_MODELED_QUANTITY_DEFAULT = 65  # Research assumption; verify instrument lot.
_MODELED_ADVERSE_SLIPPAGE_BPS = 5.0  # Generic sampling, not broker fill.
_RANGE_VWAP_SLIPPAGE_BPS = RangeVWAPReclaimStrategyConfig().slippage_stress_bps
_TREND_VWAP_SLIPPAGE_BPS = 25.0
_MIN_LABELLED = 10


def capture_storage_status(
    session_date: date, *, directory: Path | None = None
) -> dict[str, Any]:
    """Cheap, read-only replay size, writer-drop and queue health evidence."""
    from nifty_scalper_bot.config.paths import get_data_dir

    folder = directory if directory is not None else get_data_dir() / "replay_archive"
    plain = folder / f"{session_date.isoformat()}.jsonl"
    compressed = plain.with_name(plain.name + ".gz")
    tape = plain if plain.is_file() else compressed
    is_compressed = tape == compressed
    try:
        configured = int(
            os.getenv(
                "REPLAY_CAPTURE_MAX_SESSION_MB",
                str(DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB),
            )
        )
    except (ValueError, TypeError):
        configured = DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB
    ceiling = max(128, min(2048, configured)) * 1024 * 1024
    try:
        size = tape.stat().st_size
    except OSError:
        size = 0
    runs = 0
    dropped = 0
    failed = 0
    pending = 0
    recorded = 0
    upstream_missing = 0
    upstream_by_source = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
    coalesced_by_priority: dict[str, int] = defaultdict(int)
    coalescing_unattributed = 0
    max_queue = 0
    max_writer_lag_ms = 0.0
    effective_capacities: list[int] = []
    capacity_guards: set[str] = set()
    for sidecar in folder.glob("*.integrity.json"):
        try:
            obj = json.loads(sidecar.read_text(encoding="utf-8"))
            counted = int(
                obj.get("written_by_day", {}).get(session_date.isoformat(), 0)
            )
            if counted <= 0:
                continue
            runs += 1
            observed_capacity = obj.get("max_session_bytes")
            if type(observed_capacity) is int and observed_capacity > 0:
                effective_capacities.append(observed_capacity)
            guard = obj.get("capacity_guard")
            if isinstance(guard, str) and guard:
                capacity_guards.add(guard)
            recorded += counted
            max_queue = max(max_queue, int(obj.get("max_pending") or 0))
            max_writer_lag_ms = max(
                max_writer_lag_ms, float(obj.get("max_writer_lag_ms") or 0)
            )
            initial = obj.get("upstream_start")
            latest = obj.get("upstream_latest")
            accounting_valid = isinstance(initial, dict) and isinstance(latest, dict)
            if isinstance(initial, dict) and isinstance(latest, dict):
                for key in upstream_by_source:
                    before, after = initial.get(key), latest.get(key)
                    if (
                        type(before) is not int
                        or type(after) is not int
                        or not 0 <= before <= after
                    ):
                        accounting_valid = False
                        continue
                    upstream_by_source[key] += after - before
                start_total = initial.get("coalesced")
                end_total = latest.get("coalesced")
                if (
                    type(start_total) is int
                    and type(end_total) is int
                    and 0 <= start_total <= end_total
                ):
                    priority_prefix = "coalesced_priority:"
                    role_counts: dict[str, int] = {}
                    valid_roles = True
                    for key in latest:
                        if not key.startswith(priority_prefix):
                            continue
                        before, after = initial.get(key), latest.get(key)
                        if (
                            type(before) is not int
                            or type(after) is not int
                            or not 0 <= before <= after
                        ):
                            valid_roles = False
                            break
                        role_counts[key[len(priority_prefix) :]] = after - before
                    total = end_total - start_total
                    attributed = sum(role_counts.values())
                    if valid_roles and attributed <= total:
                        for role, count in role_counts.items():
                            coalesced_by_priority[role] += count
                        coalescing_unattributed += total - attributed
                    else:
                        coalescing_unattributed += total
            if not accounting_valid:
                upstream_missing += 1
            dropped += max(0, int(obj.get("dropped") or 0))
            failed += max(0, int(obj.get("failed") or 0))
            pending += max(0, int(obj.get("pending") or 0))
        except (OSError, TypeError, ValueError, KeyError):
            continue
    # Report the actual narrowest writer ceiling, not the larger requested
    # limit when disk headroom forced a safe fallback.
    requested_ceiling = ceiling
    if effective_capacities:
        ceiling = min(effective_capacities)
    enabled = os.getenv("REPLAY_CAPTURE_ENABLED", "true").lower() == "true"
    used_fraction = None if is_compressed else round(size / ceiling, 4)
    tape_present = tape.is_file()
    upstream_losses = sum(upstream_by_source.values())
    warnings = []
    if enabled and not tape_present:
        warnings.append("session_tape_not_recorded")
    if enabled and size and runs == 0:
        warnings.append("writer_integrity_sidecars_missing")
    if dropped or failed:
        warnings.append("writer_integrity_degraded")
    if used_fraction is not None and used_fraction >= 0.80:
        warnings.append("replay_session_capacity_near_limit")
    if pending:
        warnings.append("writer_queue_pending")
    if upstream_losses:
        warnings.append("upstream_drop_or_coalescing")
    if upstream_missing:
        warnings.append("upstream_accounting_unverified")
    if any(guard != "requested" for guard in capacity_guards):
        warnings.append("replay_capacity_disk_guard_fallback")
    return {
        "v": 1,
        "date": session_date.isoformat(),
        "capture_enabled": enabled,
        "tape_present": tape_present,
        "tape_compressed": is_compressed,
        "bytes": size,
        "capacity_bytes": ceiling,
        "requested_capacity_bytes": requested_ceiling,
        "capacity_guard": sorted(capacity_guards),
        "capacity_used_fraction": used_fraction,
        "writer_runs": runs,
        "recorded_events": recorded,
        "dropped_events": dropped,
        "failed_events": failed,
        "pending_events": pending,
        "max_writer_queue_pending": max_queue,
        "max_writer_lag_ms": round(max_writer_lag_ms, 3),
        "upstream_lost_or_coalesced": upstream_losses,
        "upstream_loss_by_source": upstream_by_source,
        "upstream_coalesced_by_priority": dict(coalesced_by_priority),
        "upstream_coalesced_unattributed": coalescing_unattributed,
        "upstream_accounting_unavailable_runs": upstream_missing,
        "observed_loss_free": bool(
            tape_present
            and size > 0
            and runs
            and not (dropped or failed or pending or upstream_losses)
            and not upstream_missing
        ),
        "warnings": warnings,
        "complete_capture_verified": False,
    }


def _parse_records(
    journal: str, marker: str, session_date: date
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in journal.splitlines():
        if marker not in line:
            continue
        _, _, raw = line.partition(marker + " ")
        if not raw:
            continue
        try:
            payload = json.loads(raw.strip())
            if not isinstance(payload, dict) or payload.get("v") != 1:
                continue
            instant = datetime.fromisoformat(
                str(payload.get("decision_at") or payload.get("checked_at"))
            )
            if (
                instant.tzinfo is None
                or instant.astimezone(_IST).date() != session_date
            ):
                continue
            records.append(payload)
        except (ValueError, TypeError, KeyError):
            continue
    return records


def _logged_setup_funnel(journal: str, session_date: date) -> dict[str, Any]:
    """Count observed structural identities, not votes, fills or inferred stages."""
    from nifty_scalper_bot.strategies.setup_lifecycle import (
        SetupLifecycleRegistry,
        SetupStage,
    )

    prefix = re.compile(
        r"^\[(\d{4}-\d{2}-\d{2}) (?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d IST\]"
    )
    identity = r"strategy=(\w+) symbol=(\S+) side=(CE|PE) setup_id=(.*?)"
    lifecycle = re.compile(r"SETUP_LIFECYCLE stage=(\w+) " + identity + r" reason=")
    vote = re.compile(
        r"STRATEGY_TRIGGER_VOTE "
        + identity
        + r" (?:setup_anchor|quote_update_version)="
    )
    stage_ids: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    vote_rows: Counter[str] = Counter()
    unresolved = 0
    for line in journal.splitlines():
        if "SETUP_LIFECYCLE " not in line and "STRATEGY_TRIGGER_VOTE " not in line:
            continue
        timestamp = prefix.match(line)
        if timestamp is None:
            unresolved += 1
            continue
        if timestamp[1] != session_date.isoformat():
            continue
        if match := lifecycle.search(line):
            stage, strategy, symbol, side, setup_id = match.groups()
            try:
                stage = SetupStage(stage).value
            except ValueError:
                unresolved += 1
                continue
        elif match := vote.search(line):
            strategy, symbol, side, setup_id = match.groups()
            stage = "TRIGGER_VOTE"
        else:
            unresolved += 1
            continue
        setup_id = setup_id.strip()
        if (
            not setup_id
            or setup_id.lower() in {"none", "null"}
            or not symbol.endswith(side)
        ):
            unresolved += 1
            continue
        strategy = strategy.lower()
        key = SetupLifecycleRegistry.key(strategy, setup_id, side)
        stage_ids[strategy][stage].add(key)
        if stage == "TRIGGER_VOTE":
            vote_rows[strategy] += 1

    by_strategy = {}
    for strategy, stages in sorted(stage_ids.items()):
        voted = stages.get("TRIGGER_VOTE", set())
        qualified = stages.get(SetupStage.TRIGGER_QUALIFIED.value, set())
        by_strategy[strategy] = {
            "observed_unique_setups": len(
                {key for keys in stages.values() for key in keys}
            ),
            "unique_trigger_setups": len(voted | qualified),
            "trigger_vote_lines": vote_rows[strategy],
            "unique_voted_setups": len(voted),
            "repeated_vote_lines": vote_rows[strategy] - len(voted),
            "unique_logged_stage_counts": {
                stage: len(keys)
                for stage, keys in sorted(stages.items())
                if stage != "TRIGGER_VOTE"
            },
        }
    return {
        "evidence": "observed_log_markers_only",
        "broker_fills_verified": False,
        "unresolved_marker_lines": unresolved,
        "by_strategy": by_strategy,
    }


def _local_regime_minutes(
    records: list[dict[str, Any]], *, session_date: date, report_directory: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """First observation per completed future/minute, with prior-day ATR reference."""
    from nifty_scalper_bot.instruments.active_contracts import (
        canonical_nifty_future_symbol,
    )

    unique: dict[tuple[str, str], dict[str, Any]] = {}
    first_seen: dict[tuple[str, str], datetime] = {}
    for row in records:
        try:
            stamp = datetime.fromisoformat(str(row["bar_timestamp"]))
            decision = datetime.fromisoformat(str(row["decision_at"]))
            future = canonical_nifty_future_symbol(row.get("futures_symbol"))
            atr_bps = row.get("futures_atr_bps")
            if (
                future is None
                or stamp.tzinfo is None
                or decision.tzinfo is None
                or stamp.astimezone(_IST).date() != session_date
                or decision.astimezone(_IST).date() != session_date
                or stamp.second != 0
                or stamp.microsecond != 0
                or not 60 <= (decision - stamp).total_seconds() <= 150
                or row.get("source") != "contiguous_session_futures_1m"
                or not isinstance(atr_bps, (int, float))
                or isinstance(atr_bps, bool)
                or not math.isfinite(atr_bps)
                or atr_bps <= 0
            ):
                continue
            stamp = stamp.astimezone(_IST)
            key = (future, stamp.isoformat())
            if key in first_seen and first_seen[key] <= decision:
                continue
            first_seen[key] = decision
            unique[key] = {**row, "clock_minute_ist": stamp.strftime("%H:%M")}
        except (ValueError, TypeError, KeyError, OverflowError):
            continue

    # Existing dated reports are the only historical source. No future day,
    # same-day report, missing minute, or synthetic baseline is eligible.
    references: dict[str, list[float]] = defaultdict(list)
    prior_sessions = 0
    for path in sorted(report_directory.glob("????-??-??.json"), reverse=True):
        if prior_sessions >= 10:
            break
        try:
            prior_date = date.fromisoformat(path.stem)
            if prior_date >= session_date:
                continue
            prior = json.loads(path.read_text(encoding="utf-8"))
            if prior.get("date_ist") != prior_date.isoformat():
                continue
            daily: dict[str, float] = {}
            for row in prior.get("local_regime_minutes", []):
                stamp = datetime.fromisoformat(str(row.get("bar_timestamp")))
                value = row.get("futures_atr_bps")
                if (
                    stamp.tzinfo is not None
                    and stamp.astimezone(_IST).date() == prior_date
                    and row.get("source") == "contiguous_session_futures_1m"
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    and value > 0
                ):
                    daily.setdefault(stamp.astimezone(_IST).strftime("%H:%M"), value)
            if daily:
                prior_sessions += 1
                for minute, value in daily.items():
                    references[minute].append(value)
        except (OSError, ValueError, TypeError, AttributeError):
            continue

    rows = [unique[key] for key in sorted(unique, key=lambda key: key[1])]
    state_counts: dict[str, int] = defaultdict(int)
    shadow_transition_counts: dict[str, int] = defaultdict(int)
    aligned_shadow_pairs: dict[str, int] = defaultdict(int)
    aligned_broader_local: dict[str, int] = defaultdict(int)
    shadow_alignment_unavailable = 0
    unknown_local_range = 0
    denied_observations = 0
    confirmed_in_trend = 0
    independent_local_reclaims = 0
    blocked_range_minutes = 0
    blocked_range_reclaims = 0
    blocked_range_session_setups = 0
    for row in rows:
        matched = references.get(row["clock_minute_ist"], [])
        baseline = statistics.median(matched) if len(matched) >= 5 else None
        row["clock_matched_prior_sessions"] = len(matched)
        row["clock_matched_atr_bps_median"] = baseline
        row["atr_vs_clock_matched_median"] = (
            round(row["futures_atr_bps"] / baseline, 4) if baseline else None
        )
        state = str(row.get("local_range_state") or "UNPROVEN")
        state_counts[state] += 1
        candidate = row.get("shadow_transition_candidate")
        if candidate in ("TREND", "RANGE"):
            shadow_transition_counts[str(candidate)] += 1
        # Compare spot and futures only on the same completed minute.
        # Missing or misaligned evidence is not a negative candidate.
        spot_stamp = row.get("shadow_spot_bar_timestamp")
        futures_stamp = datetime.fromisoformat(str(row["bar_timestamp"])).timestamp()
        aligned = (
            isinstance(spot_stamp, (int, float))
            and not isinstance(spot_stamp, bool)
            and math.isfinite(spot_stamp)
            and spot_stamp == futures_stamp
            and "shadow_transition_candidate_v2" in row
        )
        if aligned:
            candidate_v2 = row.get("shadow_transition_candidate_v2")
            if str(row.get("regime_raw") or "").upper() == "UNKNOWN":
                original = candidate if candidate in ("TREND", "RANGE") else "NONE"
                variant = candidate_v2 if candidate_v2 in ("TREND", "RANGE") else "NONE"
                aligned_shadow_pairs[f"{original}->{variant}"] += 1
            broader_side = row.get("shadow_broader_trend_side")
            broad_label = broader_side if broader_side in ("CE", "PE") else "UNPROVEN"
            local_label = (
                state
                if state in ("RANGE", "BREAKOUT", "EMERGING_RANGE", "UNPROVEN")
                else "UNPROVEN"
            )
            aligned_broader_local[f"{broad_label}:{local_label}"] += 1
        else:
            shadow_alignment_unavailable += 1
        denied_observations += int(row.get("regime_gate_allowed") is False)
        if state == "RANGE" and row.get("regime_gate_allowed") is False:
            blocked_range_minutes += 1
            blocked_range_reclaims += int(row.get("local_reclaim_side") in ("CE", "PE"))
            blocked_range_session_setups += int(
                row.get("session_vwap_setup_qualified") is True
            )
        unknown_local_range += int(
            state == "RANGE" and str(row.get("regime_raw") or "").upper() == "UNKNOWN"
        )
        confirmed_in_trend += int(
            state == "RANGE"
            and str(row.get("regime") or "").upper() == "TREND"
            and str(row.get("regime_raw") or "").upper() == "TREND"
            and row.get("regime_gate_allowed") is True
            and row.get("regime_transition_pending") is not True
        )
        independent_local_reclaims += int(
            row.get("local_reclaim_side") in {"CE", "PE"}
            and row.get("session_vwap_setup_qualified") is not True
        )
    return rows, {
        "unit": "distinct_completed_futures_minute_not_trade",
        "observed_minutes": len(rows),
        "state_counts": dict(state_counts),
        "shadow_transition_counts": dict(shadow_transition_counts),
        "aligned_shadow_unknown_candidate_pairs": dict(aligned_shadow_pairs),
        "aligned_spot_broader_futures_local_counts": dict(aligned_broader_local),
        "shadow_alignment_unavailable_minutes": shadow_alignment_unavailable,
        "canonical_denied_observed_minutes": denied_observations,
        "blocked_local_range_minutes": blocked_range_minutes,
        "blocked_local_range_reclaim_minutes": blocked_range_reclaims,
        "blocked_local_range_without_reclaim_minutes": (
            blocked_range_minutes - blocked_range_reclaims
        ),
        "blocked_local_range_session_setup_minutes": blocked_range_session_setups,
        "unknown_with_confirmed_local_range_minutes": unknown_local_range,
        "clock_matched_calibration_status": (
            "reference_available_research_only"
            if any(row["atr_vs_clock_matched_median"] is not None for row in rows)
            else "insufficient_clock_matched_evidence"
        ),
        "confirmed_local_range_in_trend_minutes": confirmed_in_trend,
        "local_reclaim_without_session_setup_minutes": independent_local_reclaims,
        "clock_matched_reference_sessions": prior_sessions,
        "clock_matched_minimum_sessions": 5,
        "clock_matched_labelled_minutes": sum(
            row["atr_vs_clock_matched_median"] is not None for row in rows
        ),
        "reference": "prior_dated_reports_same_ist_minute_atr_bps_median",
        "live_policy_changed": False,
    }


def _join_range_breakout_watches(
    minutes: list[dict[str, Any]], watches: list[dict[str, Any]]
) -> dict[str, Any]:
    """Retain the earliest exact same-bar/side watch, not a trade or markout."""

    def time_key(value: Any) -> datetime | None:
        try:
            result = datetime.fromisoformat(str(value))
            return (
                result
                if result.tzinfo is not None and result.utcoffset() is not None
                else None
            )
        except (ValueError, TypeError, OverflowError):
            return None

    def num(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except OverflowError:
            return None

    signed: dict[tuple[str, datetime], dict[str, Any]] = {}
    unsigned = 0
    for row in minutes:
        if row.get("local_range_breakout") is not True:
            continue
        evidence = row.get("local_breakout_evidence")
        bar = time_key(row.get("bar_timestamp"))
        if (
            not isinstance(evidence, Mapping)
            or evidence.get("side") not in {"CE", "PE"}
            or bar is None
        ):
            unsigned += 1
            continue
        signed[(str(row.get("futures_symbol")), bar)] = row

    earliest: dict[tuple[str, datetime], tuple[datetime, dict[str, Any]]] = {}
    unmatched = 0
    duplicates = 0
    for watch in watches:
        bar = time_key(watch.get("bar_timestamp"))
        at = time_key(watch.get("decision_at"))
        key = (str(watch.get("futures_symbol")), bar) if bar is not None else None
        local_row = signed.get(key) if key is not None else None
        first = (
            time_key(local_row.get("decision_at")) if local_row is not None else None
        )
        side = watch.get("side")
        symbol = normalize_symbol(str(watch.get("symbol") or ""))
        proof = watch.get("regime_research_proof")
        book = watch.get("book")
        if (
            local_row is None
            or key is None
            or bar is None
            or at is None
            or first is None
            or not first <= at
            or not 60 <= (at - bar).total_seconds() < 120
            or watch.get("status") != "direction_full_lot_book_observed_not_entry"
            or watch.get("scope") != "non_executable_watch"
            or watch.get("risk_approved") is not False
            or watch.get("breakout_evidence")
            != local_row.get("local_breakout_evidence")
            or not isinstance(side, str)
            or side not in {"CE", "PE"}
            or side != local_row["local_breakout_evidence"]["side"]
            or not symbol.startswith("NFO:")
            or not symbol.endswith(side)
            or not isinstance(proof, Mapping)
            or proof.get("source") != "atomic_gate_decision"
            or proof.get("raw_regime") != "range"
            or proof.get("stable_regime") != "range"
            or num(proof.get("volatility_risk_confidence")) != 0.0
            or num(proof.get("raw_completed_bar_timestamp")) != bar.timestamp()
            or not isinstance(book, Mapping)
        ):
            unmatched += 1
            continue
        bid, ask, lot = (
            num(book.get("bid")),
            num(book.get("ask")),
            num(book.get("lot_size")),
        )
        bid_qty, ask_qty = num(book.get("bid_qty")), num(book.get("ask_qty"))
        tick = num(book.get("timestamp_ms"))
        if not (
            bid is not None
            and ask is not None
            and 0 < bid < ask
            and lot is not None
            and lot > 0
            and lot.is_integer()
            and bid_qty is not None
            and ask_qty is not None
            and min(bid_qty, ask_qty) >= lot
            and tick is not None
            and 0 <= at.timestamp() - tick / 1000 <= 1.5
            and book.get("source") in {"ws", "ws_full", "websocket"}
            and book.get("lot_source") == "instrument_manager"
        ):
            unmatched += 1
            continue
        if key in earliest:
            duplicates += 1
            if earliest[key][0] <= at:
                continue
        earliest[key] = (at, watch)
    for key, (_, watch) in earliest.items():
        signed[key]["range_breakout_watch"] = watch
    return {
        "signed_local_breakout_minutes": len(signed),
        "unsigned_local_breakout_minutes": unsigned,
        "range_breakout_watch_matched_minutes": len(earliest),
        "range_breakout_watch_unmatched_records": unmatched,
        "range_breakout_watch_duplicate_records": duplicates,
        "range_breakout_watch_scope": "direction_and_book_observations_not_entries",
    }


def _parity_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    # A restarted process can re-observe one completed minute. Last evidence
    # for the exact contract/minute wins; missing is never converted to match.
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        symbol = normalize_symbol(str(row.get("symbol") or ""))
        minute = str(row.get("indicator_minute") or row.get("checked_at") or "")
        if symbol.startswith("NFO:") and minute:
            unique[(symbol, minute)] = row
    statuses: dict[str, int] = defaultdict(int)
    by_side: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (symbol, _minute), row in unique.items():
        status = str(row.get("status") or "missing")
        statuses[status] += 1
        by_side[symbol[-2:]][status] += 1
    matches = statuses.get("same_minute_volume_match", 0)
    latest_unaligned = sum(
        row.get("latest_sources_aligned") is False for row in unique.values()
    )
    latest_aligned_matches = sum(
        row.get("status") == "same_minute_volume_match"
        and row.get("latest_sources_aligned") is True
        for row in unique.values()
    )
    return {
        "unit": "distinct_selected_contract_completed_minute",
        "observations": len(unique),
        "positive_volume_matches": matches,
        "latest_source_unaligned_observations": latest_unaligned,
        "latest_aligned_positive_matches": latest_aligned_matches,
        "verified_fraction_of_observed": (
            round(matches / len(unique), 4) if unique else 0.0
        ),
        "statuses": dict(sorted(statuses.items())),
        "by_side": {
            key: dict(sorted(val.items())) for key, val in sorted(by_side.items())
        },
        "complete_day_coverage_proven": False,
    }


def _cost_model(
    markout: Mapping[str, Any],
    *,
    quantity: int,
    adverse_slippage_bps: float,
    depth_verified: bool = False,
) -> dict[str, Any]:
    """Apply the canonical fee model to crossed ask/bid, never double-pay spread."""
    ask = float(markout["entry_ask"])
    slip = adverse_slippage_bps / 10_000
    paid = ask * (1 + slip)

    def exit_value(bid: float) -> dict[str, float]:
        sold = bid * (1 - slip)
        cost = estimate_round_trip_cost(
            entry_price=paid,
            exit_price=sold,
            quantity=quantity,
            half_spread=0.0,
        )
        gross = (sold - paid) * quantity
        return {
            "gross_rupees": round(gross, 2),
            "fees_rupees": round(cost.total, 2),
            "net_rupees": round(gross - cost.total, 2),
        }

    low = ask * (1 + float(markout["mae_markout_pct"]) / 100)
    high = ask * (1 + float(markout["mfe_markout_pct"]) / 100)
    return {
        "terminal": exit_value(float(markout["terminal_bid"])),
        "observed_mae": exit_value(low),
        "observed_mfe": exit_value(high),
        "quantity_units_assumed": quantity,
        "adverse_slippage_bps_per_side": adverse_slippage_bps,
        "spread_crossed_using_actual_ask_bid": True,
        "depth_quantity_verified": depth_verified,
        "actual_stop_executed": None,
    }


def _quote_path_dense(
    timestamps: Sequence[float],
    *,
    decision_ts: float,
    horizon_s: int,
    max_gap_s: float = 10.0,
) -> bool:
    """Withhold cost/MAE labels if the interior exact-contract tape has gaps."""
    if not timestamps:
        return False
    prior = bisect.bisect_right(timestamps, decision_ts) - 1
    end = bisect.bisect_right(timestamps, decision_ts + horizon_s)
    if prior < 0 or end - prior < 4:
        return False
    return all(
        0 <= right - left <= max_gap_s
        for left, right in zip(timestamps[prior : end - 1], timestamps[prior + 1 : end])
    )


def _sampled_markouts(
    records: list[dict[str, Any]],
    quotes: Mapping[str, list[tuple[float, float, float]]],
    *,
    books: Mapping[str, list[tuple[float, float, float, int, int, str]]] | None = None,
    scope_lots: Mapping[tuple[str, str], int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from scripts.reporting.rejected_setup_forward_markout import observed_markout

    # One timestamped no-vote per strategy/contract/UTC minute. This is NOT
    # deduplication by structural setup ID and cannot justify changing a gate.
    samples: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in records:
        strategy = str(row.get("strategy") or "")
        contract = normalize_symbol(str(row.get("symbol") or ""))
        minute = str(row.get("evaluation_minute") or "")
        if (
            strategy not in REJECTION_STRATEGIES
            or not contract.startswith("NFO:")
            or not contract.endswith(("CE", "PE"))
            or not minute
        ):
            continue
        samples.setdefault((strategy, contract, minute), row)

    quote_times = {
        contract: [item[0] for item in books] for contract, books in quotes.items()
    }
    outcomes: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, int, str, str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for (strategy, contract, minute), row in sorted(samples.items()):
        try:
            instant = datetime.fromisoformat(str(row["decision_at"]))
            if instant.tzinfo is None:
                continue
            decision_ts = instant.timestamp()
        except (ValueError, TypeError, KeyError):
            continue
        reason = str(row.get("reason") or "none")[:100]
        raw_context = row.get("context")
        context: dict[str, Any] = raw_context if isinstance(raw_context, dict) else {}
        regime = (
            regime_label(context["regime"])
            if context.get("regime") is not None
            else "UNRECORDED"
        )
        raw_regime = (
            regime_label(context["regime_raw"])
            if context.get("regime_raw") is not None
            else "UNRECORDED"
        )
        gate = context.get("regime_gate_allowed")
        gate_state = (
            "allowed" if gate is True else "blocked" if gate is False else "unrecorded"
        )
        shadow_stamp = context.get("regime_shadow_bar_timestamp")
        shadow_candidate = context.get("regime_shadow_transition_v2")
        # The same completed-bar freshness window as the canonical gate.
        # Legacy samples and future/stale evidence are not negative labels.
        shadow_label = "UNAVAILABLE"
        if (
            isinstance(shadow_stamp, (int, float))
            and not isinstance(shadow_stamp, bool)
            and math.isfinite(shadow_stamp)
            and shadow_stamp % 60 == 0
            and 60 <= decision_ts - shadow_stamp <= 180
        ):
            if shadow_candidate in ("TREND", "RANGE"):
                shadow_label = str(shadow_candidate)
            elif shadow_candidate is None:
                shadow_label = "NONE"
        recorded_lot_size = context.get("lot_size")
        verified_lot_size = (
            isinstance(recorded_lot_size, int)
            and not isinstance(recorded_lot_size, bool)
            and 0 < recorded_lot_size < 10000
        )
        quantity = (
            recorded_lot_size
            if isinstance(recorded_lot_size, int) and verified_lot_size
            else _MODELED_QUANTITY_DEFAULT
        )
        selected_side_key = "selected_ce" if contract.endswith("CE") else "selected_pe"
        selected = str(context.get(selected_side_key) or "")
        trend = strategy == "VWAPPro"
        times = quote_times.get(contract, [])
        ticks = quotes.get(contract, ())
        lot_source = (
            "recorded_decision_lot_size"
            if verified_lot_size
            else "unverified_default_nifty_lot_assumption"
        )
        blocker = None
        verified_until = len(times)
        if selected and normalize_symbol(selected) != contract:
            blocker = "contract_not_selected_at_decision"
        elif trend:
            # Never skip a thin latest quote in favour of an older deep book.
            # Match the actual price path once, then reuse its verified prefix.
            path = (books or {}).get(contract, [])
            entry = bisect.bisect_right(times, decision_ts) - 1
            start = bisect.bisect_right(path, decision_ts, key=lambda x: x[0]) - 1
            phase = path[start][5] if start >= 0 else ""
            lot = (scope_lots or {}).get((phase, contract))
            lot_source = "unverified"
            if not selected or context.get("is_selected_option") is not True:
                blocker = "selection_unverified"
            elif (
                context.get("tradable_quote") is not True
                or context.get("quote_depth_valid") is not True
                or start < 0
                or entry < 0
                or path[start][:3] != ticks[entry]
            ):
                blocker = "entry_book_unverified"
            elif (context.get("bid"), context.get("ask")) != ticks[entry][1:]:
                blocker = "decision_quote_mismatch"
            elif type(lot) is not int or not 0 < lot < 10000:
                blocker = "catalog_lot_unverified"
            elif recorded_lot_size is not None and (
                not verified_lot_size or recorded_lot_size != lot
            ):
                blocker = "decision_catalog_lot_conflict"
            else:
                quantity = lot
                lot_source = "prior_same_scope_instrument_catalog"
                end = bisect.bisect_right(times, decision_ts + _HORIZONS[-1])
                for i in range(entry, end):
                    j = start + i - entry
                    if (
                        j >= len(path)
                        or path[j][:3] != ticks[i]
                        or path[j][5] != phase
                        or (path[j][4] if i == entry else path[j][3]) < lot
                    ):
                        verified_until = i
                        break
        for horizon in _HORIZONS:
            status = blocker
            observation = None
            if (
                status is None
                and trend
                and (bisect.bisect_right(times, decision_ts + horizon) > verified_until)
            ):
                status = "full_lot_path_unverified"
            if status is None:
                observation, status = observed_markout(
                    ticks,
                    decision_ts=decision_ts,
                    horizon_s=horizon,
                    timestamps=times,
                )
            continuous = observation is not None and _quote_path_dense(
                times, decision_ts=decision_ts, horizon_s=horizon
            )
            if trend and observation is not None and not continuous:
                observation, status = None, "option_full_lot_book_path_gapped"
            result = {
                "strategy": strategy,
                "contract": contract,
                "side": contract[-2:],
                "minute": minute,
                "decision_at": instant.isoformat(),
                "reason": reason,
                "horizon_seconds": horizon,
                "markout": observation,
                "label_status": status,
                "cost_adjusted": (
                    _cost_model(
                        observation,
                        quantity=quantity,
                        adverse_slippage_bps=(
                            _TREND_VWAP_SLIPPAGE_BPS
                            if trend
                            else _MODELED_ADVERSE_SLIPPAGE_BPS
                        ),
                        depth_verified=trend,
                    )
                    if observation is not None and continuous
                    else None
                ),
                "cost_label_status": (
                    "modelled_not_filled"
                    if continuous
                    else "missing_or_gapped_quote_path"
                ),
                "cost_quantity_provenance": lot_source,
                **(
                    {"vwap_rebreak_evidence": row["vwap_rebreak_evidence"]}
                    if trend and "vwap_rebreak_evidence" in row
                    else {}
                ),
                "decision_context": context,
                "regime": regime,
                "regime_raw": raw_regime,
                "regime_gate_state": gate_state,
                "regime_shadow_candidate": shadow_label,
                "sampling": "first_no_vote_per_contract_strategy_utc_minute",
                "independent_structural_setup": False,
            }
            outcomes.append(result)
            group = (
                strategy,
                reason,
                horizon,
                regime,
                raw_regime,
                gate_state,
                shadow_label,
            )
            groups[group].append(result)

    strata: list[dict[str, Any]] = []
    for key, items in sorted(groups.items()):
        strategy, reason, horizon, regime, raw_regime, gate_state, shadow_label = key
        labelled = [
            float(item["markout"]["gross_spread_adjusted_markout_pct"])
            for item in items
            if isinstance(item["markout"], dict)
        ]
        enough = len(labelled) >= _MIN_LABELLED
        net_labelled = [
            float(item["cost_adjusted"]["terminal"]["net_rupees"])
            for item in items
            if isinstance(item.get("cost_adjusted"), dict)
        ]
        strata.append(
            {
                "strategy": strategy,
                "reason": reason,
                "regime": regime,
                "regime_raw": raw_regime,
                "regime_gate_state": gate_state,
                "regime_shadow_candidate": shadow_label,
                "horizon_seconds": horizon,
                "sampled_minutes": len(items),
                "labelled": len(labelled),
                "unlabelled": len(items) - len(labelled),
                "coverage_fraction": round(len(labelled) / len(items), 4),
                "mean_ask_to_bid_pct": (
                    round(statistics.mean(labelled), 5) if enough else None
                ),
                "median_ask_to_bid_pct": (
                    round(statistics.median(labelled), 5) if enough else None
                ),
                "positive_fraction": (
                    round(sum(value > 0 for value in labelled) / len(labelled), 4)
                    if enough
                    else None
                ),
                "cost_adjusted_labelled": len(net_labelled),
                "mean_modelled_net_rupees": (
                    round(statistics.mean(net_labelled), 2)
                    if len(net_labelled) >= _MIN_LABELLED
                    else None
                ),
                "actual_stop_outcomes_verified": False,
                "minimum_labelled": _MIN_LABELLED,
                "independent_structural_setup": False,
                "eligible_for_filter_change": False,
            }
        )
    return outcomes, strata


def _attach_structural_costs(
    outcomes: list[dict[str, Any]],
    quotes: Mapping[str, list[tuple[float, float, float]]],
) -> None:
    """Cost-label original setup decisions only if their full book path is dense."""
    quote_times = {
        contract: [item[0] for item in books] for contract, books in quotes.items()
    }
    for outcome in outcomes:
        markout = outcome.get("markout")
        at = outcome.get("decision_timestamp")
        try:
            if not isinstance(at, (int, float)) or isinstance(at, bool):
                raise ValueError("invalid_original_decision_timestamp")
            decision_ts = float(at)
            horizon = int(outcome["horizon_seconds"])
            contract = str(outcome["contract"])
        except (ValueError, TypeError, KeyError):
            outcome["cost_adjusted"] = None
            outcome["cost_label_status"] = "invalid_original_decision"
            continue
        supported = isinstance(markout, Mapping) and _quote_path_dense(
            quote_times.get(contract, ()),
            decision_ts=decision_ts,
            horizon_s=horizon,
        )
        if isinstance(markout, Mapping) and supported:
            outcome["cost_adjusted"] = _cost_model(
                markout,
                quantity=_MODELED_QUANTITY_DEFAULT,
                adverse_slippage_bps=_MODELED_ADVERSE_SLIPPAGE_BPS,
            )
        else:
            outcome["cost_adjusted"] = None
        outcome["cost_label_status"] = (
            "modelled_not_filled" if supported else "missing_or_gapped_quote_path"
        )
        outcome["cost_quantity_provenance"] = "unverified_default_nifty_lot_assumption"


def _session_decision_rows(
    rows: Sequence[Mapping[str, Any]], session_date: date
) -> list[Mapping[str, Any]]:
    """Scope canonical decision rows to one IST date before quote-time matching.

    The canonical trade journal loader is not date-filtered. Mixing its old
    decisions with one day's immutable option tape produces false missing-quote
    outcomes even when that day's own quote stream has valid coverage.
    """
    start = datetime.combine(session_date, time.min, tzinfo=_IST).timestamp()
    end = datetime.combine(
        session_date + timedelta(days=1), time.min, tzinfo=_IST
    ).timestamp()
    scoped = []
    for row in rows:
        raw = row.get("timestamp")
        if raw is None or isinstance(raw, bool):
            continue
        try:
            observed = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(observed) and start <= observed < end:
            scoped.append(row)
    return scoped


def _range_excursion_markouts(
    excursions: Sequence[Mapping[str, Any]],
    futures: Mapping[str, Sequence[tuple[float, float, str]]],
    books: Mapping[str, Sequence[tuple[float, float, float, int, int, str]]],
    scope_lots: Mapping[tuple[str, str], int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Price the same *first-seen* setup; keep thin/unverified paths unlabelled."""
    from scripts.reporting.rejected_setup_forward_markout import (
        observed_futures_markout,
        observed_markout,
    )

    outcomes: list[dict[str, Any]] = []
    for row in excursions:
        symbol = normalize_symbol(str(row["symbol"]))
        future = str(row["futures_symbol"])
        when = float(row["decision_timestamp"])
        quote = row.get("quote")
        evidence = quote if isinstance(quote, Mapping) else {}
        raw_quantity = evidence.get("lot_size")
        quantity: int | None = (
            raw_quantity
            if isinstance(raw_quantity, int)
            and not isinstance(raw_quantity, bool)
            and 0 < raw_quantity < 10000
            else None
        )
        original_future = futures.get(future, ())
        future_times = [tick[0] for tick in original_future]
        previous = bisect.bisect_right(future_times, when) - 1
        # A restart or selected-contract rotation is not one continuous tape.
        phase = (
            original_future[previous][2]
            if previous >= 0 and 0 <= when - future_times[previous] <= 3
            else None
        )
        archive_lot = scope_lots.get((phase, symbol)) if phase is not None else None
        lot_source = "decision_observation" if quantity is not None else "unverified"
        if quantity is None and archive_lot is not None:
            quantity = archive_lot
            lot_source = "prior_same_scope_instrument_catalog"
        elif archive_lot is not None and quantity != archive_lot:
            quantity = None
            lot_source = "decision_catalog_lot_conflict"
        lot_known = quantity is not None
        scoped_future = [
            (timestamp, price)
            for timestamp, price, scope in original_future
            if phase is not None and scope == phase
        ]
        full_lot = (
            [
                (timestamp, bid, ask)
                for timestamp, bid, ask, bid_qty, ask_qty, scope in books.get(
                    symbol, ()
                )
                if scope == phase and bid_qty >= quantity and ask_qty >= quantity
            ]
            if phase is not None and quantity is not None
            else []
        )
        times = [item[0] for item in full_lot]
        stop_risk = row.get("modeled_stop_risk")
        net_rr = row.get("modeled_net_rr")
        risk_verified = (
            isinstance(stop_risk, (float, int))
            and not isinstance(stop_risk, bool)
            and isinstance(net_rr, (float, int))
            and not isinstance(net_rr, bool)
            and math.isfinite(stop_risk)
            and math.isfinite(net_rr)
            and 0 < stop_risk <= 773
            and net_rr >= 1.5
        )
        first_rejection = str(row.get("first_rejection_reason") or "")
        shadow_unknown_reclaim = (
            str(row.get("regime_raw") or "").upper() == "UNKNOWN"
            and row.get("regime_gate_allowed") is False
            and row.get("shadow_transition_candidate") == "RANGE"
            and row.get("local_range_state") == "RANGE"
            and row.get("local_reclaim_side") == row.get("side")
            and first_rejection == "canonical_regime_gate_block"
        )
        for horizon in (300, 600, 900):
            fut, fut_status = observed_futures_markout(
                scoped_future,
                decision_ts=when,
                horizon_s=horizon,
                side=str(row["side"]),
            )
            option, option_status = (
                observed_markout(
                    full_lot,
                    decision_ts=when,
                    horizon_s=horizon,
                    timestamps=times,
                )
                if full_lot and not row.get("contract_identity_conflicted")
                else (
                    None,
                    "rotated_contract_or_missing_full_lot_verified_book",
                )
            )
            dense = option is not None and _quote_path_dense(
                times, decision_ts=when, horizon_s=horizon
            )
            if not dense:
                option = None
                if option_status == "observed_bid_path_not_broker_fill":
                    option_status = "option_full_lot_book_path_gapped"
            costed = (
                _cost_model(
                    option,
                    quantity=quantity,
                    adverse_slippage_bps=_RANGE_VWAP_SLIPPAGE_BPS,
                )
                if option is not None and quantity is not None
                else None
            )
            # Compare frozen VWAP targets against the same observed futures
            # path. A touch is not an option fill or a stop-adjusted outcome.
            target_reach: dict[str, Any] = {}
            direction = 1 if row["side"] == "CE" else -1
            initial = float(fut["entry_futures_price"]) if fut is not None else None
            for name, center in (
                ("session_vwap", row.get("session_vwap")),
                ("local_vwap", row.get("rolling_center")),
            ):
                distance: float | None = None
                touch: float | None = None
                if (
                    initial is not None
                    and isinstance(center, (int, float))
                    and not isinstance(center, bool)
                    and math.isfinite(center)
                    and center > 0
                ):
                    target = float(center)
                    distance = direction * (target - initial)
                    if distance > 0:
                        touch = next(
                            (
                                timestamp
                                for timestamp, price in scoped_future
                                if when < timestamp <= when + horizon
                                and direction * (price - target) >= 0
                            ),
                            None,
                        )
                target_reach[name] = {
                    "forward_distance_points": (
                        round(distance, 4) if distance is not None else None
                    ),
                    "touched": (
                        touch is not None
                        if distance is not None and distance > 0
                        else None
                    ),
                    "first_touch_seconds": (
                        round(touch - when, 3) if touch is not None else None
                    ),
                    "option_fill_verified": False,
                }
            outcomes.append(
                {
                    "excursion_id": row["excursion_id"],
                    "excursion_basis": row.get("excursion_basis", "session_vwap"),
                    "frozen_vwap_target_reach": target_reach,
                    "first_seen_ts": when,
                    "futures_contract": future,
                    "option_contract": symbol,
                    "side": row["side"],
                    "replay_epoch_phase_verified": phase is not None,
                    "regime": row.get("regime"),
                    "center_gap_atr": row.get("center_gap_atr"),
                    "volatility_ratio": row.get("volatility_ratio"),
                    "first_rejection_reason": first_rejection,
                    "all_reasons": row.get("observed_decision_reasons", []),
                    "baseline_signal_emitted_at_first_decision": row[
                        "same_decision_signal_emitted"
                    ],
                    "counterfactual_center_gate_candidate": (
                        first_rejection == "session_rolling_center_disagree"
                    ),
                    "counterfactual_range_width_candidate": (
                        first_rejection == "range_width_unproven"
                    ),
                    "shadow_local_range_in_trend_candidate": (
                        row.get("local_range_session_vwap_setup") is True
                        and first_rejection == "strategy_regime_ineligible"
                    ),
                    "shadow_confirmed_local_range_in_trend_candidate": (
                        row.get("local_range_confirmed_in_trend") is True
                        and first_rejection == "strategy_regime_ineligible"
                    ),
                    "shadow_rolling_vwap_only_candidate": (
                        row.get("excursion_basis") == "rolling_vwap"
                    ),
                    "shadow_unknown_local_range_candidate": shadow_unknown_reclaim,
                    "shadow_unknown_session_reclaim_candidate": (
                        shadow_unknown_reclaim
                        and row.get("structural_qualified") is True
                    ),
                    "quantity_units_from_observed_contract": (
                        quantity if lot_known else None
                    ),
                    "quantity_evidence_source": lot_source,
                    "modeled_cash_stop_risk": stop_risk,
                    "modeled_net_rr": net_rr,
                    "same_decision_risk_773_and_net_rr_verified": risk_verified,
                    "horizon_seconds": horizon,
                    "futures_markout": fut,
                    "futures_status": fut_status,
                    "option_full_lot_markout": option,
                    "option_status": option_status,
                    "option_cost_adjusted": costed,
                    "adverse_slippage_bps_per_side": _RANGE_VWAP_SLIPPAGE_BPS,
                    "observed_book_and_futures_complete": (
                        fut is not None and costed is not None
                    ),
                    "quote_model_not_broker_fill": True,
                }
            )

    comparisons: list[dict[str, Any]] = []
    for policy, predicate in (
        ("current_admission", "baseline_signal_emitted_at_first_decision"),
        ("ignore_center_disagreement_only", "counterfactual_center_gate_candidate"),
        ("ignore_range_width_only", "counterfactual_range_width_candidate"),
        ("shadow_local_range_in_trend", "shadow_local_range_in_trend_candidate"),
        (
            "shadow_confirmed_local_range_in_trend",
            "shadow_confirmed_local_range_in_trend_candidate",
        ),
        ("shadow_unknown_local_range", "shadow_unknown_local_range_candidate"),
        ("shadow_rolling_vwap_only", "shadow_rolling_vwap_only_candidate"),
        (
            "shadow_unknown_session_reclaim",
            "shadow_unknown_session_reclaim_candidate",
        ),
    ):
        for horizon in (300, 600, 900):
            group = [
                row
                for row in outcomes
                if row["horizon_seconds"] == horizon and row[predicate]
            ]
            feasible = [
                row
                for row in group
                if row["same_decision_risk_773_and_net_rr_verified"]
                and row["observed_book_and_futures_complete"]
            ]
            observed_net = [
                float(row["option_cost_adjusted"]["terminal"]["net_rupees"])
                for row in group
                if row["observed_book_and_futures_complete"]
            ]
            comparisons.append(
                {
                    "policy": policy,
                    "horizon_seconds": horizon,
                    "adverse_slippage_bps_per_side": _RANGE_VWAP_SLIPPAGE_BPS,
                    "unique_first_seen_excursions": len(group),
                    "full_lot_bid_futures_labelled": sum(
                        row["observed_book_and_futures_complete"] for row in group
                    ),
                    "same_decision_cash_risk_unverified": sum(
                        not row["same_decision_risk_773_and_net_rr_verified"]
                        for row in group
                    ),
                    "verified_risk_and_observed_horizon": len(feasible),
                    "observed_full_lot_net_rupees_mean": (
                        round(statistics.mean(observed_net), 2)
                        if len(observed_net) >= _MIN_LABELLED
                        else None
                    ),
                    "observed_full_lot_net_positive_fraction": (
                        round(
                            sum(value > 0 for value in observed_net)
                            / len(observed_net),
                            4,
                        )
                        if len(observed_net) >= _MIN_LABELLED
                        else None
                    ),
                    "observed_markout_not_risk_verified": True,
                    "futures_target_touch_counts": {
                        name: {
                            "forward_target_observed": sum(
                                item["frozen_vwap_target_reach"][name]["touched"]
                                is not None
                                for item in group
                            ),
                            "touched": sum(
                                item["frozen_vwap_target_reach"][name]["touched"]
                                is True
                                for item in group
                            ),
                        }
                        for name in ("session_vwap", "local_vwap")
                    },
                    "modeled_net_rupees_mean": (
                        round(
                            statistics.mean(
                                float(
                                    row["option_cost_adjusted"]["terminal"][
                                        "net_rupees"
                                    ]
                                )
                                for row in feasible
                            ),
                            2,
                        )
                        if len(feasible) >= _MIN_LABELLED
                        else None
                    ),
                    "broker_fill_and_stop_simulated": False,
                    "comparison_not_causal_or_promotable": True,
                }
            )
    return outcomes, comparisons


def build_session_research_report(
    *,
    session_date: date,
    journal: str,
    replay_path: Path,
    trade_db: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Build an integrity-checked report; missing inputs fail closed.

    Only file-system and CPU work after trading hours. No market/broker/network
    access; atomic persisted output remains inspectable across process restarts.
    """
    from scripts.reporting.rejected_setup_forward_markout import (
        evaluate_opportunities,
        load_archive_quotes,
        load_excursion_quote_paths,
        summarize_groups,
    )

    from nifty_scalper_bot.backtesting.setup_opportunity_analysis import (
        canonicalize_range_excursions,
        canonicalize_setup_opportunities,
    )
    from nifty_scalper_bot.journal.trade_ledger import load_candidate_decision_rows

    parity = _parity_summary(
        _parse_records(journal, "OPTION_COMPLETED_VOLUME_PARITY", session_date)
    )
    rejection_records = _parse_records(
        journal, "RESEARCH_STRATEGY_REJECTION", session_date
    )
    range_excursion_observed = _parse_records(
        journal, "RANGE_VWAP_EXCURSION_OBSERVED", session_date
    )
    range_excursion_decisions = _parse_records(
        journal, "RANGE_VWAP_EXCURSION_DECISION", session_date
    )
    local_minutes, local_summary = _local_regime_minutes(
        _parse_records(journal, "RANGE_VWAP_LOCAL_REGIME", session_date),
        session_date=session_date,
        report_directory=output_path.parent,
    )
    local_summary.update(
        _join_range_breakout_watches(
            local_minutes,
            _parse_records(journal, "RANGE_VWAP_BREAKOUT_WATCH", session_date),
        )
    )
    if not replay_path.is_file() and replay_path.name.endswith(".jsonl"):
        compressed_path = replay_path.with_name(replay_path.name + ".gz")
        if compressed_path.is_file():
            replay_path = compressed_path
    report: dict[str, Any] = {
        "schema_version": 1,
        "date_ist": session_date.isoformat(),
        "horizons_seconds": list(_HORIZONS),
        "analysis": "observed_exact_contract_ask_to_bid_not_broker_fills",
        "volume_parity": parity,
        "sampled_observations": [],
        "sampled_strata": [],
        "structural_outcomes": [],
        "structural_strata": [],
        "independent_setup_count": 0,
        "logged_setup_funnel": _logged_setup_funnel(journal, session_date),
        "range_excursion_opportunities": [],
        "local_regime_minutes": local_minutes,
        "local_regime_summary": local_summary,
        "range_excursion_horizons": [],
        "range_admission_comparisons": [],
        "range_excursion_observed_events": len(range_excursion_observed),
        "range_excursion_duplicate_observations": 0,
        "replay_sha256": None,
        "eligible_for_entry_filter_change": False,
        "cost_model_provenance": {
            "one_lot_default_units": _MODELED_QUANTITY_DEFAULT,
            "default_lot_size_is_assumption": True,
            "adverse_slippage_bps_per_side": _MODELED_ADVERSE_SLIPPAGE_BPS,
            "range_vwap_adverse_slippage_bps_per_side": _RANGE_VWAP_SLIPPAGE_BPS,
            "trend_vwap_adverse_slippage_bps_per_side": _TREND_VWAP_SLIPPAGE_BPS,
            "implementation": "risk.cost_model.estimate_round_trip_cost",
            "fills_and_protective_stops_verified": False,
        },
        "status": "unavailable",
        "blocker": None,
    }
    storage = capture_storage_status(session_date, directory=replay_path.parent)
    report["capture_storage"] = storage
    try:
        # Pending observations may not yet have reached the tape.
        # Once settled, the existing strict reader validates drops,
        # failures, sequence continuity and all per-run sidecars.
        if storage["pending_events"]:
            raise ValueError("replay_capture_writer_not_settled")
        initial_sha = archive_fingerprint(replay_path)
        quotes, sha, quote_count = load_archive_quotes(replay_path)
        if sha != initial_sha:
            raise ValueError("replay_archive_changed_between_passes")
        futures_tape, full_lot_books, scope_lots = load_excursion_quote_paths(
            replay_path
        )
        if archive_fingerprint(replay_path) != sha:
            raise ValueError("replay_archive_changed_between_passes")
        report["writer_integrity_verified"] = True
        report["replay_sha256"] = sha
        report["tradable_ws_quote_ticks"] = quote_count
        opportunities = canonicalize_range_excursions(
            range_excursion_observed, range_excursion_decisions
        )
        range_outcomes, comparisons = _range_excursion_markouts(
            opportunities, futures_tape, full_lot_books, scope_lots
        )
        report["range_excursion_opportunities"] = opportunities
        report["range_excursion_horizons"] = range_outcomes
        report["range_admission_comparisons"] = comparisons
        report["range_excursion_duplicate_observations"] = sum(
            row["duplicate_restart_observations"] for row in opportunities
        )
        if not quote_count:
            report["blocker"] = "no_tradable_depth_ws_quotes"
        else:
            sampled, strata = _sampled_markouts(
                rejection_records, quotes, books=full_lot_books, scope_lots=scope_lots
            )
            report["sampled_observations"] = sampled
            report["sampled_strata"] = strata
            if trade_db.is_file():
                raw_decisions = load_candidate_decision_rows(trade_db)
                day_decisions = _session_decision_rows(raw_decisions, session_date)
                report["structural_decision_rows_scoped"] = len(day_decisions)
                report["structural_decision_rows_excluded_non_session"] = len(
                    raw_decisions
                ) - len(day_decisions)
                structural = canonicalize_setup_opportunities(day_decisions)
                report["independent_setup_count"] = len(structural)
                events = evaluate_opportunities(structural, quotes, _HORIZONS)
                _attach_structural_costs(events, quotes)
                report["structural_outcomes"] = events
                report["structural_strata"] = summarize_groups(
                    events, min_labelled=_MIN_LABELLED
                )
            else:
                report["structural_data_blocker"] = "canonical_trade_db_missing"
            report["status"] = "analysed"
    except (OSError, ValueError, TypeError) as exc:
        report["blocker"] = (
            str(exc)[:110]
            if isinstance(exc, ValueError)
            else f"research_source_{type(exc).__name__}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(output_path)
    return report


def research_report_log_lines(report: Mapping[str, Any]) -> list[str]:
    """Serialize bounded, non-secret results for the existing archive text."""
    base = {
        "v": 1,
        "date": report["date_ist"],
        "status": report["status"],
        "blocker": report.get("blocker"),
        "replay_sha256": report.get("replay_sha256"),
        "tradable_ws_quote_ticks": report.get("tradable_ws_quote_ticks"),
        "independent_setup_count": report["independent_setup_count"],
        "logged_setup_funnel": report.get("logged_setup_funnel"),
        "range_excursions": len(report["range_excursion_opportunities"]),
        "range_excursion_duplicate_observations": report[
            "range_excursion_duplicate_observations"
        ],
        "range_option_futures_horizons_fully_labelled": sum(
            row["observed_book_and_futures_complete"]
            for row in report["range_excursion_horizons"]
        ),
        "structural_decision_rows_scoped": report.get(
            "structural_decision_rows_scoped"
        ),
        "structural_decision_rows_excluded_non_session": report.get(
            "structural_decision_rows_excluded_non_session"
        ),
        "sampled_observations": len(report["sampled_observations"]),
        "volume_parity": report["volume_parity"],
        "local_regime_summary": report.get("local_regime_summary"),
    }

    def encoded(row: Mapping[str, Any]) -> str:
        return json.dumps(row, separators=(",", ":"), allow_nan=False)

    lines = ["RESEARCH_SESSION_EVIDENCE " + encoded(base)]
    if isinstance(report.get("capture_fidelity"), Mapping):
        lines.append("REPLAY_SESSION_FIDELITY " + encoded(report["capture_fidelity"]))
    for kind, strata in (
        ("minute_sample", report["sampled_strata"]),
        ("structural_setup", report["structural_strata"]),
        (
            "range_admission",
            [
                row
                for row in report.get("range_admission_comparisons", [])
                if row["unique_first_seen_excursions"] > 0
            ],
        ),
    ):
        for row in strata:
            lines.append(
                "RESEARCH_MARKOUT_STRATUM " + encoded({"v": 1, "kind": kind, **row})
            )
    return lines


def _bounded_sweep_delay_audit(
    market: Mapping[str, Any], quote_reasons: set[str]
) -> dict[str, Any] | None:
    """Allowlist reconciled paired quote-cost aggregates, not entry signals."""
    audit = market.get("sweep_delay_audit")
    if not isinstance(audit, Mapping):
        return None
    base = audit.get("baseline_priced")
    delays = audit.get("delays")
    if (
        type(base) is not int
        or not 0 <= base <= market["full_lot_cost_labelled"]
        or not isinstance(delays, Mapping)
        or set(delays) != {"30", "60", "120"}
    ):
        return None
    safe = {}
    allowed_missing = (quote_reasons - {"observed_full_lot_markout_not_fill"}) | {
        "fixed_endpoint_mismatch",
        "timing_comparison_unavailable",
    }
    for delay, item in delays.items():
        if not isinstance(item, Mapping):
            return None
        paired = item.get("paired")
        reasons = item.get("unavailable_reasons")
        if (
            type(paired) is not int
            or not 0 <= paired <= base
            or not isinstance(reasons, Mapping)
            or not reasons.keys() <= allowed_missing
            or not all(type(n) is int and n >= 0 for n in reasons.values())
            or sum(reasons.values()) + paired != base
        ):
            return None
        result = {"paired": paired, "unavailable_reasons": dict(reasons)}
        for key in ("net_25bps", "net_50bps"):
            stats = item.get(key)
            if not isinstance(stats, Mapping):
                return None
            sums = ("early_sum", "late_sum")
            counts = ("early_positive", "late_positive", "late_worse")
            if (
                not all(
                    type(stats.get(k)) in (int, float) and math.isfinite(stats[k])
                    for k in sums
                )
                or not all(
                    type(stats.get(k)) is int and 0 <= stats[k] <= paired
                    for k in counts
                )
                or (paired == 0 and any(stats[k] != 0 for k in sums))
            ):
                return None
            result[key] = {k: stats[k] for k in (*sums, *counts)}
        safe[delay] = result
    return {"baseline_priced": base, "delays": safe}


def _bounded_strike_pair_audit(market: Mapping[str, Any]) -> dict[str, Any] | None:
    """Export cash-only paired markouts, never alternative risk or trade claims."""
    audit = market.get("strike_pair_audit")
    families = {
        "opening_breakout",
        "trend_pullback",
        "range_reversal",
        "liquidity_sweep",
    }
    if not isinstance(audit, Mapping) or set(audit) != families | {"all"}:
        return None
    safe: dict[str, Any] = {}
    keys = (
        "timely",
        "identity_scoped",
        "selected_priced",
        "neighbor_priced",
        "both_priced",
        "both_cash_eligible",
        "neighbor_only_cash_eligible",
        "neighbor_cheaper",
    )
    for family, stats in audit.items():
        if not isinstance(stats, Mapping) or not all(
            type(stats.get(k)) is int and stats[k] >= 0 for k in keys
        ):
            return None
        if not (
            stats["both_cash_eligible"]
            <= stats["both_priced"]
            <= min(stats["selected_priced"], stats["neighbor_priced"])
            <= max(stats["selected_priced"], stats["neighbor_priced"])
            <= stats["identity_scoped"]
            <= stats["timely"]
            <= market["timely"]
            and stats["neighbor_only_cash_eligible"] + stats["both_cash_eligible"]
            <= stats["both_priced"]
            and stats["neighbor_cheaper"] <= stats["both_priced"]
            and (family != "all" or stats["timely"] == market["timely"])
        ):
            return None
        projected = {k: stats[k] for k in keys}
        for scenario in ("net_25bps", "net_50bps"):
            values = stats.get(scenario)
            if not isinstance(values, Mapping):
                return None
            sums = ("selected_sum", "neighbor_sum")
            counts = ("selected_positive", "neighbor_positive", "neighbor_better")
            paired = stats["both_cash_eligible"]
            if not all(
                type(values.get(k)) in (int, float) and math.isfinite(values[k])
                for k in sums
            ) or not all(
                type(values.get(k)) is int and 0 <= values[k] <= paired for k in counts
            ):
                return None
            if paired == 0 and any(values[k] != 0 for k in sums):
                return None
            projected[scenario] = {k: values[k] for k in (*sums, *counts)}
        safe[family] = projected
    return safe


def _bounded_quote_anchor_audit(
    status: Mapping[str, Any], audit: Mapping[str, Any]
) -> list[dict[str, Any]] | None:
    """Relay only the immutable requested clocks and verified bounded outcomes."""
    anchors = status.get("quote_anchors")
    rows = audit.get("quote_anchor_audit")
    if (
        not isinstance(anchors, list)
        or not isinstance(rows, list)
        or not 1 <= len(anchors) == len(rows) <= 24
    ):
        return None
    reasons = {
        "horizon_crosses_epoch_end",
        "selection_unavailable",
        "selection_rotated",
        "catalog_lot_unverified",
        "no_tradable_exact_contract_quotes",
        "no_point_in_time_entry_ask",
        "insufficient_forward_quotes",
        "stale_terminal_bid",
        "full_lot_quote_path_gapped",
        "assumed_cash_exceeded",
        "observed_full_lot_markout_not_fill",
    }

    def number(value: Any) -> bool:
        return type(value) in (float, int) and math.isfinite(value)

    def symbol_ok(value: Any, side: str) -> bool:
        return (
            isinstance(value, str)
            and re.fullmatch(r"NFO:NIFTY[A-Z0-9]{5,32}" + side, value) is not None
        )

    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    epochs = audit.get("epochs")
    if not isinstance(epochs, list):
        return None
    for anchor, row in zip(anchors, rows):
        if not isinstance(anchor, Mapping) or not isinstance(row, Mapping):
            return None
        clock, side = anchor.get("time"), anchor.get("side")
        if (
            not isinstance(clock, str)
            or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]", clock)
            is None
            or not "09:15:00" <= clock < "15:30:00"
            or side not in ("CE", "PE")
            or not isinstance(side, str)
            or (clock, side) in seen
            or row.get("time") != clock
            or row.get("side") != side
        ):
            return None
        seen.add((clock, side))
        safe: dict[str, Any] = {
            "time": clock,
            "side": side,
            "status": row.get("status"),
        }
        try:
            at = (
                datetime.fromisoformat(f"{audit['session_date_ist']}T{clock}")
                .replace(tzinfo=_IST)
                .timestamp()
            )
        except (KeyError, ValueError, TypeError):
            return None
        covering = [
            e
            for e in epochs
            if isinstance(e, Mapping)
            and number(e.get("first_observed_ts"))
            and number(e.get("last_observed_ts"))
            and e["first_observed_ts"] <= at <= e["last_observed_ts"]
            and e.get("writer_integrity_verified") is True
        ]
        if row.get("status") == "valid_epoch_unavailable":
            if covering:
                return None
            result.append(safe)
            continue
        if row.get("status") != "epoch_observed":
            return None
        epoch_index = row.get("epoch_index")
        if (
            type(epoch_index) is not int
            or len(covering) != 1
            or covering[0].get("epoch_index") != epoch_index
        ):
            return None
        safe["epoch_index"] = epoch_index
        if row.get("symbol") is not None:
            if not symbol_ok(row["symbol"], side):
                return None
            safe["symbol"] = row["symbol"]
        horizons = row.get("horizons")
        if not isinstance(horizons, Mapping) or set(horizons) != {
            "60",
            "180",
            "300",
            "600",
        }:
            return None
        safe["horizons"] = {}
        for duration, outcome in horizons.items():
            if (
                not isinstance(outcome, Mapping)
                or not isinstance(outcome.get("status"), str)
                or outcome["status"] not in reasons
            ):
                return None
            item: dict[str, Any] = {"status": outcome["status"]}
            if outcome["status"] == "observed_full_lot_markout_not_fill":
                keys = (
                    "entry_ask",
                    "terminal_bid",
                    "mfe_pct",
                    "mae_pct",
                    "entry_age_s",
                    "terminal_age_s",
                    "forward_quotes",
                    "lot",
                    "net_25bps",
                    "net_50bps",
                )
                if (
                    "symbol" not in safe
                    or not all(number(outcome.get(k)) for k in keys)
                    or min(outcome["entry_ask"], outcome["terminal_bid"]) <= 0
                    or outcome["mae_pct"] > outcome["mfe_pct"]
                    or not 0 <= outcome["entry_age_s"] <= 3
                    or not 0 <= outcome["terminal_age_s"] <= 5
                    or type(outcome["lot"]) is not int
                    or not 0 < outcome["lot"] < 10000
                    or type(outcome["forward_quotes"]) is not int
                    or outcome["forward_quotes"] < 3
                ):
                    return None
                item.update({k: outcome[k] for k in keys})
            safe["horizons"][duration] = item
        pair = row.get("strike_pair_5m")
        pair_status = pair.get("status") if isinstance(pair, Mapping) else None
        if isinstance(pair_status, str) and pair_status in {
            "horizon_crosses_epoch_end",
            "neighbor_identity_unavailable",
            "neighbor_scope_changed",
            "catalog_lot_unverified",
        }:
            safe["strike_pair_5m"] = {"status": pair_status}
        if isinstance(pair, Mapping) and pair_status == "compared_paths":
            neighbor = pair.get("neighbor_symbol")
            if pair.get("selected_symbol") == safe.get("symbol") and symbol_ok(
                neighbor, side
            ):
                paired: dict[str, Any] = {
                    "status": "compared_paths",
                    "neighbor_symbol": neighbor,
                }
                for role in ("selected", "neighbor"):
                    leg = pair.get(role)
                    if (
                        not isinstance(leg, Mapping)
                        or not isinstance(leg.get("status"), str)
                        or leg["status"] not in reasons
                    ):
                        break
                    projection: dict[str, Any] = {"status": leg["status"]}
                    if leg["status"] == "observed_full_lot_markout_not_fill":
                        costs = leg.get("costs")
                        if not (
                            type(leg.get("cash_eligible")) is bool
                            and number(leg.get("entry_ask"))
                            and leg["entry_ask"] > 0
                            and isinstance(costs, Mapping)
                            and all(number(costs.get(bps)) for bps in ("25", "50"))
                        ):
                            break
                        projection.update(
                            entry_ask=leg["entry_ask"],
                            cash_eligible=leg["cash_eligible"],
                            net_25bps=costs["25"],
                            net_50bps=costs["50"],
                        )
                    paired[role] = projection
                if "selected" in paired and "neighbor" in paired:
                    safe["strike_pair_5m"] = paired
        result.append(safe)
    return result


def runtime_research_log_lines(status: Mapping[str, Any]) -> list[str]:
    """Export bounded runtime comparison or original-epoch audit evidence."""
    mode = status.get("mode")
    if mode not in ("runtime", "epoch_audit"):
        return []

    def fields(row: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
        selected: dict[str, Any] = {}
        for key in keys:
            value = row.get(key)
            if (
                value is None
                or isinstance(value, bool)
                or (isinstance(value, (int, float)) and math.isfinite(value))
                or (
                    isinstance(value, str)
                    and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value)
                )
            ):
                selected[key] = value
        return selected

    if mode == "epoch_audit":
        audit = status.get("epoch_audit")
        if not isinstance(audit, Mapping):
            audit = {}
        raw_epochs = audit.get("epochs")
        epochs = (
            [row for row in raw_epochs[:16] if isinstance(row, Mapping)]
            if isinstance(raw_epochs, list)
            else []
        )
        raw_groups = audit.get("grouped_outcomes")
        groups = (
            [
                fields(
                    row,
                    (
                        "strategy",
                        "horizon_seconds",
                        "independent_setup_outcomes",
                        "quote_valid",
                        "quote_missing",
                        "strict_full_depth_valid",
                        "strict_full_depth_missing",
                        "cost_modelled",
                        "cost_unavailable",
                    ),
                )
                for row in raw_groups[:32]
                if isinstance(row, Mapping)
            ]
            if isinstance(raw_groups, list)
            else []
        )
        expected = status.get("expected_uncompressed_sha256")
        source = audit.get("source_uncompressed_sha256")
        hash_verified = (
            isinstance(expected, str)
            and re.fullmatch(r"[a-f0-9]{64}", expected) is not None
            and expected == source
        )
        header = fields(status, ("id", "start", "end", "state", "error_code"))
        raw_unavailable = audit.get("unavailable_epochs")
        unavailable_epochs = (
            [
                fields(
                    row,
                    (
                        "run_id",
                        "epoch_index",
                        "error_code",
                        "first_observed_ts",
                        "last_observed_ts",
                    ),
                )
                for row in raw_unavailable[:16]
                if isinstance(row, Mapping)
            ]
            if isinstance(raw_unavailable, list)
            and hash_verified
            and audit.get("original_writer_integrity_verified") is True
            else []
        )
        header.update(
            fields(
                audit,
                (
                    "session_date_ist",
                    "source_uncompressed_sha256",
                    "original_epoch_count",
                    "analysed_epoch_count",
                    "original_writer_integrity_verified",
                    "journal_same_day_decision_rows",
                    "journal_assigned_same_epoch_decision_rows",
                    "independent_same_epoch_setups",
                ),
            ),
            mode="epoch_audit",
            epoch_audit_completed=(
                status.get("state") == "completed"
                and status.get("epoch_audit_completed") is True
                and hash_verified
                and not raw_unavailable
            ),
            epoch_audit_partial=(
                status.get("state") == "partial"
                and status.get("epoch_audit_partial") is True
                and hash_verified
                and bool(unavailable_epochs)
            ),
            unavailable_epochs=unavailable_epochs,
            source_hash_verified=hash_verified,
            requested_work_completed=status.get("requested_work_completed") is True
            and status.get("state") == "completed"
            and not raw_unavailable,
            runtime_replay_completed=False,
            actual_broker_fills_verified=False,
            promotion_eligible=False,
            sessions_reported=len(epochs),
            sessions_truncated=isinstance(raw_epochs, list) and len(raw_epochs) > 16,
            grouped_outcomes=groups,
        )
        # Independent pre-queue receipt integrity never verifies normalized
        # replay, execution, or any trading decision. Export only fixed counters.
        raw_ingress = status.get("raw_ingress")
        if status.get("verify_raw_ingress") is True and isinstance(
            raw_ingress, Mapping
        ):
            digest = raw_ingress.get("sha256")
            wires = raw_ingress.get("wire_events")
            runs = raw_ingress.get("recording_runs")
            if (
                raw_ingress.get("status") == "verified"
                and isinstance(digest, str)
                and re.fullmatch(r"[a-f0-9]{64}", digest)
                and type(wires) is int
                and wires > 0
                and type(runs) is int
                and 1 <= runs <= wires
            ):
                header["raw_ingress"] = {
                    "status": "verified",
                    "sha256": digest,
                    "wire_events": wires,
                    "recording_runs": runs,
                }
            else:
                reason = raw_ingress.get("reason")
                header["raw_ingress"] = {
                    "status": "unavailable",
                    "reason": (
                        reason
                        if reason
                        in (
                            "raw_ingress_archive_missing",
                            "raw_ingress_archive_changed",
                            "raw_ingress_proof_invalid",
                            "raw_ingress_verification_failed",
                        )
                        else "raw_ingress_proof_invalid"
                    ),
                }
        assigned = audit.get("journal_assigned_same_epoch_decision_rows")
        excluded = audit.get("journal_excluded_before_canonicalization")
        canonical = audit.get("journal_canonicalized_decision_rows")
        if (
            hash_verified
            and audit.get("original_writer_integrity_verified") is True
            and type(assigned) is int
            and assigned >= 0
            and type(excluded) is int
            and excluded >= 0
            and type(canonical) is int
            and canonical >= 0
            and assigned == excluded + canonical
        ):
            header.update(
                journal_excluded_before_canonicalization=excluded,
                journal_canonicalized_decision_rows=canonical,
            )
        if status.get("raw_gap_only") is True:
            header.update(
                raw_gap_only=True,
                raw_quote_scope="raw_ws_receipt_markout_not_runtime_replay",
            )
            raw_epochs = audit.get("raw_gap_epochs")
            if (
                hash_verified
                and audit.get("original_writer_integrity_verified") is True
                and (header.get("raw_ingress") or {}).get("status") == "verified"
                and isinstance(raw_epochs, list)
                and len(raw_epochs) <= 16
                and all(
                    isinstance(epoch, Mapping)
                    and type(epoch.get("epoch_index")) is int
                    and 1 <= epoch["epoch_index"] <= 16
                    and isinstance(epoch.get("run_id"), str)
                    and re.fullmatch(r"[a-f0-9]{32}", epoch["run_id"]) is not None
                    and epoch.get("writer_integrity_verified") is True
                    and type(epoch.get("first_observed_ts")) in (int, float)
                    and type(epoch.get("last_observed_ts")) in (int, float)
                    and math.isfinite(epoch["first_observed_ts"])
                    and math.isfinite(epoch["last_observed_ts"])
                    and epoch["first_observed_ts"] <= epoch["last_observed_ts"]
                    for epoch in raw_epochs
                )
            ):
                # Reuse the bounded anchor serializer, but never put raw
                # results in the normalized quote_anchor_audit namespace.
                raw_view = {
                    **audit,
                    "epochs": raw_epochs,
                    "quote_anchor_audit": audit.get("raw_gap_quote_anchor_audit"),
                }
                anchored = _bounded_quote_anchor_audit(status, raw_view)
                if anchored is not None:
                    bindings = audit.get("raw_run_by_anchor")
                    by_clock = {}
                    if isinstance(bindings, list):
                        for binding in bindings[:24]:
                            if not isinstance(binding, Mapping):
                                continue
                            run_id = binding.get("raw_run_id")
                            clock, side = binding.get("time"), binding.get("side")
                            if (
                                isinstance(clock, str)
                                and isinstance(side, str)
                                and isinstance(run_id, str)
                                and re.fullmatch(r"[a-f0-9]{32}", run_id) is not None
                            ):
                                by_clock[(clock, side)] = run_id
                    for row in anchored:
                        raw_run = by_clock.get((row["time"], row["side"]))
                        if raw_run is not None:
                            row["raw_run_id"] = raw_run
                    # A priced raw row must retain its raw receipt run.
                    if all(
                        "raw_run_id" in row
                        or not any(
                            value.get("status") == "observed_full_lot_markout_not_fill"
                            for value in row.get("horizons", {}).values()
                        )
                        for row in anchored
                    ):
                        header["raw_gap_quote_anchor_audit"] = anchored
                        header["raw_gap_epochs"] = [
                            fields(
                                e,
                                (
                                    "epoch_index",
                                    "run_id",
                                    "first_observed_ts",
                                    "last_observed_ts",
                                    "writer_integrity_verified",
                                ),
                            )
                            for e in raw_epochs
                        ]
        elif hash_verified and audit.get("original_writer_integrity_verified") is True:
            anchored = _bounded_quote_anchor_audit(status, audit)
            if anchored is not None:
                header["quote_anchor_audit"] = anchored
        lines = [
            "RESEARCH_RUNTIME_STATUS "
            + json.dumps(header, separators=(",", ":"), allow_nan=False)
        ]
        for epoch in epochs:
            row = fields(
                epoch,
                (
                    "epoch_index",
                    "first_observed_ts",
                    "last_observed_ts",
                    "run_id",
                    "archive_sha256",
                    "event_count",
                    "snapshot_count",
                    "writer_integrity_verified",
                    "full_book_token_verified_ticks",
                    "selected_quote_context_available",
                    "basket_segments",
                    "verified_basket_segments",
                    "canonical_decision_rows",
                    "independent_setups",
                ),
            )
            # Preserve only the worker's reconciled canonicalization funnel.
            funnel = epoch.get("canonical_inclusion_funnel")
            if (
                isinstance(funnel, Mapping)
                and hash_verified
                and epoch.get("writer_integrity_verified") is True
            ):
                keys = (
                    "source_decision_rows",
                    "canonicalized_decision_rows",
                    "excluded_before_canonicalization",
                    "independent_setup_count",
                    "repeated_decisions_collapsed",
                )
                values = {
                    key: n
                    for key in keys
                    if type(n := funnel.get(key)) is int and n >= 0
                }
                reasons = funnel.get("exclusion_reasons")
                allowed = {
                    "not_candidate_decision_event",
                    "missing_owned_setup_id",
                    "missing_owned_strategy",
                    "invalid_option_side",
                }
                if (
                    len(values) == len(keys)
                    and isinstance(reasons, Mapping)
                    and reasons.keys() <= allowed
                    and all(type(n) is int and n >= 0 for n in reasons.values())
                    and values["source_decision_rows"]
                    == row.get("canonical_decision_rows")
                    == values["canonicalized_decision_rows"]
                    + values["excluded_before_canonicalization"]
                    and values["excluded_before_canonicalization"]
                    == sum(reasons.values())
                    and values["independent_setup_count"]
                    == row.get("independent_setups")
                    and values["canonicalized_decision_rows"]
                    == values["independent_setup_count"]
                    + values["repeated_decisions_collapsed"]
                ):
                    row["canonical_inclusion_funnel"] = {
                        **values,
                        "exclusion_reasons": dict(reasons),
                    }
            # The worker already retains this partition of selected-option
            # ticks. Export only its fixed vocabulary and reconciled counts.
            counts = epoch.get("full_book_tick_reasons")
            allowed_reasons = {
                "non_full_ws_source",
                "depth_unavailable",
                "quote_not_tradable",
                "selected_catalog_token_unverified",
                "tick_instrument_token_missing",
                "tick_instrument_token_mismatch",
                "five_level_depth_missing",
                "five_level_depth_invalid",
                "five_level_order_invalid",
                "top_of_book_depth_conflict",
                "recorded_full_book_token_verified",
            }
            event_count = row.get("event_count")
            verified_count = row.get("full_book_token_verified_ticks")
            if (
                isinstance(counts, Mapping)
                and counts.keys() <= allowed_reasons
                and all(type(n) is int and n >= 0 for n in counts.values())
                and type(event_count) is int
                and type(verified_count) is int
                and counts.get("recorded_full_book_token_verified", 0) == verified_count
                and sum(counts.values()) <= event_count
            ):
                row["full_book_tick_reasons"] = dict(counts)
                row["selected_option_full_book_candidate_ticks"] = sum(counts.values())
            # Only emit reconciled, bounded market-first summary counters.
            market = epoch.get("market_first")
            market_fields = (
                "quote_horizon_seconds",
                "ws_minutes_evaluated",
                "ws_discovered",
                "available_snapshots",
                "evaluated_snapshots",
                "max_continuous_opening_minutes",
                "detected",
                "timely",
                "journal_matched",
                "target_first",
                "stop_first",
                "neither",
                "target_first_without_candidate_match",
                "stop_first_without_candidate_match",
                "ambiguous_same_bar",
                "missing_forward_path",
                "full_lot_cost_labelled",
                "positive_25bps",
                "positive_50bps",
            )
            if isinstance(market, Mapping) and all(
                type(market.get(key)) is int and market[key] >= 0
                for key in market_fields
            ):
                detected = market["detected"]
                if (
                    market["quote_horizon_seconds"] == 300
                    and type(row.get("snapshot_count")) is int
                    and market["available_snapshots"] <= row["snapshot_count"]
                    and market["ws_minutes_evaluated"] <= 375
                    and market["ws_discovered"] <= detected
                    and market["evaluated_snapshots"] <= market["available_snapshots"]
                    and market["max_continuous_opening_minutes"] <= 375
                    and market["journal_matched"] <= detected
                    and market["target_first_without_candidate_match"]
                    <= market["target_first"]
                    and market["stop_first_without_candidate_match"]
                    <= market["stop_first"]
                    and market["positive_25bps"] <= market["full_lot_cost_labelled"]
                    and market["positive_50bps"] <= market["full_lot_cost_labelled"]
                    and market["full_lot_cost_labelled"] <= market["timely"] <= detected
                    and sum(
                        market[key]
                        for key in (
                            "target_first",
                            "stop_first",
                            "neither",
                            "ambiguous_same_bar",
                            "missing_forward_path",
                        )
                    )
                    == detected
                ):
                    row["market_first"] = {key: market[key] for key in market_fields}
                    # Optional bounded coverage counts distinguish failed
                    # catalog identity, missing completed history and quote gaps.
                    catalog_rows = market.get("catalog_rows")
                    catalog_csv_rows = market.get("catalog_csv_token_rows")
                    if (
                        type(catalog_rows) is int
                        and type(catalog_csv_rows) is int
                        and 0 <= catalog_csv_rows <= catalog_rows <= 1_000_000
                    ):
                        row["market_first"]["catalog_rows"] = catalog_rows
                        row["market_first"]["catalog_csv_token_rows"] = catalog_csv_rows
                    coverage_bounds = {
                        "verified_future_snapshots": market["available_snapshots"],
                        "max_snapshot_future_bars": 375,
                        "fresh_full_lot_ticks": row.get(
                            "full_book_token_verified_ticks"
                        ),
                    }
                    for key, bound in coverage_bounds.items():
                        value = market.get(key)
                        if (
                            type(value) is int
                            and type(bound) is int
                            and 0 <= value <= bound
                        ):
                            row["market_first"][key] = value
                    family_counts = market.get("family_counts")
                    families = {
                        "opening_breakout",
                        "trend_pullback",
                        "range_reversal",
                        "liquidity_sweep",
                    }
                    if isinstance(family_counts, Mapping) and (
                        family_counts.keys() <= families
                        and all(
                            type(n) is int and 0 <= n <= detected
                            for n in family_counts.values()
                        )
                    ):
                        row["market_first"]["family_counts"] = dict(family_counts)
                    quote_counts = market.get("quote_status_counts")
                    quote_reasons = {
                        "snapshot_discovery_delayed",
                        "horizon_crosses_epoch_end",
                        "selection_unavailable",
                        "selection_rotated",
                        "catalog_lot_unverified",
                        "no_tradable_exact_contract_quotes",
                        "no_point_in_time_entry_ask",
                        "insufficient_forward_quotes",
                        "stale_terminal_bid",
                        "full_lot_quote_path_gapped",
                        "assumed_cash_exceeded",
                        "observed_full_lot_markout_not_fill",
                    }
                    if (
                        isinstance(quote_counts, Mapping)
                        and quote_counts.keys() <= quote_reasons
                        and all(
                            type(n) is int and n >= 0 for n in quote_counts.values()
                        )
                        and sum(quote_counts.values()) == detected
                        and quote_counts.get("observed_full_lot_markout_not_fill", 0)
                        == market["full_lot_cost_labelled"]
                    ):
                        row["market_first"]["quote_status_counts"] = dict(quote_counts)
                    delay_audit = _bounded_sweep_delay_audit(market, quote_reasons)
                    if delay_audit is not None:
                        row["market_first"]["sweep_delay_audit"] = delay_audit
                    strike_audit = _bounded_strike_pair_audit(market)
                    if strike_audit is not None:
                        row["market_first"]["strike_pair_audit"] = strike_audit
                    # Bounded comparison episodes contain only market timestamps,
                    # family/side, evidence states and modeled net markouts.
                    episodes = market.get("comparison_episodes")
                    timely_only = (
                        market.get("comparison_episodes_scope") == "timely_only"
                        and type(market.get("delayed_discoveries")) is int
                        and market["delayed_discoveries"] == detected - market["timely"]
                        and "quote_status_counts" in row["market_first"]
                        and isinstance(quote_counts, Mapping)
                        and quote_counts.get("snapshot_discovery_delayed", 0)
                        == market["delayed_discoveries"]
                        and all(
                            type(market.get(key)) in (int, float)
                            and math.isfinite(market[key])
                            for key in ("net_25bps_sum", "net_50bps_sum")
                        )
                    )
                    if (
                        market.get("comparison_episodes_scope") == "timely_only"
                        and not timely_only
                    ):
                        episodes = None
                    detail_count = market["timely"] if timely_only else detected
                    if isinstance(episodes, list) and len(episodes) == min(
                        detail_count, 32
                    ):
                        safe_episodes = []
                        for episode in episodes:
                            if not isinstance(episode, Mapping):
                                break
                            try:
                                decision, observed = (
                                    datetime.fromisoformat(str(episode[key]))
                                    for key in ("decision_at", "first_observed_at")
                                )
                            except (KeyError, ValueError, TypeError):
                                break
                            episode_families = episode.get("families")
                            if (
                                decision.tzinfo is None
                                or observed.tzinfo is None
                                or decision.date().isoformat()
                                != header.get("session_date_ist")
                                or observed.date() != decision.date()
                                or not decision <= observed
                                or (
                                    timely_only
                                    and (
                                        (observed - decision).total_seconds() > 60
                                        or episode.get("quote_status")
                                        == "snapshot_discovery_delayed"
                                    )
                                )
                                or decision.utcoffset()
                                != timedelta(hours=5, minutes=30)
                                or observed.utcoffset() != decision.utcoffset()
                                or episode.get("side") not in ("CE", "PE")
                                or not isinstance(episode_families, list)
                                or not 1 <= len(episode_families) <= 4
                                or not all(
                                    isinstance(f, str) and f in families
                                    for f in episode_families
                                )
                                or episode.get("discovery_source")
                                not in ("snapshot", "ws_minute")
                                or episode.get("underlying_outcome")
                                not in (
                                    "target_first",
                                    "stop_first",
                                    "neither",
                                    "ambiguous_same_bar",
                                    "missing_forward_path",
                                )
                                or type(episode.get("journal_matched")) is not bool
                                or not isinstance(episode.get("quote_status"), str)
                                or episode["quote_status"] not in quote_reasons
                            ):
                                break
                            safe = {
                                "decision_at": decision.isoformat(),
                                "first_observed_at": observed.isoformat(),
                                "families": episode_families,
                                **fields(
                                    episode,
                                    (
                                        "side",
                                        "discovery_source",
                                        "underlying_outcome",
                                        "journal_matched",
                                        "quote_status",
                                    ),
                                ),
                            }
                            if (
                                episode["quote_status"]
                                == "observed_full_lot_markout_not_fill"
                            ):
                                if not all(
                                    type(episode.get(key)) in (int, float)
                                    and math.isfinite(episode[key])
                                    for key in ("net_25bps", "net_50bps")
                                ):
                                    break
                                safe.update(fields(episode, ("net_25bps", "net_50bps")))
                            safe_episodes.append(safe)
                        complete_costs_match = True
                        if timely_only and detail_count <= 32:
                            priced = [
                                item
                                for item in safe_episodes
                                if item["quote_status"]
                                == "observed_full_lot_markout_not_fill"
                            ]
                            complete_costs_match = len(priced) == market[
                                "full_lot_cost_labelled"
                            ] and all(
                                sum(item[f"net_{bps}bps"] > 0 for item in priced)
                                == market[f"positive_{bps}bps"]
                                and round(
                                    math.fsum(item[f"net_{bps}bps"] for item in priced),
                                    2,
                                )
                                == market[f"net_{bps}bps_sum"]
                                for bps in (25, 50)
                            )
                        if len(safe_episodes) == len(episodes) and complete_costs_match:
                            row["market_first"]["comparison_episodes"] = safe_episodes
                            row["market_first"]["comparison_episodes_truncated"] = (
                                detail_count > len(safe_episodes)
                            )
                            if timely_only:
                                row["market_first"].update(
                                    comparison_episodes_scope="timely_only",
                                    delayed_discoveries=market["delayed_discoveries"],
                                    net_25bps_sum=market["net_25bps_sum"],
                                    net_50bps_sum=market["net_50bps_sum"],
                                )
            row.update(
                id=header.get("id"),
                date=header.get("session_date_ist"),
                mode="epoch_audit",
                promotion_eligible=False,
            )
            lines.append(
                "RESEARCH_RUNTIME_SESSION "
                + json.dumps(row, separators=(",", ":"), allow_nan=False)
            )
        return lines

    def stress_fields(item: Mapping[str, Any]) -> dict[str, Any]:
        selected = fields(
            item,
            tuple(
                key
                for key in (
                    "baseline_gate_diagnostics_state",
                    "candidate_gate_diagnostics_state",
                )
                if key in item
            ),
        )
        for arm in ("baseline", "candidate"):
            key = f"{arm}_gate_diagnostics"
            diagnostics = item.get(key)
            if not isinstance(diagnostics, Mapping):
                continue
            counts = fields(
                diagnostics,
                (
                    "total_strategy_evaluations",
                    "strategy_evaluation_proven",
                    "runner_ticks_window",
                    "runner_ticks_total",
                    "readiness_refresh_count",
                    "evaluation_ready_count",
                    "reconciliation_success_count",
                    "snapshot_history_rows",
                    "snapshot_import_accepted_rows",
                    "rebound_generation_count",
                    "entry_enqueued_total",
                    "entry_started_total",
                    "entry_completed_total",
                    "data_hard_ready",
                    "evaluation_ready",
                    "tcb_evaluations",
                    "runner_running",
                    "runner_state",
                    "runner_active_symbol_count",
                    "runner_last_tick_age_sec",
                    "runner_last_eval_age_sec",
                    "regime_refresh_count",
                    "vwap_evaluations",
                    "vwap_regime_ineligible",
                    "phase9_evaluations",
                    "generated_candidates",
                    "approved_candidates",
                ),
            )
            blockers = diagnostics.get("readiness_blockers")
            if isinstance(blockers, list):
                counts["readiness_blockers"] = [
                    item
                    for item in blockers[:12]
                    if isinstance(item, str)
                    and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", item)
                ]
            reasons = diagnostics.get("vwap_rejection_reasons")
            if isinstance(reasons, list):
                counts["vwap_rejection_reasons"] = [
                    fields(reason, ("reason", "count"))
                    for reason in reasons[:8]
                    if isinstance(reason, Mapping)
                ]
            selected[key] = counts
        return selected

    header = fields(
        status,
        (
            "id",
            "state",
            "profile",
            "start",
            "end",
            "error_code",
            "runtime_replay_completed",
            "requested_work_completed",
        ),
    )
    report = status.get("runtime_replay")
    if not isinstance(report, Mapping):
        report = {}
    sessions = report.get("sessions")
    if not isinstance(sessions, list):
        sessions = []
    missing_dates = report.get("missing_dates")
    header.update(
        fields(
            report,
            (
                "completed_sessions",
                "failed_sessions",
                "unavailable_sessions",
                "budget_exhausted",
                "deferred_from",
                "deferred_epoch",
                "available_sessions_fully_processed",
                "full_requested_period_covered",
            ),
        ),
        missing_calendar_dates=(
            len(missing_dates) if isinstance(missing_dates, list) else None
        ),
        sessions_reported=min(len(sessions), 64),
        sessions_truncated=len(sessions) > 64,
        promotion_eligible=False,
    )
    indexes = report.get("requested_epoch_indexes")
    if (
        isinstance(indexes, list)
        and 1 <= len(indexes) <= 2
        and all(type(index) is int for index in indexes)
    ):
        header.update(
            requested_epoch_indexes=indexes,
            requested_epochs_fully_processed=(
                report.get("requested_epochs_fully_processed") is True
            ),
        )
    lines = [
        "RESEARCH_RUNTIME_STATUS "
        + json.dumps(header, separators=(",", ":"), allow_nan=False)
    ]
    for index, session in enumerate(sessions[:64], 1):
        if not isinstance(session, Mapping):
            continue
        row = fields(
            session,
            (
                "date",
                "run_id",
                "profile",
                "state",
                "comparison_state",
                "archive_sha256",
                "error_code",
                "worker_error_code",
                "failed_stress_bps",
                "timeout_scope",
                "timeout_seconds",
                "first_observed_ts",
                "last_observed_ts",
            ),
        )
        row.update(id=header.get("id"), session_index=index, promotion_eligible=False)
        row.update(
            fields(session, ("epoch_index",)) if "epoch_index" in session else {}
        )
        scenario = session.get("failed_scenario")
        if isinstance(scenario, Mapping):
            failed = fields(scenario, ("policy", "slippage_bps"))
            row["failed_policy"] = failed.get("policy")
            row["failed_stress_bps"] = failed.get("slippage_bps")
        stress = session.get("stress")
        if isinstance(stress, list):
            row["stress"] = [
                {
                    **stress_fields(item),
                    **fields(
                        item,
                        (
                            "state",
                            "slippage_bps_per_side",
                            "baseline_entry_count",
                            "adaptive_entry_count",
                            "candidate_entry_count",
                            "baseline_strategy_evaluations",
                            "adaptive_strategy_evaluations",
                            "candidate_strategy_evaluations",
                            "tcb_completed_strategy_evaluations",
                            "captured_portfolio_preserved",
                            "identical_filled_entries",
                            "candidate_only_filled_entries",
                            "baseline_only_filled_entries",
                            "baseline_net_per_completed_entry",
                            "adaptive_net_per_completed_entry",
                            "candidate_net_per_completed_entry",
                            "fill_overlap_definition",
                            "comparison_scope",
                            "archive_sha256",
                            "events_processed",
                            "observed_selected_context_available",
                            "entry_parity",
                            "regime_profile",
                            "regime_profile_source",
                            "baseline_net",
                            "adaptive_net",
                            "candidate_net",
                            "net_delta",
                            "net_delta_semantics",
                            "baseline_policy",
                            "adaptive_policy",
                            "candidate_policy",
                            "adaptive_net_delta",
                            "adaptive_entry_parity",
                            "failed_policy",
                            "baseline_fees",
                            "adaptive_fees",
                            "candidate_fees",
                            "baseline_drawdown",
                            "adaptive_drawdown",
                            "candidate_drawdown",
                            "blocker",
                        ),
                    ),
                }
                for item in stress[:5]
                if isinstance(item, Mapping)
            ]
        baseline_stress = session.get("slippage_stress")
        if isinstance(baseline_stress, list):
            row.update(stress_fields(session))
            row["slippage_stress"] = [
                fields(
                    item,
                    (
                        "slippage_bps_per_side",
                        "captured_revision",
                        "regime_profile",
                        "regime_profile_source",
                        "adaptive_policy_source",
                        "adaptive_profit_lock_enabled",
                        "strategy_evaluations",
                        "order_count",
                        "open_position_count",
                        "after_cost_modeled_equity_pnl",
                        "modeled_fees",
                        "max_equity_drawdown",
                        "exchange_stop_execution_proven",
                    ),
                )
                for item in baseline_stress[:5]
                if isinstance(item, Mapping)
            ]
        lines.append(
            "RESEARCH_RUNTIME_SESSION "
            + json.dumps(row, separators=(",", ":"), allow_nan=False)
        )
    return lines


def log_research_report(report: Mapping[str, Any]) -> None:
    """Local operator telemetry; archiver appends these records to its snapshot."""
    for line in research_report_log_lines(report):
        LOGGER.info("%s", line)


def run_postmarket_research(session_date: date, journal: str) -> dict[str, Any]:
    """Run post-close markouts and strict capture-fidelity preflight offline."""
    from nifty_scalper_bot.backtesting.replay_fidelity import audit_session
    from nifty_scalper_bot.config.paths import get_data_dir

    data_dir = get_data_dir()
    path = data_dir / "replay_archive" / f"{session_date}.jsonl"
    if not path.is_file():
        compressed = path.with_name(path.name + ".gz")
        if compressed.is_file():
            path = compressed
    output = data_dir / "research" / "markouts" / f"{session_date}.json"
    report = build_session_research_report(
        session_date=session_date,
        journal=journal,
        replay_path=path,
        trade_db=data_dir / "trades.db",
        output_path=output,
    )
    quality_path = data_dir / "research" / "fidelity" / f"{session_date}.json"
    try:
        fidelity = audit_session(path, gap_seconds=3, observation_only=True)
        # Both analyses must observe identical immutable tape bytes. The
        # recorder may still be appending after the nominal settlement window;
        # never certify quote markouts from different archive revisions.
        if (
            report.get("replay_sha256") is not None
            and report["replay_sha256"] != fidelity["capture_sha256"]
        ):
            raise ValueError("replay_archive_changed_between_passes")
        role_coverage = {
            role: {
                "observed_ticks": fields["observed_ticks"],
                "distinct_seconds_with_updates": fields[
                    "distinct_seconds_with_updates"
                ],
                "missing_market_minutes": fields["missing_market_minutes"],
                "missing_market_minute_ranges": fields["missing_market_minute_ranges"],
                "observed_ws_two_sided_quote_minutes": fields.get(
                    "observed_ws_two_sided_quote_minutes"
                ),
                "missing_ws_two_sided_quote_minutes": fields.get(
                    "missing_ws_two_sided_quote_minutes"
                ),
                "missing_ws_two_sided_quote_minute_ranges": fields.get(
                    "missing_ws_two_sided_quote_minute_ranges"
                ),
                "first_market_tick_ist": fields["first_market_tick_ist"],
                "last_market_tick_ist": fields["last_market_tick_ist"],
                "gaps_over_threshold": fields["gaps_over_threshold"],
            }
            for role, fields in fidelity["roles"].items()
        }
        summary = {
            "status": "audited",
            "observation_only": True,
            "writer_integrity_verified": fidelity["writer_integrity_verified"],
            "archive_integrity_verified": fidelity["archive_integrity_verified"],
            "recording_runs": fidelity["recording_runs"],
            "upstream_issues": fidelity["upstream_issues"],
            "observed_symbols": len(fidelity["symbol_quote_update_coverage"]),
            "observed_selected_context_available": fidelity[
                "observed_selected_context_available"
            ],
            "selected_context_quote_update_coverage": role_coverage,
            "full_session_selected_coverage_proven": False,
            "actual_exchange_stream_completeness_proven": False,
            "replay_sha256": fidelity["capture_sha256"],
        }
    except (OSError, ValueError, TypeError) as exc:
        archive_changed = isinstance(exc, ValueError) and str(exc) == (
            "replay_archive_changed_between_passes"
        )
        if not archive_changed and report.get("replay_sha256") is not None:
            # An audit may fail before returning its fingerprint. Distinguish
            # a semantic fidelity limitation from a changed or missing tape.
            try:
                archive_changed = archive_fingerprint(path) != report["replay_sha256"]
            except OSError:
                archive_changed = True
        if archive_changed:
            report["status"] = "unavailable"
            report["blocker"] = "replay_archive_changed_between_passes"
            report["writer_integrity_verified"] = False
            report["sampled_observations"] = []
            report["sampled_strata"] = []
            report["structural_outcomes"] = []
            report["structural_strata"] = []
            report["range_excursion_horizons"] = []
            report["range_admission_comparisons"] = []
            report["eligible_for_entry_filter_change"] = False
        fidelity = {
            "status": "unavailable",
            "blocker": (
                "replay_archive_changed_between_passes"
                if archive_changed
                else (
                    str(exc)[:110]
                    if isinstance(exc, ValueError)
                    else type(exc).__name__
                )
            ),
            "archive_integrity_verified": False,
            "full_session_selected_coverage_proven": False,
            "actual_exchange_stream_completeness_proven": False,
        }
        summary = dict(fidelity)
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = quality_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(fidelity, allow_nan=False) + "\n")
    temporary.replace(quality_path)
    report["capture_fidelity"] = summary
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, allow_nan=False) + "\n")
    temporary.replace(output)
    log_research_report(report)
    return report
