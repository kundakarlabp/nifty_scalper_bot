#!/usr/bin/env python3
"""Purpose: Run isolated no-network production-composition replay research.

Responsibilities: Preflight recorded quote/depth integrity and compare matched
adaptive-versus-disabled-legacy exit policies with realistic modeled fills.
run_paired_replays shares one captured or explicitly selected classifier policy
across both isolated exit arms, or compares a single entry-policy ablation
with its control on the same verified tape. Single runs opt into Range VWAP
or a VWAP Pro continuation/directional VOLATILE ablation or TCB addition.
The TCB retest option requires a TCB run and is never live authorization.
Directional VOLATILE, VWAP adaptive-distance, local-anchor and OFI comparisons preserve
the captured portfolio. Captured local range isolates the rolling center under
futures V3. Each VWAP comparison requires its own strategy in both arms.
Single-run opening ADX and futures-led regime trials preserve the captured portfolio.
An isolated 25-bar opening futures trend trial keeps all other rules fixed.
The coordinated local-center range ablation requires the V2 classifier and
Range VWAP trial.
Ownership: One existing offline worker; never a second live strategy or exit owner.
Paired replay shares its caller's bounded compute budget, including preflight.
Reuse one verified tape audit per pair. Scale the two 25 bps range or distance arm
limits by verified event count within the parent deadline.
Safety: Require completed strategy invocations in both arms. Reject unresolved
orders and incomplete evidence; exit comparisons also
reject divergent entries, while entry-policy comparisons label divergence;
never load broker credentials or claim modeled improvement is live profitability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def write_capture_preflight(session: Path, output: Path) -> dict[str, object]:
    """Report replay evidence quality; never alter the existing replay decision."""
    from nifty_scalper_bot.backtesting.replay_fidelity import audit_session

    try:
        report: dict[str, object] = audit_session(session)
    except (ValueError, OSError, TypeError) as exc:
        # A failed *diagnostic* is not permission to change strategy/data;
        # existing runtime_session validation still determines replay fate.
        report = {
            "profile": "replay_capture_fidelity_v1",
            "state": "unavailable",
            "error_code": "replay_capture_fidelity_preflight_unavailable",
            "error_type": type(exc).__name__,
            "archive_integrity_verified": False,
            "observed_selected_context_available": False,
            "live_equivalent": False,
            "promotion_eligible": False,
            "account_pnl": None,
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "capture-fidelity.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def _entry_signature(report: dict[str, object]) -> tuple[tuple[object, ...], ...]:
    """Completed buy fills only; reject partial/ambiguous entries elsewhere."""
    orders = report.get("orders")
    if not isinstance(orders, list):
        raise ValueError("paired_replay_orders_missing")
    entries: list[tuple[object, ...]] = []
    for order in orders:
        if not isinstance(order, dict):
            raise ValueError("paired_replay_order_invalid")
        side = str(order.get("transaction_type") or "").upper()
        filled = int(order.get("filled_quantity") or 0)
        status = str(order.get("status") or "").strip().lower()
        # Flat positions alone do not prove a pending broker-model order is
        # terminal. An unfilled pending BUY or SELL can still change exposure.
        if status not in {"complete", "filled", "cancelled", "canceled", "rejected"}:
            if side == "BUY" and filled > 0:
                raise ValueError("paired_replay_partial_entry")
            raise ValueError("paired_replay_unresolved_order")
        if side != "BUY" or not filled:
            continue
        if status not in {"complete", "filled"}:
            raise ValueError("paired_replay_partial_entry")
        price = float(order.get("average_price") or 0)
        stamp = float(order.get("timestamp") or 0)
        if not math.isfinite(price) or price <= 0 or not math.isfinite(stamp):
            raise ValueError("paired_replay_fill_geometry_invalid")
        entries.append(
            (
                str(order.get("symbol") or ""),
                filled,
                round(price, 4),
                round(stamp, 3),
            )
        )
    return tuple(entries)


def compare_paired_reports(
    baseline: dict[str, object],
    adaptive: dict[str, object],
    fidelity: dict[str, object],
    *,
    expected_sha: str,
    slippage_bps: float,
    local_range: bool = False,
    captured_center: bool = False,
    directional_volatile: bool = False,
    trend_compression: bool = False,
    trend_compression_retest: bool = False,
    adaptive_continuation_distance: bool = False,
    local_anchor: bool = False,
    ofi_recovery: bool = False,
    ofi_candidate_policy: str = "evidence_driven",
) -> dict[str, object]:
    """Compare matched tape/policy arms; never infer profitable live fills."""
    entry_policy = (
        local_range
        or directional_volatile
        or trend_compression
        or adaptive_continuation_distance
        or local_anchor
        or ofi_recovery
    )
    other = "candidate" if entry_policy else "adaptive"
    result: dict[str, object] = {
        "state": "UNRESOLVED",
        "evidence": "RESEARCH_CANDIDATE_MODELED_BROKER_NOT_EXCHANGE_FILLED",
        "slippage_bps_per_side": slippage_bps,
        "baseline_policy": (
            "replay_baseline_portfolio"
            if trend_compression
            else (
                "vwap_trend_only"
                if directional_volatile
                else (
                    "session_range_vwap"
                    if local_range
                    else "adaptive_disabled_research_control"
                )
            )
        ),
        f"{other}_policy": (
            (
                "replay_baseline_plus_tcb_retest"
                if trend_compression_retest
                else "replay_baseline_plus_tcb"
            )
            if trend_compression
            else (
                "directional_volatile_vwap"
                if directional_volatile
                else "coordinated_local_range" if local_range else "adaptive_enabled"
            )
        ),
        "net_delta_semantics": (
            (
                "tcb_retest_added_minus_baseline"
                if trend_compression_retest
                else "tcb_added_minus_baseline"
            )
            if trend_compression
            else (
                "directional_volatile_minus_trend_only"
                if directional_volatile
                else (
                    "local_range_minus_session_range"
                    if local_range
                    else "adaptive_minus_legacy_control"
                )
            )
        ),
        "baseline_net": None,
        f"{other}_net": None,
        "net_delta": None,
        "promotion_eligible": False,
    }
    if not (
        fidelity.get("archive_integrity_verified") is True
        and fidelity.get("observed_selected_context_available") is True
    ):
        result["blocker"] = "incomplete_captured_quote_fidelity"
        return result
    shared = (
        "archive_sha256",
        "events_processed",
        "snapshots_processed",
        "captured_revision",
        "regime_profile",
        "regime_profile_source",
    )
    if (
        not expected_sha
        or any(baseline.get(k) != adaptive.get(k) for k in shared)
        or baseline.get("archive_sha256") != expected_sha
        or fidelity.get("capture_sha256") != expected_sha
    ):
        result["blocker"] = "paired_replay_input_parity_mismatch"
        return result
    if entry_policy:
        result.update(
            archive_sha256=expected_sha,
            observed_selected_context_available=True,
            comparison_scope="full_engine_entry_policy",
            events_processed=baseline.get("events_processed"),
        )
        if not (
            baseline.get("vwap_retest_rebreak_only") is False
            and adaptive.get("vwap_retest_rebreak_only") is False
            and isinstance(baseline.get("adaptive_profit_lock_enabled"), bool)
            and baseline.get("adaptive_profit_lock_enabled")
            == adaptive.get("adaptive_profit_lock_enabled")
            and baseline.get("adaptive_policy_source")
            == adaptive.get("adaptive_policy_source")
            and baseline.get("slippage_bps_per_side") == slippage_bps
            and adaptive.get("slippage_bps_per_side") == slippage_bps
            and baseline.get("events_processed") == fidelity.get("event_count")
            and baseline.get("snapshots_processed") == fidelity.get("snapshot_count")
            and isinstance(baseline.get("positions"), list)
            and isinstance(adaptive.get("positions"), list)
        ):
            result["blocker"] = "paired_replay_range_policy_or_input_mismatch"
            return result
        if captured_center:
            result["candidate_policy"] = "captured_futures_local_center"
            if not local_range or not all(
                row.get("regime_profile_source") == "captured_effective"
                and row.get("captured_portfolio_preserved") is True
                and row.get("futures_led_regime_source") == "captured_policy"
                and row.get("futures_led_regime_replay") is True
                and row.get("futures_structure_v3") is True
                and row.get("ofi_holdoff_policy") is None
                and all(
                    row.get(key) is False
                    for key in (
                        "ofi_recovery_replay",
                        "opening_adx_warmup_replay",
                        "futures_opening_25_replay",
                        "vwap_directional_volatile_replay",
                        "vwap_local_anchor_replay",
                        "vwap_adaptive_continuation_distance_replay",
                        "trend_compression_replay",
                    )
                )
                for row in (baseline, adaptive)
            ):
                result["blocker"] = "paired_replay_range_policy_or_input_mismatch"
                return result
        if local_range and not (
            (captured_center or baseline.get("regime_profile") == "structural_v2")
            and baseline.get("range_vwap_local_replay") is False
            and adaptive.get("range_vwap_local_replay") is True
            and baseline.get("range_vwap_research_enabled") is True
            and adaptive.get("range_vwap_research_enabled") is True
        ):
            result["blocker"] = "paired_replay_range_policy_or_input_mismatch"
            return result
        if directional_volatile and not (
            baseline.get("vwap_directional_volatile_replay") is False
            and adaptive.get("vwap_directional_volatile_replay") is True
            and baseline.get("regime_profile_source") == "captured_effective"
            and all(
                row.get("captured_portfolio_preserved") is True
                and row.get("ofi_holdoff_policy") is None
                and row.get("futures_led_regime_source")
                in ("baseline", "captured_policy")
                for row in (baseline, adaptive)
            )
            and baseline.get("futures_led_regime_source")
            == adaptive.get("futures_led_regime_source")
            and all(
                isinstance(baseline.get(key), bool)
                and baseline.get(key) is adaptive.get(key)
                for key in (
                    "range_vwap_research_enabled",
                    "futures_led_regime_replay",
                    "futures_structure_v3",
                )
            )
            and all(
                row.get(key) is False
                for row in (baseline, adaptive)
                for key in (
                    "range_vwap_local_replay",
                    "trend_compression_replay",
                    "ofi_recovery_replay",
                    "opening_adx_warmup_replay",
                    "futures_opening_25_replay",
                    "vwap_adaptive_continuation_distance_replay",
                )
            )
        ):
            result["blocker"] = "paired_replay_vwap_policy_or_input_mismatch"
            return result
    if ofi_recovery:
        result.update(
            baseline_policy="fixed_15s",
            candidate_policy=ofi_candidate_policy,
            net_delta_semantics=f"{ofi_candidate_policy}_minus_fixed_15s",
        )
        if not (
            ofi_candidate_policy in {"adaptive", "evidence_driven"}
            and baseline.get("ofi_holdoff_policy") == "fixed"
            and adaptive.get("ofi_holdoff_policy") == ofi_candidate_policy
            and baseline.get("ofi_recovery_replay") is False
            and adaptive.get("ofi_recovery_replay")
            is (ofi_candidate_policy == "evidence_driven")
            and baseline.get("captured_portfolio_preserved") is True
            and adaptive.get("captured_portfolio_preserved") is True
            and baseline.get("regime_profile_source") == "captured_effective"
            and baseline.get("range_vwap_research_enabled")
            == adaptive.get("range_vwap_research_enabled")
            and all(
                row.get(key) is False
                for row in (baseline, adaptive)
                for key in (
                    "range_vwap_local_replay",
                    "vwap_directional_volatile_replay",
                    "trend_compression_replay",
                    "vwap_adaptive_continuation_distance_replay",
                )
            )
        ):
            result["blocker"] = "paired_replay_ofi_policy_or_input_mismatch"
            return result
    if adaptive_continuation_distance:
        result.update(
            baseline_policy="base_continuation_distance",
            candidate_policy="context_adaptive_continuation_distance_v2",
            net_delta_semantics="adaptive_continuation_distance_v2_minus_base",
        )
        if not (
            baseline.get("vwap_adaptive_continuation_distance_replay") is False
            and adaptive.get("vwap_adaptive_continuation_distance_replay") is True
            and baseline.get("captured_portfolio_preserved") is True
            and adaptive.get("captured_portfolio_preserved") is True
            and baseline.get("regime_profile_source") == "captured_effective"
            and baseline.get("range_vwap_research_enabled")
            == adaptive.get("range_vwap_research_enabled")
            and all(
                row.get(key) is False
                for row in (baseline, adaptive)
                for key in (
                    "range_vwap_local_replay",
                    "vwap_directional_volatile_replay",
                    "trend_compression_replay",
                )
            )
        ):
            result["blocker"] = "paired_replay_vwap_distance_policy_or_input_mismatch"
            return result
    if local_anchor:
        result.update(
            baseline_policy="original_vwap_thesis",
            candidate_policy="fresh_local_structural_anchor",
            net_delta_semantics="local_anchor_minus_original_thesis",
        )
        if not (
            baseline.get("vwap_local_anchor_replay") is False
            and adaptive.get("vwap_local_anchor_replay") is True
            and baseline.get("regime_profile_source") == "captured_effective"
            and all(
                row.get("captured_portfolio_preserved") is True
                and row.get("ofi_holdoff_policy") is None
                for row in (baseline, adaptive)
            )
            and all(
                baseline.get(key) == adaptive.get(key)
                for key in (
                    "range_vwap_research_enabled",
                    "futures_led_regime_source",
                    "futures_led_regime_replay",
                    "futures_structure_v3",
                )
            )
            and all(
                row.get(key) is False
                for row in (baseline, adaptive)
                for key in (
                    "range_vwap_local_replay",
                    "vwap_directional_volatile_replay",
                    "trend_compression_replay",
                    "vwap_adaptive_continuation_distance_replay",
                    "ofi_recovery_replay",
                    "opening_adx_warmup_replay",
                    "futures_opening_25_replay",
                )
            )
        ):
            result["blocker"] = (
                "paired_replay_vwap_local_anchor_policy_or_input_mismatch"
            )
            return result
    if (
        local_range
        or adaptive_continuation_distance
        or directional_volatile
        or local_anchor
    ):
        result["captured_portfolio_preserved"] = captured_center or not local_range
        strategy = "RangeVWAPReclaim" if local_range else "VWAPPro"
        for row in (baseline, adaptive):
            runner = row.get("runner_status")
            counts = (
                runner.get("completed_strategy_evaluations_total")
                if isinstance(runner, dict)
                else None
            )
            calls = counts.get(strategy) if isinstance(counts, dict) else None
            if type(calls) is not int or calls <= 0:
                result["blocker"] = (
                    "paired_replay_range_evaluation_unproven"
                    if local_range
                    else "paired_replay_vwap_evaluation_unproven"
                )
                return result
    if trend_compression and not (
        baseline.get("trend_compression_replay") is False
        and adaptive.get("trend_compression_replay") is True
        and (
            not trend_compression_retest
            or (
                baseline.get("trend_compression_retest_replay") is False
                and adaptive.get("trend_compression_retest_replay") is True
            )
        )
        and baseline.get("captured_portfolio_preserved") is True
        and adaptive.get("captured_portfolio_preserved") is True
        and baseline.get("regime_profile_source") == "captured_effective"
        and all(
            row.get(key) is False
            for row in (baseline, adaptive)
            for key in (
                "range_vwap_local_replay",
                "vwap_directional_volatile_replay",
            )
        )
        and baseline.get("range_vwap_research_enabled")
        == adaptive.get("range_vwap_research_enabled")
    ):
        result["blocker"] = "paired_replay_tcb_policy_or_input_mismatch"
        return result
    from nifty_scalper_bot.backtesting.runtime_research import (
        completed_strategy_evaluations,
    )

    base_evals = completed_strategy_evaluations(baseline)
    alt_evals = completed_strategy_evaluations(adaptive)
    result["baseline_strategy_evaluations"] = base_evals
    result[f"{other}_strategy_evaluations"] = alt_evals
    if not base_evals or not alt_evals:
        result["blocker"] = "paired_replay_strategy_evaluation_unproven"
        return result
    if trend_compression:
        result["captured_portfolio_preserved"] = True
        runner = adaptive.get("runner_status")
        counts = (
            runner.get("completed_strategy_evaluations_total")
            if isinstance(runner, dict)
            else None
        )
        tcb_evals = (
            counts.get("TrendCompressionBreakout") if isinstance(counts, dict) else None
        )
        result["tcb_completed_strategy_evaluations"] = tcb_evals
        if type(tcb_evals) is not int or tcb_evals <= 0:
            result["blocker"] = "paired_replay_tcb_evaluation_unproven"
            return result
    if baseline.get("positions") or adaptive.get("positions"):
        result["blocker"] = "paired_replay_open_position"
        return result
    try:
        lhs = _entry_signature(baseline)
        rhs = _entry_signature(adaptive)
    except (TypeError, ValueError, OverflowError) as exc:
        result["blocker"] = str(exc)
        return result
    result["baseline_entry_count"] = len(lhs)
    result[f"{other}_entry_count"] = len(rhs)
    result["entry_parity"] = lhs == rhs
    if trend_compression:
        from collections import Counter

        matched = sum((Counter(lhs) & Counter(rhs)).values())
        result.update(
            identical_filled_entries=matched,
            candidate_only_filled_entries=len(rhs) - matched,
            baseline_only_filled_entries=len(lhs) - matched,
            fill_overlap_definition="identical_symbol_quantity_price_timestamp",
        )
    if not entry_policy and (not lhs or lhs != rhs):
        result["blocker"] = "paired_replay_entry_divergence_or_no_fills"
        return result
    try:
        base_account = baseline["modeled_account"]
        alt_account = adaptive["modeled_account"]
        if not isinstance(base_account, dict) or not isinstance(alt_account, dict):
            raise ValueError
        bn = float(base_account["net_equity_pnl"])
        an = float(alt_account["net_equity_pnl"])
        bf = float(base_account["fees"])
        af = float(alt_account["fees"])
        bd = float(baseline["max_equity_drawdown"])
        ad = float(adaptive["max_equity_drawdown"])
        if not all(math.isfinite(x) and x >= 0 for x in (bf, af, bd, ad)):
            raise ValueError
        if not math.isfinite(bn) or not math.isfinite(an):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        result["blocker"] = "paired_replay_account_metrics_invalid"
        return result
    if entry_policy:
        result["baseline_net_per_completed_entry"] = (
            round(bn / len(lhs), 2) if lhs else None
        )
        result["candidate_net_per_completed_entry"] = (
            round(an / len(rhs), 2) if rhs else None
        )
    if entry_policy and not (lhs or rhs):
        if any(value != 0.0 for value in (bn, an, bf, af, bd, ad)):
            result["blocker"] = "paired_replay_no_entries_account_mismatch"
            return result
        if trend_compression or ofi_recovery or directional_volatile or local_anchor:
            result.update(
                net_delta=0.0,
                baseline_fees=0.0,
                candidate_fees=0.0,
                baseline_drawdown=0.0,
                candidate_drawdown=0.0,
            )
        result.update(
            state="MODELED_NO_ENTRIES",
            baseline_net=0.0,
            candidate_net=0.0,
            blocker="paired_replay_no_completed_entries",
        )
        return result
    result.update(
        state="MODELED_PAIRED_COMPARISON",
        regime_profile=baseline.get("regime_profile"),
        regime_profile_source=baseline.get("regime_profile_source"),
        baseline_net=round(bn, 2),
        net_delta=round(an - bn, 2),
        baseline_fees=round(bf, 2),
        baseline_drawdown=round(bd, 2),
        blocker="broker_fills_and_holdout_unverified",
    )
    result.update(
        {
            f"{other}_net": round(an, 2),
            f"{other}_fees": round(af, 2),
            f"{other}_drawdown": round(ad, 2),
        }
    )
    return result


def run_paired_replays(
    session: Path,
    output: Path,
    *,
    stress_bps: tuple[float, ...] = (10.0, 25.0, 50.0),
    budget_seconds: float = 1500.0,
    regime_profile: str = "baseline",
    local_range: bool = False,
    directional_volatile: bool = False,
    trend_compression: bool = False,
    trend_compression_retest: bool = False,
    adaptive_continuation_distance: bool = False,
    local_anchor: bool = False,
    ofi_recovery: bool = False,
) -> dict[str, object]:
    """Run isolated production-composition arms per slippage scenario."""
    from nifty_scalper_bot.ops.research_jobs import PAIRED_EPOCH_MAX_SECONDS
    from nifty_scalper_bot.storage.replay_archive import archive_fingerprint

    if (
        not stress_bps
        or len(stress_bps) > 5
        or any(not math.isfinite(v) or not 0 <= v <= 100 for v in stress_bps)
    ):
        raise ValueError("paired_replay_invalid_stress")
    split_budget = stress_bps == (25,) and (
        local_range or adaptive_continuation_distance
    )
    ceiling = PAIRED_EPOCH_MAX_SECONDS if split_budget else 1500
    if not math.isfinite(budget_seconds) or not 1 <= budget_seconds <= ceiling:
        raise ValueError("paired_replay_invalid_budget")
    if regime_profile not in {"baseline", "structural_v2", "captured"}:
        raise ValueError("paired_replay_invalid_regime_profile")
    entry_policy = (
        local_range
        or directional_volatile
        or trend_compression
        or adaptive_continuation_distance
        or local_anchor
        or ofi_recovery
    )
    if local_anchor and (
        local_range
        or directional_volatile
        or trend_compression
        or adaptive_continuation_distance
        or ofi_recovery
        or regime_profile != "captured"
    ):
        raise ValueError("paired_replay_local_anchor_requires_captured_regime")
    if ofi_recovery and (
        local_range
        or directional_volatile
        or trend_compression
        or adaptive_continuation_distance
        or regime_profile != "captured"
    ):
        raise ValueError("paired_replay_ofi_requires_captured_regime")
    if adaptive_continuation_distance and (
        local_range
        or directional_volatile
        or trend_compression
        or regime_profile != "captured"
    ):
        raise ValueError("paired_replay_vwap_distance_requires_captured_regime")
    if trend_compression and (
        local_range or directional_volatile or regime_profile != "captured"
    ):
        raise ValueError("paired_replay_tcb_requires_captured_regime")
    if trend_compression_retest and not trend_compression:
        raise ValueError("paired_replay_tcb_retest_requires_tcb")
    if directional_volatile and (local_range or regime_profile != "captured"):
        raise ValueError("paired_replay_vwap_requires_captured_regime")
    captured_center = local_range and regime_profile == "captured"
    if local_range and not captured_center and regime_profile != "structural_v2":
        raise ValueError("paired_replay_local_range_requires_structural_v2")
    deadline = time.monotonic() + budget_seconds
    output.mkdir(parents=True, exist_ok=True)
    fidelity = write_capture_preflight(session, output)
    result: dict[str, object] = {
        "scope": (
            "offline_paired_runtime_trend_compression_comparison"
            if trend_compression
            else (
                "offline_paired_runtime_directional_volatile_comparison"
                if directional_volatile
                else (
                    "offline_paired_runtime_local_range_comparison"
                    if local_range
                    else "offline_paired_runtime_adaptive_exit_comparison"
                )
            )
        ),
        "session": session.name,
        "state": "BLOCKED",
        "promotion_eligible": False,
        "live_settings_modified": False,
        "requested_regime_profile": regime_profile,
        "stress": [],
        "limitations": [
            "Modeled fills are not Zerodha order confirmations",
            (
                "Full-engine entry policy comparison, not strategy-attributed P&L"
                if entry_policy
                else "Only identical filled-entry paths are compared"
            ),
            "Exchange SL-LIMIT gap/queue/modification parity unverified",
            "A single session cannot supply chronological out-of-sample evidence",
        ],
    }
    if ofi_recovery:
        result["scope"] = "offline_three_policy_runtime_ofi_comparison"
    if adaptive_continuation_distance:
        result["scope"] = "offline_paired_runtime_vwap_distance_comparison"
    if local_anchor:
        result["scope"] = "offline_paired_runtime_vwap_local_anchor_comparison"
    output_file = output / "paired-comparison.json"
    if not (
        fidelity.get("archive_integrity_verified") is True
        and fidelity.get("observed_selected_context_available") is True
    ):
        result["blocker"] = "no_usable_archived_depth_session"
        output_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    fingerprint = archive_fingerprint(session)
    if fidelity.get("capture_sha256") != fingerprint:
        raise ValueError("paired_replay_input_parity_mismatch")
    result["archive_sha256"] = fingerprint
    statuses: list[dict[str, object]] = []
    other = (
        "trend-compression"
        if trend_compression
        else (
            "directional-volatile"
            if directional_volatile
            else "local-range" if local_range else "adaptive"
        )
    )
    if ofi_recovery:
        other = "ofi-recovery"
    if adaptive_continuation_distance:
        other = "adaptive-continuation-distance"
    if local_anchor:
        other = "local-anchor"
    for bps in stress_bps:
        reports: dict[str, dict[str, object]] = {}
        arms = [("baseline", False), (other, True)]
        if ofi_recovery:
            arms.insert(1, ("ofi-adaptive", False))
        for name, enabled in arms:
            destination = output / f"{name}-{bps:g}bps"
            destination.mkdir(parents=True, exist_ok=True)
            # Never inherit broker credentials or operator env files.
            env = {
                k: v
                for k, v in os.environ.items()
                if k in {"PATH", "LANG", "LC_ALL", "TZ", "VIRTUAL_ENV"}
            }
            env.update(
                REPLAY_ISOLATED_PROCESS="true",
                PYTHONPATH=str(ROOT / "src"),
                ENABLE_LIVE="false",
                ENABLE_LIVE_TRADING="false",
                ALLOW_REAL_BROKER="false",
                ALLOW_NETWORK="false",
                BROKER_API_KEY="offline_replay",
                BROKER_API_SECRET="offline_replay",
                BROKER_ACCESS_TOKEN="offline_replay",
            )
            if not entry_policy:
                env["ADAPTIVE_PROFIT_LOCK_ENABLED"] = "true" if enabled else "false"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--session",
                str(session.resolve()),
                "--output",
                str(destination.resolve()),
                "--slippage-bps",
                str(bps),
                "--regime-profile",
                regime_profile,
            ]
            if local_range:
                if captured_center:
                    command.append("--preserve-captured-portfolio")
                else:
                    command.append("--range-vwap")
                if enabled:
                    command.append("--range-vwap-local")
            if directional_volatile:
                command.append("--preserve-captured-portfolio")
                if enabled:
                    command.append("--vwap-directional-volatile")
            if ofi_recovery:
                policy = (
                    "fixed"
                    if name == "baseline"
                    else "adaptive" if name == "ofi-adaptive" else "evidence_driven"
                )
                command.extend(
                    ["--preserve-captured-portfolio", "--ofi-holdoff-policy", policy]
                )
            if adaptive_continuation_distance:
                command.append("--preserve-captured-portfolio")
                if enabled:
                    command.append("--vwap-adaptive-continuation-distance")
            if local_anchor:
                command.append("--preserve-captured-portfolio")
                if enabled:
                    command.append("--vwap-local-anchor")
            if trend_compression:
                command.append("--preserve-captured-portfolio")
                if enabled:
                    command.append("--trend-compression")
                    if trend_compression_retest:
                        command.append("--trend-compression-retest")
            # The diagnostic scan already ran in this parent. Each child still
            # validates all epochs, sidecars and pre/post replay fingerprints.
            env["REPLAY_PAIRED_CAPTURE_SHA256"] = fingerprint
            (destination / "capture-fidelity.json").write_text(
                json.dumps(fidelity, sort_keys=True, allow_nan=False) + "\n"
            )
            remaining = deadline - time.monotonic()
            if remaining <= 1:
                result["blocker"] = "paired_replay_budget_exhausted"
                result["failed_scenario"] = {"policy": name, "slippage_bps": bps}
                break
            limit = 600.0
            if split_budget:
                # Allow 20 ms per recorded event plus startup, with a floor
                # for short epochs. Reserve equal time for the second arm.
                events = fidelity.get("event_count")
                seconds = 60 + events * 0.020 if type(events) is int else 750.0
                limit = min(ceiling / 2, max(750.0, seconds))
                if name == "baseline":
                    limit = min(limit, remaining / 2)
            timeout = min(limit, remaining)
            try:
                process = subprocess.run(
                    command,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                result["blocker"] = "paired_replay_worker_timeout"
                result["timeout_seconds"] = round(timeout, 3)
                result["timeout_scope"] = (
                    "job_budget" if remaining <= limit else "scenario_budget"
                )
                result["failed_scenario"] = {"policy": name, "slippage_bps": bps}
                break
            except OSError:
                result["blocker"] = "paired_replay_worker_unavailable"
                result["failed_scenario"] = {"policy": name, "slippage_bps": bps}
                break
            path = destination / "report.json"
            if process.returncode != 0 or not path.is_file():
                result["blocker"] = "paired_replay_worker_failed"
                result["failed_scenario"] = {"policy": name, "slippage_bps": bps}
                # The isolated worker writes a bounded failure code. Preserve
                # it instead of discarding the only actionable diagnostic.
                # Never return arbitrary exception text or broker payloads.
                try:
                    failure = json.loads(
                        (destination / "failure.json").read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    failure = {}
                error_code = None
                if isinstance(failure, dict):
                    error_code = failure.get("error_code")
                if (
                    isinstance(error_code, str)
                    and error_code.startswith("replay_")
                    and len(error_code) <= 100
                    and error_code.replace("_", "").isalnum()
                ):
                    result["worker_error_code"] = error_code
                break
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result["blocker"] = "paired_replay_report_invalid"
                break
            if not isinstance(report, dict):
                result["blocker"] = "paired_replay_report_invalid"
                break
            reports[name] = report
        if len(reports) != len(arms):
            break
        candidate = compare_paired_reports(
            reports["baseline"],
            reports[other],
            fidelity,
            expected_sha=fingerprint,
            slippage_bps=bps,
            local_range=local_range,
            captured_center=captured_center,
            directional_volatile=directional_volatile,
            trend_compression=trend_compression,
            trend_compression_retest=trend_compression_retest,
            adaptive_continuation_distance=adaptive_continuation_distance,
            local_anchor=local_anchor,
            ofi_recovery=ofi_recovery,
        )
        if ofi_recovery:
            adaptive_result = compare_paired_reports(
                reports["baseline"],
                reports["ofi-adaptive"],
                fidelity,
                expected_sha=fingerprint,
                slippage_bps=bps,
                ofi_recovery=True,
                ofi_candidate_policy="adaptive",
            )
            candidate["comparison_scope"] = "full_engine_three_ofi_policies"
            candidate["adaptive_policy"] = "adaptive"
            for metric in (
                "strategy_evaluations",
                "entry_count",
                "net",
                "fees",
                "drawdown",
                "net_per_completed_entry",
            ):
                candidate[f"adaptive_{metric}"] = adaptive_result.get(
                    f"candidate_{metric}"
                )
            candidate["adaptive_net_delta"] = adaptive_result.get("net_delta")
            candidate["adaptive_entry_parity"] = adaptive_result.get("entry_parity")
            if adaptive_result["state"] not in {
                "MODELED_PAIRED_COMPARISON",
                "MODELED_NO_ENTRIES",
            }:
                candidate["state"] = "UNRESOLVED"
                candidate["blocker"] = adaptive_result.get("blocker")
                candidate["failed_policy"] = "adaptive"
            elif (
                candidate["state"] == "MODELED_NO_ENTRIES"
                and adaptive_result["state"] == "MODELED_PAIRED_COMPARISON"
            ):
                candidate["state"] = "MODELED_PAIRED_COMPARISON"
                candidate["blocker"] = "broker_fills_and_holdout_unverified"
        statuses.append(candidate)
    result["stress"] = statuses
    result["state"] = (
        "MODELED_COMPARISON_ONLY"
        if statuses
        and len(statuses) == len(stress_bps)
        and all(
            row["state"] == "MODELED_PAIRED_COMPARISON"
            or (entry_policy and row["state"] == "MODELED_NO_ENTRIES")
            for row in statuses
        )
        else "BLOCKED"
    )
    if result["state"] != "MODELED_COMPARISON_ONLY":
        result.setdefault("blocker", "paired_replay_scenarios_incomplete")
    if archive_fingerprint(session) != fingerprint:
        result["state"] = "BLOCKED"
        result["blocker"] = "paired_replay_archive_changed"
        result["stress"] = []
    output_file.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slippage-bps", type=float, default=10.0)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-adaptive", action="store_true")
    comparison.add_argument("--compare-local-range", action="store_true")
    comparison.add_argument("--compare-directional-volatile", action="store_true")
    comparison.add_argument("--compare-trend-compression", action="store_true")
    comparison.add_argument("--compare-vwap-adaptive-distance", action="store_true")
    comparison.add_argument("--compare-vwap-local-anchor", action="store_true")
    comparison.add_argument("--compare-ofi-recovery", action="store_true")
    parser.add_argument("--range-vwap", action="store_true")
    parser.add_argument("--trend-compression", action="store_true")
    parser.add_argument("--trend-compression-retest", action="store_true")
    parser.add_argument("--preserve-captured-portfolio", action="store_true")
    parser.add_argument("--range-vwap-local", action="store_true")
    parser.add_argument("--vwap-retest-rebreak-only", action="store_true")
    parser.add_argument("--vwap-directional-volatile", action="store_true")
    parser.add_argument("--vwap-adaptive-continuation-distance", action="store_true")
    parser.add_argument("--vwap-local-anchor", action="store_true")
    parser.add_argument("--ofi-recovery", action="store_true")
    parser.add_argument(
        "--ofi-holdoff-policy", choices=("fixed", "adaptive", "evidence_driven")
    )
    parser.add_argument("--opening-adx-warmup", action="store_true")
    parser.add_argument("--futures-led-regime", action="store_true")
    parser.add_argument("--futures-opening-25", action="store_true")
    parser.add_argument("--budget-seconds", type=float, default=1500.0)
    parser.add_argument(
        "--regime-profile",
        choices=("baseline", "structural_v2", "captured"),
        default="baseline",
    )
    parser.add_argument(
        "--stress-bps", type=float, nargs="+", default=[10.0, 25.0, 50.0]
    )
    args = parser.parse_args()
    if args.trend_compression_retest and not (
        args.trend_compression or args.compare_trend_compression
    ):
        parser.error("--trend-compression-retest requires a trend-compression run")
    if args.range_vwap_local and not (
        args.range_vwap or args.preserve_captured_portfolio
    ):
        parser.error("--range-vwap-local requires Range VWAP or captured portfolio")
    paired = (
        args.compare_adaptive
        or args.compare_local_range
        or args.compare_directional_volatile
        or args.compare_trend_compression
        or args.compare_vwap_adaptive_distance
        or args.compare_vwap_local_anchor
        or args.compare_ofi_recovery
    )
    if args.vwap_local_anchor and (
        paired
        or not args.preserve_captured_portfolio
        or args.regime_profile != "captured"
        or args.trend_compression
        or args.range_vwap
        or args.range_vwap_local
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or args.vwap_adaptive_continuation_distance
        or args.ofi_recovery
        or args.ofi_holdoff_policy is not None
        or args.opening_adx_warmup
        or args.futures_led_regime
        or args.futures_opening_25
    ):
        parser.error("VWAP local anchor requires one captured-portfolio ablation")
    if args.futures_led_regime and (
        paired
        or not args.preserve_captured_portfolio
        or args.opening_adx_warmup
        or args.ofi_recovery
        or args.trend_compression
        or args.range_vwap
        or args.range_vwap_local
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or args.vwap_adaptive_continuation_distance
    ):
        parser.error("Futures regime requires one captured-portfolio ablation")
    if args.futures_opening_25 and (
        paired
        or not args.preserve_captured_portfolio
        or args.opening_adx_warmup
        or args.ofi_recovery
        or args.trend_compression
        or args.range_vwap
        or args.range_vwap_local
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or args.vwap_adaptive_continuation_distance
    ):
        parser.error("Opening 25-bar trial requires one captured-portfolio ablation")
    if args.opening_adx_warmup and (
        paired
        or not args.preserve_captured_portfolio
        or args.ofi_recovery
        or args.trend_compression
        or args.range_vwap
        or args.range_vwap_local
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or args.vwap_adaptive_continuation_distance
    ):
        parser.error("Opening ADX warm-up requires one captured-portfolio ablation")
    if (args.ofi_recovery or args.ofi_holdoff_policy is not None) and (
        paired
        or not args.preserve_captured_portfolio
        or args.trend_compression
        or args.range_vwap
        or args.range_vwap_local
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or args.vwap_adaptive_continuation_distance
        or args.opening_adx_warmup
        or args.futures_led_regime
        or args.futures_opening_25
        or (args.ofi_recovery and args.ofi_holdoff_policy is not None)
    ):
        parser.error("OFI recovery requires one captured-portfolio ablation")
    if args.vwap_adaptive_continuation_distance and (
        paired
        or args.trend_compression
        or args.range_vwap
        or args.vwap_directional_volatile
        or args.vwap_retest_rebreak_only
        or not args.preserve_captured_portfolio
    ):
        parser.error("VWAP adaptive distance requires one captured-portfolio ablation")
    if paired and args.trend_compression:
        parser.error("--trend-compression is for a single recorded-session run")
    if args.trend_compression and (
        args.vwap_directional_volatile or args.vwap_retest_rebreak_only
    ):
        parser.error("--trend-compression requires a single strategy ablation")
    if paired and (args.range_vwap or args.range_vwap_local):
        parser.error("--range-vwap is for a single recorded-session run")
    if paired and args.vwap_retest_rebreak_only:
        parser.error("--vwap-retest-rebreak-only is for a single recorded-session run")
    if args.vwap_directional_volatile and (
        paired or args.range_vwap or args.vwap_retest_rebreak_only
    ):
        parser.error("--vwap-directional-volatile requires an isolated single ablation")
    if paired:
        try:
            report = run_paired_replays(
                args.session,
                args.output,
                stress_bps=tuple(args.stress_bps),
                budget_seconds=args.budget_seconds,
                regime_profile=args.regime_profile,
                local_range=args.compare_local_range,
                directional_volatile=args.compare_directional_volatile,
                trend_compression=args.compare_trend_compression,
                trend_compression_retest=args.trend_compression_retest,
                adaptive_continuation_distance=args.compare_vwap_adaptive_distance,
                local_anchor=args.compare_vwap_local_anchor,
                ofi_recovery=args.compare_ofi_recovery,
            )
        except (ValueError, OSError) as exc:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "paired-comparison.json").write_text(
                json.dumps(
                    {
                        "state": "BLOCKED",
                        "error_code": (
                            str(exc)
                            if str(exc).startswith("paired_replay_")
                            else "paired_replay_preflight_failed"
                        ),
                        "promotion_eligible": False,
                        "live_settings_modified": False,
                    }
                )
            )
            return 1
        return 0 if report["state"] == "MODELED_COMPARISON_ONLY" else 1

    # Include import and preflight failures in the offline reporting boundary.
    # No live execution, strategy behavior or broker calls are altered.
    try:
        from nifty_scalper_bot.backtesting.runtime_research import run_runtime_session

        expected = os.environ.get("REPLAY_PAIRED_CAPTURE_SHA256")
        if expected:
            from nifty_scalper_bot.storage.replay_archive import archive_fingerprint

            audit = json.loads((args.output / "capture-fidelity.json").read_text())
            if (
                not isinstance(audit, dict)
                or audit.get("capture_sha256") != expected
                or audit.get("archive_integrity_verified") is not True
                or audit.get("observed_selected_context_available") is not True
                or archive_fingerprint(args.session) != expected
            ):
                raise ValueError("replay_archive_changed_before_execution")
        else:
            write_capture_preflight(args.session, args.output)
        run_runtime_session(
            args.session,
            args.output,
            slippage_bps=args.slippage_bps,
            regime_profile=args.regime_profile,
            range_vwap=args.range_vwap,
            vwap_retest_rebreak_only=args.vwap_retest_rebreak_only,
            range_vwap_local=args.range_vwap_local,
            vwap_directional_volatile=args.vwap_directional_volatile,
            vwap_adaptive_continuation_distance=args.vwap_adaptive_continuation_distance,
            vwap_local_anchor=args.vwap_local_anchor,
            trend_compression=args.trend_compression,
            trend_compression_retest=args.trend_compression_retest,
            preserve_captured_portfolio=args.preserve_captured_portfolio,
            ofi_recovery=args.ofi_recovery,
            ofi_holdoff_policy=args.ofi_holdoff_policy,
            opening_adx_warmup=args.opening_adx_warmup,
            futures_led_regime=args.futures_led_regime,
            futures_opening_25=args.futures_opening_25,
        )
    except Exception as exc:
        # Only stable locally-owned codes are surfaced, never upstream payloads.
        code = str(exc)
        if not (
            code.startswith("replay_")
            and len(code) <= 100
            and code.replace("_", "").isalnum()
        ):
            # Fixed exception categories expose actionable failures without
            # exporting exception text, file paths, or captured account data.
            code = {
                "AttributeError": "replay_runtime_attribute_error",
                "ImportError": "replay_runtime_import_error",
                "ModuleNotFoundError": "replay_runtime_import_error",
                "TypeError": "replay_runtime_type_error",
                "ValueError": "replay_runtime_value_error",
                "ValidationError": "replay_runtime_validation_error",
                "KeyError": "replay_runtime_key_error",
                "ConfigurationError": "replay_runtime_configuration_error",
                "RuntimeError": "replay_runtime_error",
            }.get(type(exc).__name__, "replay_runtime_failed")
        # Source location only: no exception message, locals, file paths, or
        # archived payloads. Keep the last repository frame for cold-start CI.
        frame = exc.__traceback__
        location = None
        while frame is not None:
            source = Path(frame.tb_frame.f_code.co_filename)
            if source.is_relative_to(ROOT):
                location = {
                    "module": str(source.relative_to(ROOT)),
                    "line": frame.tb_lineno,
                }
            frame = frame.tb_next
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "failure.json").write_text(
            json.dumps(
                {
                    "state": "failed",
                    "error_code": code,
                    "error_type": type(exc).__name__,
                    "source_location": location,
                    "live_equivalent": False,
                }
            )
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
