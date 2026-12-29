#!/usr/bin/env python3
"""Run the fixed, read-only historical research and coverage worker.

Responsibilities:
- Collect supported broker history and stage verified retained option sessions.
- Persist per-session ORB opening-futures gaps, strategy component comparisons
  and completed-trade evidence under the canonical research output location.
- Report source, missing-data and exit limitations without trading-policy edits.
- Audit an original SHA-pinned replay tape and journal using the same isolated
  off-market SHADOW worker; retain original ordered epoch identity and bounded
  quote-context proof and canonical decision inclusion counts for the existing
  remote status archive, never raw quotes.
  Explicit partial epoch audits report original exclusions, never full completion.
  Manifest queues use the existing one-at-a-time launcher. Optional separate
  raw pre-queue receipt inventory verifies source availability, not fills or
  normalized replay integrity. Predeclared quote anchors preserve exact
  full-lot markouts and excursion evidence on the same pinned archive.
  Raw-gap-only requests price independent verified wire observations at fixed
  clocks in upstream-invalid epochs; no normalized replay or ledger access.

Modeled component research never proves live-pipeline parity or profitability.
No order placement, automatic LIVE promotion or parallel research collector.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from datetime import date
from pathlib import Path
from typing import Any
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from nifty_scalper_bot.ops.research_jobs import (  # noqa: E402
    run_recorded_replays,
    start_manifest_job,
    write_json,
)


def safe_error_code(exc: Exception) -> str:
    """Classify known validation failures without disclosing exception payloads."""
    message = str(exc)
    codes = {
        "active_option_basket_unavailable": "active_option_basket_unavailable",
        "active_nifty_future_unavailable": "active_nifty_future_unavailable",
        "operator_env_file_unavailable": "operator_env_file_unavailable",
        "epoch_audit_original_tape_missing": "epoch_audit_original_tape_missing",
        "epoch_audit_canonical_trade_db_missing": (
            "epoch_audit_canonical_trade_db_missing"
        ),
        "epoch_audit_canonical_data_dir_missing": (
            "epoch_audit_canonical_data_dir_missing"
        ),
        "epoch_audit_pinned_uncompressed_sha256_mismatch": (
            "epoch_audit_source_sha256_mismatch"
        ),
        "epoch_audit_off_market_only": "epoch_audit_off_market_only",
        "Not in current instrument master:": "current_instrument_unavailable",
        "Not a NIFTY option/context instrument:": "invalid_nifty_instrument",
        "Invalid current instrument token:": "invalid_instrument_token",
        "broker-calculated costs required": "ledger_requires_verified_costs",
        "broker-calculated costs missing": "ledger_requires_verified_costs",
        "completed trade violates gross_pnl": "ledger_net_pnl_inconsistent",
        "Zerodha authentication invalid": "broker_authentication_invalid",
    }
    for code in (
        "raw_gap_session_mismatch",
        "raw_gap_source_symlink",
        "raw_gap_integrity_unverified",
        "raw_gap_raw_source_changed",
        "raw_gap_normalized_source_changed",
        "raw_gap_ambiguous_normalized_epochs",
        "raw_gap_ambiguous_raw_epochs",
        "raw_gap_cross_session_event",
        "raw_gap_existing_result_refused",
        "raw_gap_invalid_normalized_run",
        "raw_gap_invalid_raw_run",
        "raw_ingress_capture_incomplete",
        "raw_ingress_capture_error_observed",
        "raw_ingress_contract_epoch_sequence_gap",
        "raw_ingress_contract_epoch_count_mismatch",
        "raw_ingress_recording_run_missing",
        "research_history_unavailable",
        "research_requires_shadow_process",
        "research_strategy_evaluation_failed",
        "research_components_unavailable",
        "research_timestamp_convention_invalid",
        "research_timestamp_timezone_missing",
        "research_bar_alignment_invalid",
        "research_bar_values_invalid",
        "research_bar_geometry_invalid",
        "research_duplicate_bar_conflict",
        "research_instrument_identity_conflict",
        "research_instrument_not_nifty",
        "research_option_identity_invalid",
        "research_option_expired",
    ):
        codes[code] = code
    return next(
        (code for prefix, code in codes.items() if message.startswith(prefix)),
        "validation_failed",
    )


def load_active_basket() -> dict[str, Any]:
    """Wait briefly for background startup before querying broker history."""
    for attempt in range(30):
        try:
            with urlopen("http://127.0.0.1:8080/trading/status", timeout=5) as response:
                selected = json.load(response).get("selected", {})
            if selected.get("ce") and selected.get("pe"):
                return selected
        except (OSError, ValueError):
            pass
        if attempt < 29:
            time.sleep(2)
    raise ValueError("active_option_basket_unavailable")


def _raw_ingress_path(data_dir: Path, day: str) -> Path | None:
    folder = data_dir / "replay_raw_ingress"
    return next(
        (
            p
            for p in (folder / f"{day}.jsonl.gz", folder / f"{day}.jsonl")
            if p.is_file() and not p.is_symlink()
        ),
        None,
    )


def _raw_ingress_proof(data_dir: Path, day: str) -> dict[str, Any]:
    """Verify the existing separate raw stream, exporting counters only."""
    from nifty_scalper_bot.storage.replay_archive import verify_raw_ingress_session

    path = _raw_ingress_path(data_dir, day)
    if path is None:
        return {"status": "unavailable", "reason": "raw_ingress_archive_missing"}
    try:
        before = path.stat()
        proof = verify_raw_ingress_session(path)
        after = path.stat()
        if any(
            getattr(before, key) != getattr(after, key)
            for key in ("st_ino", "st_size", "st_mtime_ns")
        ):
            return {"status": "unavailable", "reason": "raw_ingress_archive_changed"}
        digest = proof.get("sha256")
        count = proof.get("wire_events")
        scopes = proof.get("counts_by_run_and_contract_epoch")
        if (
            proof.get("verified") is not True
            or type(digest) is not str
            or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or type(count) is not int
            or count <= 0
            or not isinstance(scopes, dict)
            or not 1 <= len(scopes) <= count
        ):
            return {"status": "unavailable", "reason": "raw_ingress_proof_invalid"}
        return {
            "status": "verified",
            "sha256": digest,
            "wire_events": count,
            "recording_runs": len(scopes),
        }
    except (OSError, EOFError, ValueError, TypeError, KeyError, zlib.error):
        return {"status": "unavailable", "reason": "raw_ingress_verification_failed"}


def run_worker(request: dict[str, Any], env_file: Path) -> dict[str, Any]:
    """Use fixed bounded offline research without entering broker order paths."""
    if request.get("mode") == "epoch_audit":
        from datetime import datetime

        from scripts.validate_epoch_structural_markouts import audit_original_session

        from nifty_scalper_bot.ops.research_jobs import (
            IST,
            require_epoch_audit_offmarket,
        )

        if os.getenv("EXECUTION_MODE", "").strip().upper() != "SHADOW":
            raise ValueError("epoch_audit_requires_shadow")
        require_epoch_audit_offmarket(datetime.now(IST))
        day = request["session_date"]
        # Never allow the general writable-data fallback to substitute a
        # different session or journal when canonical evidence is unavailable.
        recorded_dir = os.environ.get("DATA_DIR", "")
        if not recorded_dir or not Path(recorded_dir).is_absolute():
            raise ValueError("epoch_audit_canonical_data_dir_missing")
        data_dir = Path(recorded_dir).resolve()
        if not data_dir.is_dir():
            raise ValueError("epoch_audit_canonical_data_dir_missing")
        folder = data_dir / "replay_archive"
        compacted = folder / f"{day}.jsonl.gz"
        plain = folder / f"{day}.jsonl"
        if compacted.is_file():
            tape = compacted
        elif plain.is_file():
            tape = plain
        else:
            raise ValueError("epoch_audit_original_tape_missing")
        if request.get("raw_gap_only") is True:
            # Separate raw-price recovery. Original normalized strategy
            # replay is not run or reclassified, and the ledger is not read.
            from scripts.reporting.raw_gap_quote_audit import audit_raw_gap_quotes

            raw = _raw_ingress_path(data_dir, day)
            baseline = {
                **request,
                "stage": "finished",
                "backtest_completed": False,
                "runtime_replay_completed": False,
                "epoch_audit_completed": False,
                "epoch_audit_partial": False,
                "promotion_eligible": False,
            }
            if raw is None:
                return {
                    **baseline,
                    "state": "blocked",
                    "requested_work_completed": False,
                    "raw_ingress": {
                        "status": "unavailable",
                        "reason": "raw_ingress_archive_missing",
                    },
                }
            output = ROOT / "data/research" / request["id"] / "raw_gap_audit.json"
            if output.exists():
                raise ValueError("raw_gap_existing_result_refused")
            report = audit_raw_gap_quotes(
                tape,
                raw,
                expected_uncompressed_sha256=request["expected_uncompressed_sha256"],
                anchors=request["quote_anchors"],
            )
            write_json(output, report)
            return {
                **baseline,
                "state": "completed",
                "requested_work_completed": True,
                "raw_ingress": report["raw_ingress"],
                "raw_gap_audit_report": "raw_gap_audit.json",
                "epoch_audit": {
                    "session_date_ist": report["session_date_ist"],
                    "source_uncompressed_sha256": report["source_uncompressed_sha256"],
                    "original_writer_integrity_verified": report[
                        "original_writer_integrity_verified"
                    ],
                    "original_epoch_count": report["original_epoch_count"],
                    "analysed_epoch_count": 0,
                    "epochs": [],
                    "raw_gap_epochs": report["raw_gap_epochs"],
                    "raw_gap_quote_anchor_audit": report["raw_gap_quote_anchor_audit"],
                    "raw_run_by_anchor": report["raw_run_by_anchor"],
                    "promotion_eligible": False,
                    "actual_broker_fills_verified": False,
                },
            }
        source_db = data_dir / "trades.db"
        if not source_db.is_file():
            raise ValueError("epoch_audit_canonical_trade_db_missing")
        report = audit_original_session(
            tape,
            source_db,
            expected_uncompressed_sha256=request["expected_uncompressed_sha256"],
            allow_partial_epochs=request.get("allow_partial_epochs") is True,
            **(
                {"quote_anchors": request["quote_anchors"]}
                if "quote_anchors" in request
                else {}
            ),
        )
        output = ROOT / "data/research" / request["id"] / "epoch_audit.json"
        if output.exists():
            raise ValueError("epoch_audit_existing_result_refused")
        write_json(output, report)
        partial = bool(report["unavailable_epochs"])
        raw_evidence = (
            {"raw_ingress": _raw_ingress_proof(data_dir, day)}
            if request.get("verify_raw_ingress") is True
            else {}
        )
        return {
            **request,
            **raw_evidence,
            "state": "partial" if partial else "completed",
            "stage": "finished",
            "requested_work_completed": not partial,
            "backtest_completed": False,
            "runtime_replay_completed": False,
            "epoch_audit_completed": not partial,
            "epoch_audit_partial": partial,
            "epoch_audit_report": "epoch_audit.json",
            "epoch_audit": {
                "session_date_ist": report["session_date_ist"],
                "source_uncompressed_sha256": report["source_uncompressed_sha256"],
                "original_epoch_count": report["original_epoch_count"],
                "analysed_epoch_count": report["analysed_epoch_count"],
                "unavailable_epochs": report["unavailable_epochs"],
                "original_writer_integrity_verified": report[
                    "original_writer_integrity_verified"
                ],
                "journal_same_day_decision_rows": report[
                    "journal_same_day_decision_rows"
                ],
                "journal_assigned_same_epoch_decision_rows": report[
                    "journal_assigned_same_epoch_decision_rows"
                ],
                "journal_excluded_before_canonicalization": report[
                    "journal_excluded_before_canonicalization"
                ],
                "journal_canonicalized_decision_rows": report[
                    "journal_canonicalized_decision_rows"
                ],
                "independent_same_epoch_setups": report[
                    "independent_same_epoch_setups"
                ],
                "grouped_outcomes": report["grouped_outcomes"],
                **(
                    {"quote_anchor_audit": report["quote_anchor_audit"]}
                    if "quote_anchor_audit" in report
                    else {}
                ),
                "epochs": [
                    {
                        "epoch_index": epoch["epoch_index"],
                        "first_observed_ts": epoch.get("first_observed_ts"),
                        "last_observed_ts": epoch.get("last_observed_ts"),
                        "run_id": epoch["run_id"],
                        "archive_sha256": epoch["archive_sha256"],
                        "event_count": epoch["event_count"],
                        "snapshot_count": epoch["snapshot_count"],
                        "selected_quote_context_available": epoch[
                            "selected_quote_context_available"
                        ],
                        "basket_segments": epoch["basket_segments"],
                        "verified_basket_segments": epoch["verified_basket_segments"],
                        "canonical_decision_rows": epoch["canonical_decision_rows"],
                        "canonical_inclusion_funnel": epoch[
                            "canonical_inclusion_funnel"
                        ],
                        "independent_setups": epoch["independent_setups"],
                        "writer_integrity_verified": epoch["writer_integrity_verified"],
                        "full_book_token_verified_ticks": epoch[
                            "full_book_token_verified_ticks"
                        ],
                        "full_book_tick_reasons": epoch["full_book_tick_reasons"],
                        "market_first": {
                            key: value
                            for key, value in epoch.get("market_first", {}).items()
                            if key != "opportunities"
                        },
                    }
                    for epoch in report["epochs"]
                ],
                "actual_broker_fills_verified": False,
                "promotion_eligible": False,
            },
            "live_equivalent": False,
            "promotion_eligible": False,
        }
    if request.get("mode") == "runtime":
        runtime = run_recorded_replays(ROOT, request)
        completed = runtime["state"] == "completed"
        return {
            **request,
            "state": runtime["state"],
            "stage": "finished",
            "backtest_completed": completed,
            "component_backtest_completed": False,
            "runtime_replay_completed": completed,
            "requested_work_completed": completed,
            "backtest_scope": runtime["scope"],
            "runtime_replay": runtime,
            "live_equivalent": False,
        }

    from dotenv import load_dotenv

    load_dotenv(env_file, override=False)
    from scripts.archive_kite_history import (
        archive_history,
        historical_cache_inventory,
        history_universe,
    )
    from scripts.reporting.analyze_completed_trades import (
        build_analysis,
        load_trade_ledger_rows,
    )

    from nifty_scalper_bot.backtesting.strategy_research import (
        run_archived_research,
        run_entry_confirmation_comparison,
        run_orb_comparison,
        run_vwap_comparison,
    )
    from nifty_scalper_bot.config.env_utils import parse_int_env
    from nifty_scalper_bot.config.paths import get_data_dir
    from nifty_scalper_bot.data.rest.zerodha_client import ZerodhaKiteClient
    from nifty_scalper_bot.instruments.active_contracts import (
        resolve_active_nifty_future_from_instruments,
    )

    directory = ROOT / "data/research" / request["id"]
    status = {
        **request,
        "state": "collecting",
        "stage": "history",
        "backtest_completed": False,
        "component_backtest_completed": False,
        "runtime_replay_completed": False,
        "requested_work_completed": False,
    }
    write_json(directory / "status.json", status)
    write_json(ROOT / "data/research/latest.json", status)
    client = ZerodhaKiteClient()
    try:
        selected = load_active_basket()
        ce, pe = selected.get("ce"), selected.get("pe")
        if not ce or not pe:
            raise ValueError("active_option_basket_unavailable")
        rows = client.instruments("NFO")
        future = resolve_active_nifty_future_from_instruments(rows).symbol
        if not future:
            raise ValueError("active_nifty_future_unavailable")
        research_option_cap = parse_int_env(
            os.getenv("RESEARCH_HISTORY_OPTION_CAP"), 32
        )
        archive_symbols = history_universe(
            rows, selected, future, research_option_cap=research_option_cap
        )
        status["historical_contract_selection"] = {
            "scope": "current_master_only_not_past_point_in_time_universe",
            "research_option_cap": research_option_cap,
            "option_symbols_requested": sum(
                symbol.endswith(("CE", "PE")) for symbol in archive_symbols
            ),
            "expired_contracts_recovered": False,
            "historical_quote_depth_available": False,
            "live_basket_cap_unchanged": True,
        }
        coverage = archive_history(
            client,
            archive_symbols,
            date.fromisoformat(request["start"]),
            date.fromisoformat(request["end"]),
            directory / "history",
            cache_dir=get_data_dir() / "historical_archive",
        )
        status["coverage"] = coverage
        retained = historical_cache_inventory(
            get_data_dir() / "historical_archive",
            date.fromisoformat(request["start"]),
            date.fromisoformat(request["end"]),
            stage_dir=directory / "retained_sessions",
        )
        write_json(directory / "historical_cache_inventory.json", retained)
        status["historical_cache_inventory"] = "historical_cache_inventory.json"
        status["historical_synchronized_contract_minutes"] = retained[
            "synchronized_contract_minutes"
        ]
        status["retained_cache_coverage"] = {
            "scope": "verified_retained_pairs_not_full_historical_universe",
            "staged_session_dates": retained["staged_session_dates"],
            "orb_opening_range_ready_staged_session_dates": retained.get(
                "orb_opening_range_ready_staged_session_dates", []
            ),
            "orb_opening_range_incomplete_staged_session_dates": retained.get(
                "orb_opening_range_incomplete_staged_session_dates", []
            ),
            "orb_opening_range_missing_futures_minutes": retained.get(
                "orb_opening_range_missing_futures_minutes", {}
            ),
            "staging_rejections": retained["staging_rejections"],
            "valid_cached_files": retained["valid_cached_files"],
            "corrupt_or_untrusted_files": retained["corrupt_or_untrusted_files"],
            "promotion_eligible": False,
        }
        status["stage"] = "ledger_analysis"
        write_json(directory / "status.json", status)
        write_json(ROOT / "data/research/latest.json", status)
    finally:
        client.close()
    journal = get_data_dir() / "trades.db"
    if journal.is_file():
        try:
            evidence = build_analysis(
                load_trade_ledger_rows(journal),
                block_size=20,
                components=("ORBPro", "SMC", "VWAPPro"),
            )
        except ValueError as exc:
            status["ledger_analysis_blocker"] = safe_error_code(exc)
        else:
            write_json(directory / "completed_trade_analysis.json", evidence)
            status["completed_trade_analysis"] = "completed_trade_analysis.json"
    else:
        status["ledger_analysis_blocker"] = "canonical_trade_journal_unavailable"
    status["stage"] = "strategy_bar_research"
    write_json(directory / "status.json", status)
    write_json(ROOT / "data/research/latest.json", status)
    report = run_archived_research(directory / "history")
    write_json(directory / "strategy_bar_research.json", report)
    # A bounded secondary component replay uses observed cached contract
    # pairs only. It does not reconstruct the unobserved historical ATM basket
    # or execute orders; outcomes cannot promote live strategy parameters.
    status["retained_session_research"] = []
    # Bound CPU and output size while evaluating all five sessions observed
    # in the first retained-history coverage run.
    max_retained_sessions = 5
    status["retained_session_research_deferred"] = max(
        0, len(retained["staged_session_dates"]) - max_retained_sessions
    )
    for session_day in retained["staged_session_dates"][:max_retained_sessions]:
        orb_missing_opening = retained.get(
            "orb_opening_range_missing_futures_minutes", {}
        ).get(session_day)
        orb_opening_complete = orb_missing_opening == 0
        session_report = run_archived_research(
            directory / "retained_sessions" / session_day
        )
        filename = f"retained_component_{session_day}.json"
        write_json(
            directory / filename,
            {
                "scope": "retained_observed_pair_component_research",
                "session_date": session_day,
                "historical_active_universe_proven": False,
                "orb_opening_range_complete": orb_opening_complete,
                "orb_opening_range_missing_futures_minutes": orb_missing_opening,
                "promotion_eligible": False,
                "component_report": session_report,
            },
        )
        status["retained_session_research"].append(
            {
                "session_date": session_day,
                "report": filename,
                "orb_opening_range_complete": orb_opening_complete,
                "orb_opening_range_missing_futures_minutes": orb_missing_opening,
                "promotion_eligible": False,
                "scenarios": [
                    {
                        "slippage_bps_per_side": scenario["slippage_bps_per_side"],
                        "strategies": {
                            name: {
                                "signals_emitted": result["entry_funnel"][
                                    "signals_emitted"
                                ],
                                "resolved_trades": result["metrics"]["trade_count"],
                                "unresolved_trades": result["data_quality"][
                                    "unresolved_exit_count"
                                ],
                                "modeled_net_pnl": result["metrics"]["net_pnl"],
                            }
                            for name, result in scenario["strategies"].items()
                        },
                    }
                    for scenario in session_report["scenarios"]
                ],
            }
        )
        write_json(directory / "status.json", status)
        write_json(ROOT / "data/research/latest.json", status)
    status["stage"] = "orb_comparison"
    write_json(directory / "status.json", status)
    write_json(ROOT / "data/research/latest.json", status)
    comparison = run_orb_comparison(directory / "history")
    write_json(directory / "orb_comparison.json", comparison)
    status["orb_comparison"] = {
        key: value for key, value in comparison.items() if key != "candidates"
    }
    status["orb_comparison"]["candidates"] = [
        {
            **candidate,
            "scenarios": [
                {key: value for key, value in scenario.items() if key != "trades"}
                for scenario in candidate["scenarios"]
            ],
        }
        for candidate in comparison["candidates"]
    ]
    status["stage"] = "vwap_comparison"
    write_json(directory / "status.json", status)
    write_json(ROOT / "data/research/latest.json", status)
    vwap_comparison = run_vwap_comparison(directory / "history")
    write_json(directory / "vwap_comparison.json", vwap_comparison)
    status["vwap_comparison"] = {
        key: value for key, value in vwap_comparison.items() if key != "candidates"
    }
    status["vwap_comparison"]["candidates"] = [
        {
            **candidate,
            "scenarios": [
                {key: value for key, value in scenario.items() if key != "trades"}
                for scenario in candidate["scenarios"]
            ],
        }
        for candidate in vwap_comparison["candidates"]
    ]
    status["stage"] = "entry_confirmation_comparison"
    write_json(directory / "status.json", status)
    write_json(ROOT / "data/research/latest.json", status)
    confirmation = run_entry_confirmation_comparison(directory / "history")
    write_json(directory / "entry_confirmation_comparison.json", confirmation)
    # Candidate payloads contain only metric, funnel and rejection aggregates;
    # no simulated trades, personal data, or execution permissions.
    status["entry_confirmation_comparison"] = confirmation
    run_runtime = request.get("mode", "all") == "all"
    status.update(
        state="collecting" if run_runtime else "completed",
        stage="runtime_replay" if run_runtime else "finished",
        backtest_completed=True,
        component_backtest_completed=True,
        requested_work_completed=not run_runtime,
        backtest_scope=report["scope"],
        live_equivalent=False,
        evidence_label=report["evidence_label"],
        strategy_bar_research="strategy_bar_research.json",
        backtest_coverage=report["coverage"],
        backtest_summary=[
            {
                "slippage_bps_per_side": scenario["slippage_bps_per_side"],
                "strategies": {
                    name: result["metrics"]
                    for name, result in scenario["strategies"].items()
                },
            }
            for scenario in report["scenarios"]
        ],
        explanation=(
            "Completed modeled strategy component bar research plus bounded "
            "ORB/VWAP comparisons; historical ATM selection, depth and full "
            "live-pipeline parity remain unverified. See report assumptions "
            "and limitations."
        ),
    )
    if run_runtime:
        write_json(directory / "status.json", status)
        write_json(ROOT / "data/research/latest.json", status)
        runtime = run_recorded_replays(ROOT, request)
        runtime_completed = runtime["state"] == "completed"
        status.update(
            runtime_replay=runtime,
            runtime_replay_completed=runtime_completed,
            requested_work_completed=runtime_completed,
            state="completed" if runtime_completed else "partial",
            stage="finished",
        )
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--request-id")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if not args.worker:
        path = ROOT / "deploy/research_request.json"
        if not path.is_file():
            return 0
        print(
            json.dumps(
                start_manifest_job(ROOT, json.loads(path.read_text()), wait=True)
            )
        )
        return 0
    # Validate before using an identifier as a path, even for the fixed CLI.
    from nifty_scalper_bot.ops.research_jobs import validate_request

    validate_request({"id": args.request_id})
    directory = ROOT / "data/research" / args.request_id
    request = json.loads((directory / "status.json").read_text())
    try:
        if request.get("mode") not in {"runtime", "epoch_audit"} and (
            args.env_file is None or not args.env_file.is_file()
        ):
            raise FileNotFoundError("operator_env_file_unavailable")
        result = run_worker(request, args.env_file)
    except Exception as exc:
        # Keep successful collection even if a later stage fails.
        previous = json.loads((directory / "status.json").read_text())
        result = {
            **previous,
            "state": "failed",
            "backtest_completed": bool(previous.get("backtest_completed")),
            "component_backtest_completed": bool(
                previous.get("component_backtest_completed")
            ),
            "runtime_replay_completed": False,
            "requested_work_completed": False,
            "error_type": type(exc).__name__,
            "error_code": safe_error_code(exc),
        }
    write_json(directory / "status.json", result)
    write_json(ROOT / "data/research/latest.json", result)
    print(json.dumps(result))
    return 0 if result["state"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
