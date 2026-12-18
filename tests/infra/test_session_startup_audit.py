"""Regression coverage for conservative session-recovery log summaries."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nifty_scalper_bot.infra.session_startup_audit import audit_session_startups


def line(time: str, event: str) -> str:
    return f"[2026-10-23 {time} IST] {event}"


def test_four_realistic_live_restarts_are_counted_without_claiming_safety() -> None:
    log = "\n".join(
        (
            line("09:49:33", "STARTUP_PHASE phase=create_context"),
            line("09:49:35", "STARTUP_WS_START_DONE"),
            line("09:49:36", "BROKER_ORDER_RECONCILE_OK seen=2"),
            line("09:50:04", "RECONCILE_COMPLETE"),
            line("09:50:04", "STARTUP_MODE_TRANSITION from=DATA_WARMUP to=LIVE_READY"),
            line("10:31:34", "STARTUP_PHASE phase=create_context"),
            line("10:31:36", "STARTUP_WS_START_DONE"),
            line("10:32:05", "RECONCILE_COMPLETE"),
            line("10:32:05", "STARTUP_MODE_TRANSITION from=DATA_WARMUP to=LIVE_READY"),
            line("14:02:50", "STARTUP_PHASE phase=create_context"),
            line("14:02:52", "STARTUP_WS_START_DONE"),
            line("14:03:21", "RECONCILE_COMPLETE"),
            line("14:03:21", "STARTUP_MODE_TRANSITION from=DATA_WARMUP to=LIVE_READY"),
            line("15:12:33", "STARTUP_PHASE phase=create_context"),
            line("15:12:35", "STARTUP_WS_START_DONE"),
            line("15:13:04", "RECONCILE_COMPLETE"),
            line("15:13:04", "STARTUP_MODE_TRANSITION from=DATA_WARMUP to=LIVE_READY"),
        )
    )
    summary = audit_session_startups(log)
    assert summary["observed_startup_count"] == 4
    assert summary["ws_started_count"] == 4
    assert summary["reconcile_complete_count"] == 4
    assert summary["live_ready_count"] == 4
    assert summary["startups_after_0930_count"] == 4
    assert summary["startups_without_live_ready_count"] == 0
    assert summary["observed_repeat_startup_count"] == 3
    assert summary["market_window_startup_count"] == 3
    assert summary["restart_cause"] == "unknown_without_process_and_deployment_events"
    assert summary["first_startup_at_ist"] == "09:49:33"
    assert summary["last_startup_at_ist"] == "15:12:33"
    assert summary["first_live_ready_at_ist"] == "09:50:04"
    assert summary["last_live_ready_at_ist"] == "15:13:04"
    assert summary["opening_window_ready_event_observed"] is False
    assert summary["max_startup_to_ready_seconds"] == 31
    assert summary["protective_stop_verification"] == "not_established_from_log_markers"


def test_missing_recovery_evidence_remains_explicit() -> None:
    summary = audit_session_startups(
        line("10:00:00", "STARTUP_PHASE phase=create_context")
    )
    assert summary["observed_startup_count"] == 1
    assert summary["ws_started_count"] == 0
    assert summary["live_ready_count"] == 0
    assert summary["startups_without_live_ready_count"] == 1
    assert summary["max_startup_to_ready_seconds"] is None
    assert summary["last_live_ready_at_ist"] is None
    assert summary["first_live_ready_at_ist"] is None
    assert summary["opening_window_ready_event_observed"] is False


def test_unrelated_ready_and_invalid_loglines_do_not_fake_recovery() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line("09:20:00", "STARTUP_MODE_TRANSITION to=LIVE_READY"),
                "[not-a-date] STARTUP_PHASE phase=create_context",
                line("09:31:00", "STARTUP_PHASE phase=create_context"),
                line("09:31:03", "LIVE_READY from=DATA_WARMUP"),
                line("09:31:04", "STARTUP_MODE_TRANSITION to=DATA_WARMUP"),
                "api_key=TOP_SECRET_DO_NOT_OUTPUT",
            )
        )
    )
    assert summary["observed_startup_count"] == 1
    assert summary["live_ready_count"] == 1
    assert summary["startups_without_live_ready_count"] == 1
    assert summary["max_startup_to_ready_seconds"] is None
    assert "TOP_SECRET" not in str(summary)


def test_no_logs_means_unknown_evidence_not_success() -> None:
    summary = audit_session_startups("")
    assert summary["observed_startup_count"] == 0
    assert summary["reconcile_complete_count"] == 0
    assert summary["max_startup_to_ready_seconds"] is None
    assert summary["protective_stop_verification"] == "not_established_from_log_markers"


def test_audit_stop_markers_do_not_prove_continuous_protection() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line("09:35:00", "STARTUP_PHASE phase=create_context"),
                line("09:35:31", "EXCHANGE_PROTECTIVE_STOP_ARMED order_id=stop-a"),
                line("09:36:00", "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=stop-a"),
                line("09:37:00", "EXCHANGE_PROTECTIVE_STOP_NOT_ARMED"),
                line("10:00:00", "EXCHANGE_PROTECTIVE_STOP_RATCHET_CONFIRMED"),
                line("14:59:00", "STARTUP_PHASE phase=create_context"),
                line("15:12:33", "STARTUP_PHASE phase=create_context"),
                "access_token=SECRET_MUST_NOT_LEAK",
            )
        )
    )
    assert summary["stop_armed_event_count"] == 1
    assert summary["stop_unverified_event_count"] == 1
    assert summary["stop_not_armed_event_count"] == 1
    assert summary["stop_ratchet_confirmed_event_count"] == 1
    assert summary["observed_repeat_startup_count"] == 2
    assert summary["market_window_startup_count"] == 2
    assert summary["protective_stop_verification"] == "not_established_from_log_markers"
    assert summary["restart_cause"] == "unknown_without_process_and_deployment_events"
    assert "SECRET_MUST_NOT_LEAK" not in str(summary)


def test_stop_warning_recovered_by_same_order_broker_proof() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line(
                    "13:58:55",
                    "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=stop-a "
                    "status=MODIFY PENDING reason=broker_stop_status_unverified",
                ),
                line(
                    "13:58:55",
                    "EXCHANGE_PROTECTIVE_STOP_RECONCILED order_id=stop-a "
                    "prior_reason=broker_stop_status_unverified",
                ),
                line("13:59:03", "EXCHANGE_PROTECTIVE_STOP_FILLED order_id=stop-a"),
            )
        )
    )
    assert summary["stop_unverified_event_count"] == 1
    assert summary["stop_unverified_reconciled_event_count"] == 1
    assert summary["stop_unverified_unresolved_event_count"] == 0
    assert summary["stop_unverified_max_observed_recovery_seconds"] == 0
    assert summary["stop_warning_resolution"] == "all_warnings_reconciled_in_log"
    assert "stop-a" not in str(summary)
    assert summary["protective_stop_verification"] == (
        "not_established_from_log_markers"
    )


def test_unrelated_or_earlier_stop_proof_cannot_clear_warning() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line("10:00:00", "EXCHANGE_PROTECTIVE_STOP_RECONCILED order_id=stop-a"),
                line("10:00:05", "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=stop-a"),
                line("10:00:06", "EXCHANGE_PROTECTIVE_STOP_RECONCILED order_id=stop-b"),
            )
        )
    )
    assert summary["stop_unverified_event_count"] == 1
    assert summary["stop_unverified_reconciled_event_count"] == 0
    assert summary["stop_unverified_unresolved_event_count"] == 1
    assert summary["stop_warning_resolution"] == "unresolved_warning_in_log"


def test_delayed_recovery_counts_lag_and_new_warning_stays_unresolved() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line("11:00:00", "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=stop-a"),
                line("11:00:04", "EXCHANGE_PROTECTIVE_STOP_RECONCILED order_id=stop-a"),
                line("11:00:09", "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=stop-a"),
                line("11:00:10", "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED status=UNKNOWN"),
            )
        )
    )
    assert summary["stop_unverified_event_count"] == 3
    assert summary["stop_unverified_reconciled_event_count"] == 1
    assert summary["stop_unverified_unresolved_event_count"] == 2
    assert summary["stop_unverified_max_observed_recovery_seconds"] == 4


def test_opening_window_ready_marker_is_observed_not_uptime_proof() -> None:
    # An earlier READY event can be observed even when its startup marker
    # was outside the 09:15 archive window. Do not invent an uptime interval.
    summary = audit_session_startups(
        "\n".join(
            (
                line("09:34:00", "STARTUP_PHASE phase=create_context"),
                line("09:34:31", "STARTUP_MODE_TRANSITION to=LIVE_READY"),
                line("09:16:40", "STARTUP_MODE_TRANSITION to=LIVE_READY"),
            )
        )
    )
    assert summary["first_live_ready_at_ist"] == "09:16:40"
    assert summary["last_live_ready_at_ist"] == "09:34:31"
    assert summary["opening_window_ready_event_observed"] is True
    assert summary["startups_without_live_ready_count"] == 0


def test_ready_after_opening_window_does_not_imply_morning_coverage() -> None:
    summary = audit_session_startups(
        "\n".join(
            (
                line("14:15:56", "STARTUP_PHASE phase=create_context"),
                line("14:16:29", "STARTUP_MODE_TRANSITION to=LIVE_READY"),
            )
        )
    )
    assert summary["first_live_ready_at_ist"] == "14:16:29"
    assert summary["opening_window_ready_event_observed"] is False
    assert summary["max_startup_to_ready_seconds"] == 33


def test_runtime_arming_is_distinct_from_startup_transition() -> None:
    checklist = (
        "LIVE_VALIDATION_CHECKLIST live_mode=True market_open=True "
        "evaluation_ready=True execution_ready=True broker_auth_ok=True "
        "broker_balance_ok=True emergency_clear=True risk_green=True "
        "live_orders_armed=True"
    )
    summary = audit_session_startups(
        "\n".join(
            (
                line("08:56:12", "STARTUP_PHASE phase=create_context"),
                line("08:56:42", "STARTUP_MODE_TRANSITION to=EVALUATION_READY"),
                line(
                    "09:14:59",
                    checklist.replace("market_open=True", "market_open=False"),
                ),
                line(
                    "09:15:00",
                    checklist.replace("execution_ready=True", "execution_ready=False"),
                ),
                line("09:15:00", checklist),
                line("09:16:00", checklist + " live_orders_armed=False"),
                line("09:17:00", checklist.replace("broker_auth_ok=True ", "")),
                line("10:03:00", checklist),
                line("15:18:55", "STARTUP_MODE_TRANSITION to=LIVE_READY"),
            )
        )
    )
    assert summary["live_ready_count"] == 1
    assert summary["first_live_ready_at_ist"] == "15:18:55"
    assert summary["opening_window_ready_event_observed"] is False
    assert summary["runtime_armed_checklist_count"] == 2
    assert summary["first_runtime_armed_at_ist"] == "09:15:00"
    assert summary["last_runtime_armed_at_ist"] == "10:03:00"
    assert summary["opening_window_runtime_armed_observed"] is True


def test_missing_armed_checklists_remain_unobserved() -> None:
    summary = audit_session_startups(
        line("09:16:00", "STARTUP_MODE_TRANSITION to=LIVE_READY")
    )
    assert summary["opening_window_ready_event_observed"] is True
    assert summary["runtime_armed_checklist_count"] == 0
    assert summary["first_runtime_armed_at_ist"] is None
    assert summary["last_runtime_armed_at_ist"] is None
    assert summary["opening_window_runtime_armed_observed"] is False


def test_archive_receiver_retains_optional_runtime_armed_fields(tmp_path: Path) -> None:
    """Execute the real TypeScript sanitizer with Node's native type stripping."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable for the Edge Function contract test")
    root = Path(__file__).resolve().parents[2]
    source = (root / "supabase/functions/nifty-log-archive-ingest/index.ts").read_text(
        encoding="utf-8"
    )
    # Isolate the actual pure validator; never start Deno or send an HTTP request.
    validator = source.split("function cleanStartupAudit(", 1)[1].split(
        "// Status-only publication", 1
    )[0]
    program = "function cleanStartupAudit(" + validator + """
const payload = JSON.parse(process.argv[2]);
const fields = [
  'runtime_armed_checklist_count', 'first_runtime_armed_at_ist',
  'last_runtime_armed_at_ist', 'opening_window_runtime_armed_observed',
];
const old = {...payload};
for (const key of fields) delete old[key];
const malformed = [
  {...payload, runtime_armed_checklist_count: -1},
  {...payload, first_runtime_armed_at_ist: '25:00:00'},
  {...payload, last_runtime_armed_at_ist: 9},
  {...payload, opening_window_runtime_armed_observed: 'true'},
];
console.log(JSON.stringify([
  cleanStartupAudit(payload), cleanStartupAudit(old),
  ...malformed.map(cleanStartupAudit),
]));
"""
    script = tmp_path / "archive_contract.mts"
    script.write_text(program, encoding="utf-8")
    payload = audit_session_startups(
        line(
            "09:15:15",
            "LIVE_VALIDATION_CHECKLIST live_mode=True market_open=True "
            "evaluation_ready=True execution_ready=True broker_auth_ok=True "
            "broker_balance_ok=True emergency_clear=True risk_green=True "
            "live_orders_armed=True",
        )
    )
    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            str(script),
            json.dumps(payload),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if "bad option: --experimental-strip-types" in result.stderr:
        pytest.skip("Node version lacks native TypeScript support")
    assert result.returncode == 0, result.stderr
    current, legacy, *invalid = json.loads(result.stdout)
    for key in (
        "runtime_armed_checklist_count",
        "first_runtime_armed_at_ist",
        "last_runtime_armed_at_ist",
        "opening_window_runtime_armed_observed",
    ):
        assert current[key] == payload[key]
        assert key not in legacy
    assert invalid == [None] * 4
