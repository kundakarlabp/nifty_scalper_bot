"""Purpose: Parse engine journal lines into a compact operator event feed.

Responsibilities:
- parse_event extracts timestamps, event types and structured detail fields.
- deduplicate_events and filter_events prepare bounded event views.
- recent_entry_blocks finds recent selected-contract decisions.
- csv_bytes exports redacted journal text as spreadsheet-safe cells.

Boundaries: Parsed logs are observations, not canonical trade state.
Safety: Keep secrets redacted and preserve distinctions for hard errors.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import datetime
from zoneinfo import ZoneInfo

SECRET = re.compile(
    r"(?i)(api[_ -]?key|api[_ -]?secret|access[_ -]?token|"
    r"request[_ -]?token|password)\s*[:=]\s*\S+"
)

IST = ZoneInfo("Asia/Kolkata")
STAMP = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} IST)\]")
FIELD = re.compile(r"\b([a-zA-Z][a-zA-Z0-9_]*)=([^\s,}]+)")
TRACE = re.compile(r"\btrace_id=([^\s,}]+)")
RESULT = re.compile(r"\baccepted=([^\s]+).*?\breason=([^\s]+)")
BASE_COLUMNS = ["timestamp_ist", "type", "message"]
DETAIL_COLUMNS = [
    "event",
    "symbol",
    "reason",
    "source",
    "attempt",
    "required_bars",
    "rows",
    "incoming_ts",
    "last_ts",
    "blocker",
    "failure_reason",
    "trace_id",
    "accepted",
    "stage",
    "final_block",
]
HISTORY_DIAGNOSTICS = {"CANONICAL_HISTORY_RESULT", "RUNNER_HISTORY_SYNC_RESULT"}
EXPECTED_REJECTIONS = {
    "CANDIDATE_REJECTED",
    "SIGNAL_REJECTED",
    "SIGNAL_EXECUTION_RESULT",
    "ORDER_READINESS_REJECTED",
    "STRATEGY_NO_VOTE",
    "NO_COMBINED_SIGNAL",
}
HARD_ERRORS = {
    "TRACEBACK",
    "CRITICAL",
    "UNHANDLED EXCEPTION",
    "RUNNER_ON_TICK_ERROR",
    "ORDER_FAILED",
    "STARTUP_FAILED",
    "HANDLER CRASHED",
    "FATAL",
    "IMPORTERROR",
    "MEMORYERROR",
    "BROKER_AUTH_INVALID",
}
BENIGN = {
    "HEARTBEAT",
    "TELEGRAM_POLLING",
    "NO SIGNAL",
    "MARKET CLOSED",
    "OUTSIDE SESSION",
    "INDICATOR_HISTORY_READY",
    "INDICATOR_HISTORY_RESEEDED",
    "INDICATOR_WARMUP",
    "INDICATOR_HISTORY_MISSING_OFFMARKET",
}
EVENT_WORDS = {
    "SIGNAL",
    "ORDER",
    "FILLED",
    "ENTRY",
    "EXIT",
    "TARGET",
    "STOP",
    "PNL",
    "POSITION",
    "BROKER",
    "AUTH",
    "READY",
    "BLOCKER",
    "RISK",
    "COOLDOWN",
    "ERROR",
    "FAIL",
    "WARN",
    "DEGRADED",
    "STARTUP",
    "SHUTDOWN",
    "HYDRATION",
    "SUBSCRIPTION",
    "RECONCIL",
    "CONTRACT_SSOT",
    "LIVE_READINESS",
    "CANDIDATE_REJECTED",
    *HISTORY_DIAGNOSTICS,
}
NULLS = {"", "none", "null", "nil", "false", "0", "unknown", "n/a", "na"}
SOFT_HISTORY_ROLES = {"option_context"}
SOFT_HISTORY_FAILURE_REASONS = {"broker_fetch_not_allowed", "source_history_short"}
# Exact diagnostic names take precedence over broad legacy trade keywords.
# The feed is evidence, not a fill ledger.
DECISION_EVENTS = {
    "STRATEGY_BLOCKER_TRACE",
    "RUNNER_NO_TRADE_DECISION",
    "STRATEGY_STATUS_REPORT",
}
DIAGNOSTIC_EVENTS = {
    "PNL_BROKER_DIAGNOSTIC",
    "POSITION_RECONCILE_STARTED",
    "POSITION_RECONCILE_COMPLETED",
}
ORDER_JOURNAL_EVENTS = {
    "ORDER_SUBMITTED",
    "ORDER_FILL_CONFIRMED",
    "ORDER_FILLED",
    "ORDER_REJECTED",
    "ORDER_REJECTED_FATAL",
    "EXIT_ORDER_SUBMITTED",
    "EXIT_ORDER_REJECTED",
    "EXIT_RESCUE_ORDER_SUBMITTED",
    "BRACKET_CLOSED",
}
EVENT_TOKEN = re.compile(r"^[^A-Za-z_]*([A-Z][A-Z0-9_]+)\b")
TRADE_WORDS = {
    "ORDER_SENT",
    "ORDER_PLACED",
    "ORDER_FILLED",
    "FILLED",
    "ENTRY",
    "EXIT",
    "TARGET_HIT",
    "STOP_HIT",
    "STOP_LOSS",
    "PNL",
    "POSITION_OPENED",
    "POSITION_CLOSED",
    "TRADE_ATTEMPT",
}
NON_TRADE_SYSTEM_WORDS = {
    "READINESS",
    "BLOCKER",
    "CANDLE",
    "HEARTBEAT",
    "SUMMARY",
    "SELECTED_OPTION_SUBSCRIPTION_STATE",
    "RUNNER_EVAL_DECISION",
    "NO_TRADE",
    "NO_COMBINED_SIGNAL",
    *HISTORY_DIAGNOSTICS,
}


def fields(message: str) -> dict[str, str]:
    return {key.lower(): value for key, value in FIELD.findall(message)}


def _history_diagnostic(upper: str) -> bool:
    return any(token in upper for token in HISTORY_DIAGNOSTICS)


def _soft_non_gating_history_message(upper: str, values: dict[str, str]) -> bool:
    """Return True for expected non-selected option-context history misses."""

    role = values.get("role", "").strip().lower()
    failure = values.get("failure_reason", "").strip().lower()
    return (
        _history_diagnostic(upper)
        and role in SOFT_HISTORY_ROLES
        and failure in SOFT_HISTORY_FAILURE_REASONS
    )


def _detail_fields(message: str, values: dict[str, str]) -> dict[str, str]:
    details = {key: values[key] for key in DETAIL_COLUMNS if key in values}
    upper = message.upper()
    if "DATA_INTEGRITY_ERROR" in upper and "reason" not in details:
        details["reason"] = "missing_structured_details"
        details.setdefault("source", "journal_message")
    return details


def _fieldnames(rows: list[dict[str, str]]) -> list[str]:
    names = list(BASE_COLUMNS)
    for key in DETAIL_COLUMNS:
        if any(row.get(key) for row in rows):
            names.append(key)
    return names


def _explicit_failure(upper: str, values: dict[str, str]) -> bool:
    if _soft_non_gating_history_message(upper, values):
        return False
    if any(token in upper for token in HARD_ERRORS):
        return True
    if any(token in upper for token in EXPECTED_REJECTIONS):
        return False
    if re.search(r"\b[A-Z0-9_]+_(?:ERROR|FAILED|FAILURE)\b", upper):
        return True
    for key in ("error", "failure_reason"):
        if key in values and values[key].strip().lower() not in NULLS:
            return True
    return False


def parse_event(line: str) -> dict[str, str] | None:
    stamp = STAMP.search(line)
    if not stamp:
        return None
    message = SECRET.sub(r"\1=[REDACTED]", line[stamp.end() :].strip())
    upper = message.upper()
    values = fields(message)
    raw_event = EVENT_TOKEN.match(message)
    event = str(
        values.get("event") or (raw_event.group(1) if raw_event else "")
    ).upper()
    history_diagnostic = _history_diagnostic(upper)
    if _explicit_failure(upper, values):
        kind = "ERROR"
    elif event in DECISION_EVENTS | DIAGNOSTIC_EVENTS:
        kind = "SYSTEM"
    elif event in ORDER_JOURNAL_EVENTS:
        kind = "TRADE"
    else:
        if any(token in upper for token in BENIGN) and not history_diagnostic:
            return None
        if not history_diagnostic and not any(token in upper for token in EVENT_WORDS):
            return None
        if "WARN" in upper or "DEGRADED" in upper:
            kind = "WARNING"
        elif history_diagnostic or any(
            token in upper for token in NON_TRADE_SYSTEM_WORDS
        ):
            kind = "SYSTEM"
        elif any(token in upper for token in TRADE_WORDS):
            kind = "TRADE"
        elif "SIGNAL" in upper or "CANDIDATE_REJECTED" in upper:
            kind = "SIGNAL"
        elif "RISK" in upper or "COOLDOWN" in upper:
            kind = "RISK"
        else:
            kind = "SYSTEM"
    row = {"timestamp_ist": stamp.group(1), "type": kind, "message": message}
    row.update(_detail_fields(message, values))
    if event in DECISION_EVENTS | DIAGNOSTIC_EVENTS | ORDER_JOURNAL_EVENTS:
        row["event"] = event
    return row


def _terminal_key(row: dict[str, str]) -> tuple[str, str] | None:
    message = row.get("message", "")
    if "SIGNAL_EXECUTION_RESULT" not in message:
        return None
    trace = TRACE.search(message)
    if not trace:
        return None
    outcome = RESULT.search(message)
    return trace.group(1), outcome.group(0) if outcome else message


def deduplicate_events(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    terminal_seen: set[tuple[str, str]] = set()
    for row in rows:
        identity = (
            row.get("timestamp_ist", ""),
            row.get("type", ""),
            row.get("message", ""),
        )
        if identity in seen:
            continue
        seen.add(identity)
        terminal = _terminal_key(row)
        if terminal and terminal in terminal_seen:
            continue
        if terminal:
            terminal_seen.add(terminal)
        output.append(row)
    return output


def filter_events(
    rows: list[dict[str, str]], event_type: str, query: str
) -> list[dict[str, str]]:
    result = rows
    if event_type != "ALL":
        result = [row for row in result if row.get("type") == event_type]
    needle = query.strip().lower()
    if needle:
        result = [row for row in result if needle in row.get("message", "").lower()]
    return result


def csv_bytes(rows: list[dict[str, str]]) -> bytes:
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=_fieldnames(rows), extrasaction="ignore")
    writer.writeheader()
    # A journal field is untrusted text when opening CSV in spreadsheet apps.
    writer.writerows(
        {
            key: (
                "'" + value
                if value.lstrip().startswith(("=", "+", "-", "@"))
                or value.startswith(("\t", "\r", "\n"))
                else value
            )
            for key, value in row.items()
        }
        for row in rows
    )
    return target.getvalue().encode("utf-8-sig")


def recent_entry_blocks(
    rows: Iterable[dict[str, str]],
    selected: dict[str, str],
    now: datetime,
) -> list[dict[str, str]]:
    """Find fresh journal evidence for each currently selected contract."""
    by_symbol = {
        selected[key]: key.upper() for key in ("ce", "pe") if selected.get(key)
    }
    latest: dict[str, tuple[datetime, dict[str, str]]] = {}
    for row in rows:
        symbol = row.get("symbol", "")
        if row.get("event") != "STRATEGY_BLOCKER_TRACE" or symbol not in by_symbol:
            continue
        try:
            stamp = datetime.strptime(
                row["timestamp_ist"], "%Y-%m-%d %H:%M:%S IST"
            ).replace(tzinfo=IST)
        except (ValueError, KeyError):
            continue
        reason = row.get("reason", "")
        if not reason or not 0 <= (now - stamp).total_seconds() <= 120:
            continue
        if symbol not in latest or latest[symbol][0] <= stamp:
            latest[symbol] = (stamp, row)
    return [
        {
            "side": by_symbol[symbol],
            "symbol": symbol,
            "stage": row.get("stage", "unknown"),
            "reason": row["reason"],
            "timestamp_ist": row["timestamp_ist"],
        }
        for symbol, (_, row) in sorted(latest.items())
    ]
