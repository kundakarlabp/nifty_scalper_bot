"""Isolated, resource-bounded research jobs and recorded-feed replay.

Responsibilities: Manage single-flight collection and credential-free historical
replay, date-pin completed sessions, partition genuine process epochs, and admit
pinned SHADOW-only original-tape audits (including explicit partial epochs and
bounded predeclared quote anchors)
and runtime replay launches
strictly outside market hours. A bounded manifest queue advances one exact
pinned request per poll through the same single-flight worker; terminal child
results are retained and published separately. Archive maintenance uses the same
nonblocking launch lock and checks transient worker state before source changes.
run_recorded_replays accepts explicit offline archive and report directories or
uses the existing host defaults. It supports captured-config, paired exits,
local-range and directional VOLATILE VWAP, adaptive continuation distance,
local anchor,
TCB and OFI recovery research
on the host's existing tape and retains paired timeout scope.
Reserve the full per-epoch ceiling for tape-sized range and distance runs.
It marks unverifiable epochs unavailable and can replay independently verified epochs.
Date-pinned captured baselines can select original epoch numbers for a bounded
25 bps replay; excluded or missing requested epochs never count as completed.
Original epoch identities survive gap exclusions in reports and deferred work.
A raw-gap-only request pins an original tape and fixed quote clocks; never
replays normalized strategy state or changes its fidelity classification.
read_status recovers source-pinned timely-only quote evidence and complete
per-epoch cost sums from retained terminal original-tape audit reports, plus
bounded readiness and evaluation evidence from terminal
paired directional-volatility, local-anchor, adaptive-distance and TCB reports,
including partially completed jobs and failed comparisons. Baseline metrics
require completed votes.
Safety: Never import live application entrypoints, send broker orders, invent
missing quotes or treat an invalid replay as a successful backtest.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

_COMPONENT_WORKER_BUDGET_SECONDS = 3600
_RUNTIME_REPLAY_BUDGET_SECONDS = 1500
PAIRED_EPOCH_MAX_SECONDS = 7200
_RUNTIME_REPLAY_REPORT_GRACE_SECONDS = 30
_MAX_REPLAY_EPOCHS = 16
_WORKER_WAIT_GRACE_SECONDS = 300
_WORKER_TERMINATION_GRACE_SECONDS = 10
_SYSTEMD_RESEARCH_UNIT = "niftybot-research-worker.service"
_SYSTEMD_BUSY_STATES = {"active", "activating", "reloading", "deactivating"}


def _require_research_offmarket(
    moment: datetime, request: dict[str, Any], *, label: str
) -> None:
    """Reserve the entire bounded worker lifetime before 05:00 IST."""
    if moment.tzinfo is None:
        raise ValueError(f"{label}_timezone_required")
    local = moment.astimezone(IST)
    if 5 <= local.hour < 17:
        raise ValueError(f"{label}_off_market_only")
    next_protected_start = local.replace(hour=5, minute=0, second=0, microsecond=0)
    if local.hour >= 17:
        next_protected_start += timedelta(days=1)
    # Include the systemd worker's termination grace and a 5-minute buffer.
    budget_seconds = _worker_wait_timeout_seconds(request) + 300
    if (next_protected_start - local).total_seconds() <= budget_seconds:
        raise ValueError(f"{label}_insufficient_offmarket_budget")


def require_epoch_audit_offmarket(moment: datetime) -> None:
    """Keep original-tape audits outside the protected production window."""
    _require_research_offmarket(moment, {"mode": "epoch_audit"}, label="epoch_audit")


_MAX_QUOTE_ANCHORS = 24


def normalize_quote_anchors(value: Any) -> list[dict[str, str]]:
    """Validate a fixed bounded set of session-local clocks and option sides."""
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_QUOTE_ANCHORS:
        raise ValueError("invalid_quote_anchors")
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"time", "side"}:
            raise ValueError("invalid_quote_anchor")
        clock, side = item["time"], item["side"]
        if (
            not isinstance(clock, str)
            or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]", clock)
            is None
            or not "09:15:00" <= clock < "15:30:00"
            or not isinstance(side, str)
            or side not in {"CE", "PE"}
            or (clock, side) in seen
        ):
            raise ValueError("invalid_quote_anchor")
        seen.add((clock, side))
    return [{"time": clock, "side": side} for clock, side in sorted(seen)]


def validate_request(
    payload: dict[str, Any],
    *,
    today: date | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Accept bounded, dated offline requests; never commands or arbitrary paths."""
    allowed = {
        "id",
        "days",
        "mode",
        "session_date",
        "profile",
        "expected_uncompressed_sha256",
        "epoch_indexes",
        "allow_partial_epochs",
        "verify_raw_ingress",
        "quote_anchors",
        "raw_gap_only",
    }
    if set(payload) - allowed:
        raise ValueError("Unsupported research request field")
    job_id = payload.get("id")
    days = payload.get("days", 30)
    mode = payload.get("mode", "all")
    profile = payload.get("profile", "paired_adaptive")
    if mode not in {"all", "components", "runtime", "epoch_audit"}:
        raise ValueError("unsupported research mode")
    if profile not in {
        "paired_adaptive",
        "captured_baseline",
        "paired_local_range",
        "paired_directional_volatile",
        "paired_trend_compression",
        "paired_vwap_adaptive_distance",
        "paired_vwap_local_anchor",
        "paired_ofi_recovery",
    }:
        raise ValueError("unsupported research replay profile")
    if profile != "paired_adaptive" and mode != "runtime":
        raise ValueError("captured_baseline_requires_runtime_mode")
    if not isinstance(job_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
        raise ValueError("Invalid request id")
    if type(days) is not int or not 1 <= days <= 90:
        raise ValueError("days must be an integer from 1 to 90")
    clock = now or datetime.now(IST)
    if clock.tzinfo is None:
        raise ValueError("research_request_clock_requires_timezone")
    local_now = clock.astimezone(IST)
    current_date = today or local_now.date()
    pinned = payload.get("session_date")
    source_digest = payload.get("expected_uncompressed_sha256")
    allow_partial_epochs = payload.get("allow_partial_epochs", False)
    verify_raw_ingress = payload.get("verify_raw_ingress", False)
    if "verify_raw_ingress" in payload and (
        type(verify_raw_ingress) is not bool or mode != "epoch_audit"
    ):
        raise ValueError("raw_ingress_only_valid_for_epoch_audit")
    if "allow_partial_epochs" in payload and (
        type(allow_partial_epochs) is not bool or mode != "epoch_audit"
    ):
        raise ValueError("partial_epochs_only_valid_for_epoch_audit")
    if "quote_anchors" in payload and mode != "epoch_audit":
        raise ValueError("quote_anchors_only_valid_for_epoch_audit")
    raw_gap_only = payload.get("raw_gap_only", False)
    if "raw_gap_only" in payload and (
        type(raw_gap_only) is not bool
        or not raw_gap_only
        or mode != "epoch_audit"
        or verify_raw_ingress is not True
        or allow_partial_epochs is not True
        or "quote_anchors" not in payload
    ):
        raise ValueError("raw_gap_requires_pinned_partial_quote_anchors")

    if mode == "epoch_audit":
        if days != 1 or pinned is None or "profile" in payload:
            raise ValueError("epoch_audit_requires_one_pinned_day")
        if (
            type(source_digest) is not str
            or re.fullmatch(r"[a-fA-F0-9]{64}", source_digest) is None
        ):
            raise ValueError("epoch_audit_requires_source_sha256")
        # The same guard runs again in the independent worker.
        require_epoch_audit_offmarket(local_now)
    elif source_digest is not None:
        raise ValueError("source_digest_only_valid_for_epoch_audit")
    if pinned is not None:
        if mode not in {"runtime", "epoch_audit"} or days != 1:
            raise ValueError("pinned_session_requires_one_day_runtime")
        if not isinstance(pinned, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", pinned
        ):
            raise ValueError("invalid_replay_session_date")
        try:
            end = date.fromisoformat(pinned)
        except ValueError as exc:
            raise ValueError("invalid_replay_session_date") from exc
        if end > current_date or end < current_date - timedelta(days=89):
            raise ValueError("replay_session_date_out_of_range")
        if end == current_date and local_now.hour < 16:
            raise ValueError("replay_same_day_requires_post_close")
    else:
        end = current_date - timedelta(days=1)
    epoch_indexes = payload.get("epoch_indexes")
    if profile == "paired_local_range" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("local_range_requires_pinned_epoch_selection")
    if profile == "paired_directional_volatile" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("directional_volatile_requires_pinned_epoch_selection")
    if profile == "paired_trend_compression" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("trend_compression_requires_pinned_epoch_selection")
    if profile == "paired_vwap_adaptive_distance" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("vwap_distance_requires_pinned_epoch_selection")
    if profile == "paired_vwap_local_anchor" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("vwap_local_anchor_requires_pinned_epoch_selection")
    if profile == "paired_ofi_recovery" and (
        pinned is None or mode != "runtime" or "epoch_indexes" not in payload
    ):
        raise ValueError("ofi_recovery_requires_pinned_epoch_selection")
    if "epoch_indexes" in payload:
        if (
            pinned is None
            or mode != "runtime"
            or profile
            not in {
                "captured_baseline",
                "paired_local_range",
                "paired_directional_volatile",
                "paired_trend_compression",
                "paired_vwap_adaptive_distance",
                "paired_vwap_local_anchor",
                "paired_ofi_recovery",
            }
        ):
            raise ValueError("epoch_selection_requires_pinned_captured_baseline")
        if (
            not isinstance(epoch_indexes, list)
            or not 1 <= len(epoch_indexes) <= 2
            or any(
                type(index) is not int or not 1 <= index <= _MAX_REPLAY_EPOCHS
                for index in epoch_indexes
            )
            or len(set(epoch_indexes)) != len(epoch_indexes)
        ):
            raise ValueError("invalid_replay_epoch_selection")
    request: dict[str, Any] = {
        "id": job_id,
        "days": days,
        "mode": mode,
        "start": (end - timedelta(days=days - 1)).isoformat(),
        "end": end.isoformat(),
    }
    if pinned is not None:
        request["session_date"] = end.isoformat()
    if "profile" in payload:
        request["profile"] = profile
    if epoch_indexes is not None:
        request["epoch_indexes"] = sorted(epoch_indexes)
    if mode == "epoch_audit":
        if not isinstance(source_digest, str):
            raise ValueError("epoch_audit_requires_source_sha256")
        request["expected_uncompressed_sha256"] = source_digest.lower()
        if allow_partial_epochs:
            request["allow_partial_epochs"] = True
        if verify_raw_ingress:
            request["verify_raw_ingress"] = True
        if "quote_anchors" in payload:
            request["quote_anchors"] = normalize_quote_anchors(payload["quote_anchors"])
        if raw_gap_only:
            request["raw_gap_only"] = True
    return request


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def _runtime_budget_seconds(request: dict[str, Any], *, per_epoch: bool = False) -> int:
    """Reserve the worst case before partitioning the selected tape."""
    if (
        request.get("mode") == "runtime"
        and request.get("profile")
        in {"paired_local_range", "paired_vwap_adaptive_distance"}
        and len(request.get("epoch_indexes") or ()) in {1, 2}
    ):
        count = 1 if per_epoch else len(request["epoch_indexes"])
        return count * PAIRED_EPOCH_MAX_SECONDS
    return _RUNTIME_REPLAY_BUDGET_SECONDS


def _worker_wait_timeout_seconds(request: dict[str, Any]) -> int:
    """Return a bounded parent wait budget aligned with requested research work."""

    mode = str(request.get("mode") or "all")
    if mode == "epoch_audit":
        return _COMPONENT_WORKER_BUDGET_SECONDS + _WORKER_WAIT_GRACE_SECONDS
    if mode == "runtime":
        return _runtime_budget_seconds(request) + _WORKER_WAIT_GRACE_SECONDS
    if mode == "components":
        return _COMPONENT_WORKER_BUDGET_SECONDS + _WORKER_WAIT_GRACE_SECONDS
    return (
        _COMPONENT_WORKER_BUDGET_SECONDS
        + _RUNTIME_REPLAY_BUDGET_SECONDS
        + _WORKER_WAIT_GRACE_SECONDS
    )


def _read_job_status(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return dict(fallback)
    return value if isinstance(value, dict) else dict(fallback)


def _terminate_worker(process: Any) -> None:
    """Stop the isolated worker and its replay subprocesses after a hard timeout."""

    pid = getattr(process, "pid", None)
    if isinstance(pid, int) and pid > 0:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            process.kill()
            process.wait()
            return
        try:
            process.wait(timeout=_WORKER_TERMINATION_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait()
            return
    process.kill()
    process.wait()


def _same_request_definition(existing: dict[str, Any], request: dict[str, Any]) -> bool:
    """Keep immutable job IDs bound to one mode and requested duration."""

    identity = ("id", "days", "mode")
    if not all(existing.get(key) == request.get(key) for key in identity):
        return False
    special = (
        "session_date",
        "profile",
        "expected_uncompressed_sha256",
        "epoch_indexes",
        "allow_partial_epochs",
        "verify_raw_ingress",
        "quote_anchors",
        "raw_gap_only",
    )
    if any(key in existing or key in request for key in special):
        if not all(existing.get(key) == request.get(key) for key in special):
            return False
        if request.get("session_date") is not None:
            return all(
                existing.get(key) == request.get(key) for key in ("start", "end")
            )
    # Rolling requests resolve their dates once; polling tomorrow is not a
    # new job. Explicit pinned dates and source digests remain immutable.
    return True


_MAX_EPOCH_AUDIT_QUEUE = 7
_EPOCH_TERMINAL_STATES = {"completed", "partial", "failed", "blocked"}


def _manifest_epoch_queue(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Check the fixed queue envelope before resolving any child status path."""
    if not isinstance(payload, dict):
        raise ValueError("research_manifest_invalid")
    if "epoch_audit_queue" not in payload:
        return None
    rows = payload["epoch_audit_queue"]
    if (
        set(payload) != {"epoch_audit_queue"}
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= _MAX_EPOCH_AUDIT_QUEUE
    ):
        raise ValueError("epoch_audit_queue_invalid")
    ids: set[str] = set()
    days: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("epoch_audit_queue_invalid")
        job_id = item.get("id")
        day = item.get("session_date")
        digest = item.get("expected_uncompressed_sha256")
        if (
            set(item)
            - {
                "id",
                "days",
                "mode",
                "session_date",
                "expected_uncompressed_sha256",
                "allow_partial_epochs",
                "verify_raw_ingress",
                "quote_anchors",
                "raw_gap_only",
            }
            or item.get("mode") != "epoch_audit"
            or type(item.get("days")) is not int
            or item["days"] != 1
            or not isinstance(job_id, str)
            or re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id) is None
            or not isinstance(day, str)
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) is None
            or not isinstance(digest, str)
            or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None
            or type(item.get("allow_partial_epochs", False)) is not bool
            or type(item.get("verify_raw_ingress", False)) is not bool
            or (
                "raw_gap_only" in item
                and (
                    item.get("raw_gap_only") is not True
                    or item.get("allow_partial_epochs") is not True
                    or item.get("verify_raw_ingress") is not True
                    or "quote_anchors" not in item
                )
            )
            or job_id in ids
            or day in days
        ):
            raise ValueError("epoch_audit_queue_invalid")
        date.fromisoformat(day)
        if "quote_anchors" in item:
            normalize_quote_anchors(item["quote_anchors"])
        ids.add(job_id)
        days.add(day)
    return rows


def start_manifest_job(
    root: Path, payload: dict[str, Any], *, wait: bool = False
) -> dict[str, Any]:
    """Advance one fixed, source-pinned child; never rerun a terminal request."""
    queue = _manifest_epoch_queue(payload)
    if queue is None:
        return start_job(root, payload, wait=True) if wait else start_job(root, payload)

    # Validate every child, including the off-market clock, before any launch.
    # The existing single-flight lock, launcher and worker recheck still apply.
    validated = [validate_request(item) for item in queue]
    existing_children: list[dict[str, Any]] = []
    for request in validated:
        status_file = root / "data/research" / request["id"] / "status.json"
        existing = _read_job_status(status_file, {})
        if status_file.exists() and not _same_request_definition(existing, request):
            raise ValueError("research_request_id_conflict")
        existing_children.append(existing)

    for item, existing in zip(queue, existing_children):
        if existing.get("state") not in _EPOCH_TERMINAL_STATES:
            return start_job(root, item, wait=wait)

    states = [existing["state"] for existing in existing_children]
    complete = all(state == "completed" for state in states)
    return {
        "state": (
            "completed"
            if complete
            else (
                "partial"
                if any(state in {"completed", "partial"} for state in states)
                else "failed"
            )
        ),
        "requested_work_completed": complete,
        "backtest_completed": False,
        "runtime_replay_completed": False,
        "promotion_eligible": False,
        "queue_results": [
            {"id": item["id"], "session_date": item["session_date"], "state": state}
            for item, state in zip(queue, states)
        ],
    }


def read_manifest_epoch_statuses(root: Path) -> list[dict[str, Any]]:
    """Return retained exact child statuses for publication; never launch work."""
    try:
        payload = json.loads((root / "deploy/research_request.json").read_text())
        queue = _manifest_epoch_queue(payload)
    except (OSError, ValueError, TypeError):
        return []
    result: list[dict[str, Any]] = []
    for item in queue or []:
        path = root / "data/research" / item["id"] / "status.json"
        status = _read_job_status(path, {})
        expected = {
            "id": item["id"],
            "days": 1,
            "mode": "epoch_audit",
            "session_date": item["session_date"],
            "start": item["session_date"],
            "end": item["session_date"],
            "expected_uncompressed_sha256": item[
                "expected_uncompressed_sha256"
            ].lower(),
        }
        if item.get("allow_partial_epochs") is True:
            expected["allow_partial_epochs"] = True
        if item.get("verify_raw_ingress") is True:
            expected["verify_raw_ingress"] = True
        if "quote_anchors" in item:
            expected["quote_anchors"] = normalize_quote_anchors(item["quote_anchors"])
        if item.get("raw_gap_only") is True:
            expected["raw_gap_only"] = True
        if (
            not _same_request_definition(status, expected)
            or status.get("state") is None
        ):
            continue
        _recover_retained_epoch_evidence(root, status)
        result.append(status)
    return result


def _launcher_mode() -> str:
    """Keep production research outside restartable application cgroups."""

    platform = (os.getenv("DEPLOYMENT_PLATFORM", "") or "").strip().lower()
    if platform == "aws_lightsail":
        return "systemd"
    return (os.getenv("BOT_RESEARCH_LAUNCHER", "direct") or "direct").strip().lower()


def _current_revision(root: Path) -> str:
    """Return the checked-out revision for research provenance, when available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = (result.stdout or "").strip()
    if result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{7,64}", value):
        return value
    return "unknown"


def _systemd_unit_state() -> str | None:
    """Return transient worker state; None means launcher state is unavailable."""

    try:
        result = subprocess.run(
            [
                "systemctl",
                "show",
                _SYSTEMD_RESEARCH_UNIT,
                "--property=LoadState",
                "--property=ActiveState",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    properties = {}
    for line in (result.stdout or "").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            properties[key.strip()] = value.strip()
    if properties.get("LoadState") == "not-found":
        return "inactive"
    state = properties.get("ActiveState")
    return state or None


@contextmanager
def archive_maintenance_guard(root: Path) -> Iterator[bool]:
    """Exclude direct/systemd workers and new launches during tape maintenance."""
    import fcntl

    directory = root / "data/research"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        lock = (directory / "worker.lock").open("a")
    except OSError:
        yield False
        return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        if _launcher_mode() == "systemd" and _systemd_unit_state() not in {
            "inactive",
            "failed",
        }:
            yield False
            return
        yield True


def _configured_epoch_data_dir(root: Path, env_file: str) -> Path:
    """Pass only the operator's canonical DATA_DIR, never broker credentials."""
    configured = os.environ.get("DATA_DIR", "").strip()
    protected_file = Path(env_file)
    if protected_file.is_file():
        try:
            with protected_file.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line.startswith("DATA_DIR="):
                        configured = line.partition("=")[2].strip()
        except OSError as exc:
            raise ValueError("epoch_audit_data_dir_unreadable") from exc
    if configured.startswith(("'", '"')) and configured[-1:] == configured[0]:
        configured = configured[1:-1]
    if any(ch in configured for ch in ("\x00", "\r", "\n", "$", "`")):
        raise ValueError("epoch_audit_data_dir_invalid")
    if not configured:
        return (root / "data").resolve()
    location = Path(configured).expanduser()
    if not location.is_absolute():
        raise ValueError("epoch_audit_data_dir_not_absolute")
    return location.resolve()


def _launch_systemd_worker(
    root: Path,
    request: dict[str, Any],
    *,
    interpreter: Path,
    env_file: str,
) -> None:
    """Launch the fixed worker in an independent transient systemd service."""

    timeout = _worker_wait_timeout_seconds(request)
    extra_env = (
        [f"--setenv=DATA_DIR={_configured_epoch_data_dir(root, env_file)}"]
        if request.get("mode") == "epoch_audit"
        else []
    )
    command = [
        "sudo",
        "-n",
        "systemd-run",
        f"--unit={_SYSTEMD_RESEARCH_UNIT}",
        "--collect",
        "--service-type=exec",
        f"--uid={os.getuid()}",
        f"--gid={os.getgid()}",
        f"--working-directory={root}",
        "--nice=10",
        f"--property=RuntimeMaxSec={timeout}s",
        "--property=CPUWeight=5",
        "--property=IOWeight=10",
        "--property=OOMScoreAdjust=500",
        "--property=KillMode=control-group",
        "--setenv=ENABLE_LIVE=false",
        "--setenv=ENABLE_LIVE_TRADING=false",
        "--setenv=ORDERS__ENABLE_LIVE=false",
        "--setenv=EXECUTION_MODE=SHADOW",
        "--setenv=PAPER_MODE=true",
        "--setenv=SHADOW_MODE=true",
        "--setenv=SUPABASE_TRADE_REPLICATION_ENABLED=false",
        "--setenv=SUPABASE_LOG_ARCHIVE_ENABLED=false",
        f"--setenv=PYTHONPATH={root / 'src'}:{root}",
        *extra_env,
        str(interpreter),
        str(root / "scripts/run_research_job.py"),
        "--worker",
        "--request-id",
        str(request["id"]),
        "--env-file",
        env_file,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError("research_systemd_launch_failed") from exc
    if result.returncode != 0:
        raise OSError("research_systemd_launch_failed")


@lru_cache(maxsize=16)
def _read_vwap_arm_summary(path: Path, _mtime_ns: int, size: int) -> dict[str, Any]:
    """Read one retained report once per file version; never export raw rows."""
    if not 0 < size <= 2 * 1024 * 1024:
        return {}
    try:
        with path.open("rb") as handle:
            raw = handle.read(size + 1)
        if len(raw) != size:
            return {}
        report = json.loads(raw)
    except (OSError, ValueError):
        return {}
    if not isinstance(report, dict):
        return {}
    runner = report.get("runner_status")
    if not isinstance(runner, dict):
        return {}
    evaluations = runner.get("completed_strategy_evaluations_total")
    rejections = runner.get("no_vote_reason_counts_by_strategy_total")
    if not isinstance(evaluations, dict) or not isinstance(rejections, dict):
        return {}
    counts = rejections.get("VWAPPro", {})
    if not isinstance(counts, dict):
        return {}
    reasons: list[dict[str, Any]] = [
        {"reason": key, "count": value}
        for key, value in counts.items()
        if isinstance(key, str)
        and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", key)
        and type(value) is int
        and 0 <= value <= 2**31 - 1
    ]
    reasons.sort(key=lambda item: (-item["count"], item["reason"]))
    from nifty_scalper_bot.backtesting.runtime_research import (
        completed_strategy_evaluations,
    )

    total = completed_strategy_evaluations(report)
    active_symbols = runner.get("active_symbols")
    state = runner.get("runner_state")
    summary = {
        "total_strategy_evaluations": total,
        "strategy_evaluation_proven": bool(total),
        "runner_ticks_window": runner.get("tick_count"),
        "runner_running": runner.get("running"),
        "runner_state": state.rsplit(".", 1)[-1] if isinstance(state, str) else None,
        "runner_active_symbol_count": (
            len(active_symbols) if isinstance(active_symbols, list) else None
        ),
        "runner_last_tick_age_sec": runner.get("last_tick_age_sec"),
        "runner_last_eval_age_sec": runner.get("last_eval_age_sec"),
        "regime_refresh_count": report.get("regime_refresh_count"),
        "vwap_evaluations": evaluations.get("VWAPPro", 0),
        "vwap_regime_ineligible": counts.get("strategy_regime_ineligible", 0),
        "vwap_rejection_reasons": reasons[:8],
        "phase9_evaluations": runner.get("phase9_evaluation_count"),
        "generated_candidates": runner.get("candidate_generated_count"),
        "approved_candidates": runner.get("approved_candidate_count"),
    }
    path_diagnostics = report.get("replay_path_diagnostics")
    if isinstance(path_diagnostics, dict):
        for key in (
            "readiness_refresh_count",
            "evaluation_ready_count",
            "reconciliation_success_count",
            "snapshot_history_rows",
            "snapshot_import_accepted_rows",
            "rebound_generation_count",
            "runner_ticks_total",
            "entry_enqueued_total",
            "entry_started_total",
            "entry_completed_total",
        ):
            value = path_diagnostics.get(key)
            if type(value) is int and 0 <= value <= 2**63 - 1:
                summary[key] = value
        for key in ("data_hard_ready", "evaluation_ready"):
            value = path_diagnostics.get(key)
            if isinstance(value, bool):
                summary[key] = value
        blockers = path_diagnostics.get("readiness_blockers")
        if isinstance(blockers, list):
            summary["readiness_blockers"] = [
                item
                for item in blockers
                if isinstance(item, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", item)
            ][:12]
    summary["tcb_evaluations"] = evaluations.get("TrendCompressionBreakout", 0)
    return {
        "trend_compression_replay": report.get("trend_compression_replay"),
        "captured_portfolio_preserved": report.get("captured_portfolio_preserved"),
        "archive_sha256": report.get("archive_sha256"),
        "events_processed": report.get("events_processed"),
        "slippage_bps_per_side": report.get("slippage_bps_per_side"),
        "vwap_directional_volatile_replay": report.get(
            "vwap_directional_volatile_replay"
        ),
        "vwap_local_anchor_replay": report.get("vwap_local_anchor_replay"),
        "vwap_adaptive_continuation_distance_replay": report.get(
            "vwap_adaptive_continuation_distance_replay"
        ),
        "regime_profile": report.get("regime_profile"),
        "regime_profile_source": report.get("regime_profile_source"),
        "diagnostics": summary,
    }


_EPOCH_REPORT_LIMIT_BYTES = 32 * 1024 * 1024


def _retained_market_projection(market: dict[str, Any], day: str) -> dict[str, Any]:
    """Reconcile full retained rows before projecting only timely bounded evidence."""
    rows = market.get("opportunities")
    if (
        not isinstance(rows, list)
        or type(market.get("detected")) is not int
        or len(rows) != market["detected"]
        or len(rows) > 8192
    ):
        return {}
    episodes: list[dict[str, Any]] = []
    nets: list[tuple[float, float]] = []
    reasons: dict[str, int] = {}
    allowed_families = {
        "opening_breakout",
        "trend_pullback",
        "range_reversal",
        "liquidity_sweep",
    }
    allowed_statuses = {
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
    allowed_outcomes = {
        "target_first",
        "stop_first",
        "neither",
        "ambiguous_same_bar",
        "missing_forward_path",
    }
    try:
        for row in rows:
            decision = datetime.fromisoformat(row["decision_at"])
            observed = datetime.fromisoformat(row["first_observed_at"])
            delay = (observed - decision).total_seconds()
            reason = row["quote_status"]
            families = row["families"]
            outcome = row["underlying"].get("first_barrier", "missing_forward_path")
            if (
                decision.utcoffset() != timedelta(hours=5, minutes=30)
                or observed.utcoffset() != decision.utcoffset()
                or decision.date().isoformat() != day
                or observed.date() != decision.date()
                or delay < 0
                or (delay > 60) != (reason == "snapshot_discovery_delayed")
                or reason not in allowed_statuses
                or not isinstance(families, list)
                or not 1 <= len(families) <= 4
                or not all(f in allowed_families for f in families)
                or row["side"] not in ("CE", "PE")
                or row["discovery_source"] not in ("snapshot", "ws_minute")
                or outcome not in allowed_outcomes
                or type(row["journal_family_side_time_match"]) is not bool
            ):
                return {}
            reasons[reason] = reasons.get(reason, 0) + 1
            if delay > 60:
                if row.get("costs"):
                    return {}
                continue
            episode = {
                "decision_at": decision.isoformat(),
                "first_observed_at": observed.isoformat(),
                "families": families,
                "side": row["side"],
                "discovery_source": row["discovery_source"],
                "underlying_outcome": outcome,
                "journal_matched": row["journal_family_side_time_match"],
                "quote_status": reason,
            }
            if reason == "observed_full_lot_markout_not_fill":
                a = row["costs"]["25"]["net_rupees"]
                b = row["costs"]["50"]["net_rupees"]
                if not all(
                    type(n) in (int, float) and math.isfinite(n) for n in (a, b)
                ):
                    return {}
                nets.append((float(a), float(b)))
                episode.update(net_25bps=a, net_50bps=b)
            elif row.get("costs"):
                return {}
            episodes.append(episode)
        if (
            reasons != {k: v for k, v in market["quote_status_counts"].items() if v}
            or len(episodes) != market["timely"]
            or len(nets) != market["full_lot_cost_labelled"]
            or sum(a > 0 for a, _ in nets) != market["positive_25bps"]
            or sum(b > 0 for _, b in nets) != market["positive_50bps"]
        ):
            return {}
        sum25 = round(math.fsum(a for a, _ in nets), 2)
        sum50 = round(math.fsum(b for _, b in nets), 2)
        if not math.isfinite(sum25) or not math.isfinite(sum50):
            return {}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return {}
    return {
        "comparison_episodes_scope": "timely_only",
        "comparison_episodes": episodes[:32],
        "comparison_episodes_truncated": len(episodes) > 32,
        "delayed_discoveries": len(rows) - len(episodes),
        "net_25bps_sum": sum25,
        "net_50bps_sum": sum50,
    }


@lru_cache(maxsize=4)
def _read_retained_epoch_summaries(
    path: Path, mtime_ns: int, size: int
) -> dict[str, Any]:
    """Cache only bounded projections of an immutable local audit report."""
    if size > _EPOCH_REPORT_LIMIT_BYTES or size < 1:
        return {}
    try:
        with path.open("rb") as file:
            data = file.read(_EPOCH_REPORT_LIMIT_BYTES + 1)
        after = path.stat()
        if len(data) != size or after.st_size != size or after.st_mtime_ns != mtime_ns:
            return {}
        report = json.loads(data)
    except (OSError, ValueError):
        return {}
    if not isinstance(report, dict):
        return {}
    epochs = report.get("epochs")
    day = report.get("session_date_ist")
    if (
        report.get("status") != "analysed_research_only"
        or report.get("source_hash_pinned") is not True
        or report.get("original_writer_integrity_verified") is not True
        or report.get("promotion_eligible") is not False
        or report.get("actual_broker_fills_verified") is not False
        or not isinstance(day, str)
        or not isinstance(epochs, list)
        or not 1 <= len(epochs) <= _MAX_REPLAY_EPOCHS
        or report.get("original_epoch_count") != len(epochs)
    ):
        return {}
    result: list[dict[str, Any]] = []
    for epoch in epochs:
        if not isinstance(epoch, dict):
            return {}
        market = epoch.get("market_first")
        if (
            not isinstance(market, dict)
            or epoch.get("writer_integrity_verified") is not True
        ):
            return {}
        projected = _retained_market_projection(market, day)
        result.append(
            {
                **{
                    key: epoch.get(key)
                    for key in (
                        "run_id",
                        "archive_sha256",
                        "event_count",
                        "snapshot_count",
                    )
                },
                "market_counts": {
                    key: market.get(key)
                    for key in (
                        "detected",
                        "timely",
                        "full_lot_cost_labelled",
                        "positive_25bps",
                        "positive_50bps",
                        "quote_status_counts",
                    )
                },
                "projection": projected,
            }
        )
    return {
        "source_uncompressed_sha256": report.get("source_uncompressed_sha256"),
        "session_date_ist": day,
        "epochs": result,
    }


def _recover_retained_epoch_evidence(root: Path, status: dict[str, Any]) -> None:
    """Refresh evidence from the exact completed request, never launch another job."""
    request_id = status.get("id")
    expected = status.get("expected_uncompressed_sha256")
    audit = status.get("epoch_audit")
    if (
        status.get("state") != "completed"
        or status.get("epoch_audit_completed") is not True
        or status.get("requested_work_completed") is not True
        or status.get("epoch_audit_report") != "epoch_audit.json"
        or not isinstance(request_id, str)
        or re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", request_id) is None
        or not isinstance(expected, str)
        or re.fullmatch(r"[a-f0-9]{64}", expected) is None
        or not isinstance(audit, dict)
        or audit.get("source_uncompressed_sha256") != expected
        or audit.get("original_writer_integrity_verified") is not True
    ):
        return
    epochs = audit.get("epochs")
    if (
        not isinstance(epochs, list)
        or not 1 <= len(epochs) <= _MAX_REPLAY_EPOCHS
        or audit.get("original_epoch_count") != len(epochs)
    ):
        return
    path = root / "data/research" / request_id / "epoch_audit.json"
    try:
        metadata = path.stat()
        retained = _read_retained_epoch_summaries(
            path, metadata.st_mtime_ns, metadata.st_size
        )
    except OSError:
        return
    recovered = retained.get("epochs")
    if (
        retained.get("source_uncompressed_sha256") != expected
        or retained.get("session_date_ist") != status.get("session_date")
        or retained.get("session_date_ist") != audit.get("session_date_ist")
        or not isinstance(recovered, list)
        or len(recovered) != len(epochs)
    ):
        return
    for index, (epoch, source) in enumerate(zip(epochs, recovered), 1):
        if (
            not isinstance(epoch, dict)
            or epoch.get("epoch_index") != index
            or epoch.get("writer_integrity_verified") is not True
            or any(
                epoch.get(k) != source[k]
                for k in ("run_id", "archive_sha256", "event_count", "snapshot_count")
            )
        ):
            continue
        market = epoch.get("market_first")
        if isinstance(market, dict) and all(
            market.get(k) == v for k, v in source["market_counts"].items()
        ):
            market.update(source["projection"])


def read_status(root: Path) -> dict[str, Any]:
    try:
        status = json.loads((root / "data/research/latest.json").read_text())
    except (OSError, ValueError):
        return {"state": "not_requested", "backtest_completed": False}
    if not isinstance(status, dict):
        return {"state": "not_requested", "backtest_completed": False}
    # Recover existing evidence without touching the tape or starting a worker.
    if status.get("mode") == "epoch_audit":
        _recover_retained_epoch_evidence(root, status)
        return status
    profiles = {
        "paired_trend_compression": (
            "trend-compression",
            "trend_compression_replay",
        ),
        "paired_directional_volatile": (
            "directional-volatile",
            "vwap_directional_volatile_replay",
        ),
        "paired_vwap_local_anchor": ("local-anchor", "vwap_local_anchor_replay"),
        "paired_vwap_adaptive_distance": (
            "adaptive-continuation-distance",
            "vwap_adaptive_continuation_distance_replay",
        ),
    }
    profile = status.get("profile")
    if (
        not isinstance(profile, str)
        or profile not in profiles
        or status.get("state") not in {"completed", "partial", "blocked"}
        or not isinstance(status.get("id"), str)
        or re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", status["id"]) is None
    ):
        return status
    candidate, policy_key = profiles[profile]
    replay = status.get("runtime_replay")
    sessions = replay.get("sessions") if isinstance(replay, dict) else None
    if not isinstance(sessions, list):
        return status
    for session in sessions[:2]:
        if not isinstance(session, dict) or session.get("state") not in {
            "completed",
            "failed",
        }:
            continue
        day, index = session.get("date"), session.get("epoch_index")
        if (
            not isinstance(day, str)
            or re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) is None
            or type(index) is not int
            or not 1 <= index <= _MAX_REPLAY_EPOCHS
        ):
            continue
        stress = session.get("stress")
        if not isinstance(stress, list):
            continue
        for scenario in stress[:1]:
            if not isinstance(scenario, dict):
                continue
            if scenario.get("slippage_bps_per_side") != 25:
                continue
            directory = (
                root
                / "data/research"
                / status["id"]
                / "runtime"
                / day
                / f"result-epoch-{index:02d}"
            )
            for arm, enabled in (("baseline", False), (candidate, True)):
                key = "candidate" if enabled else "baseline"
                path = directory / f"{arm}-25bps" / "report.json"
                try:
                    metadata = path.stat()
                    summary = _read_vwap_arm_summary(
                        path, metadata.st_mtime_ns, metadata.st_size
                    )
                except OSError:
                    summary = {}
                digest = scenario.get("archive_sha256")
                if (
                    isinstance(digest, str)
                    and re.fullmatch(r"[a-f0-9]{64}", digest)
                    and summary.get("archive_sha256") == digest
                    and summary.get("events_processed")
                    == scenario.get("events_processed")
                    and summary.get("slippage_bps_per_side") == 25
                    and summary.get(policy_key) is enabled
                    and (
                        profile == "paired_directional_volatile"
                        or summary.get("captured_portfolio_preserved") is True
                    )
                    and summary.get("regime_profile_source") == "captured_effective"
                ):
                    scenario[f"{key}_gate_diagnostics"] = summary["diagnostics"]
                    scenario[f"{key}_gate_diagnostics_state"] = "retained_report"
                else:
                    scenario[f"{key}_gate_diagnostics_state"] = "unavailable"
    return status


def start_job(
    root: Path, payload: dict[str, Any], *, wait: bool = False
) -> dict[str, Any]:
    """Launch one bounded worker; detached production work is systemd-owned."""
    import fcntl

    request = validate_request(payload)
    env_file = os.getenv("BOT_ENV_FILE", "/home/ubuntu/.config/niftybot/niftybot.env")
    # Resolve operator provenance before taking the single-flight worker lock.
    original_data_dir = (
        _configured_epoch_data_dir(root, env_file)
        if request.get("mode") == "epoch_audit"
        else None
    )
    directory = root / "data/research"
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return {"state": "busy", "backtest_completed": False}

    launcher = _launcher_mode()
    status_file = directory / request["id"] / "status.json"
    existing: dict[str, Any] = {}
    if status_file.exists():
        existing = _read_job_status(status_file, {})
        if not _same_request_definition(existing, request):
            lock.close()
            raise ValueError("research_request_id_conflict")
        state = str(existing.get("state") or "")
        if state not in {"queued", "collecting"}:
            lock.close()
            return existing
        if launcher == "systemd" and not wait:
            unit_state = _systemd_unit_state()
            if unit_state is None:
                failed = {
                    **existing,
                    "state": "failed",
                    "error_type": "ResearchLauncherUnavailable",
                    "error_code": "research_launcher_state_unavailable",
                    "requested_work_completed": False,
                }
                write_json(status_file, failed)
                write_json(directory / "latest.json", failed)
                lock.close()
                return failed
            if unit_state in _SYSTEMD_BUSY_STATES:
                lock.close()
                return existing
        # Acquiring the launcher lock while the owning worker is absent proves
        # the previous nonterminal request is stale. Systemd mode additionally
        # verifies that the independent transient worker is no longer active.
        stale = {
            **existing,
            "state": "failed",
            "error_type": "WorkerExitedWithoutResult",
            "error_code": "stale_research_worker",
            "stale_state": state,
            "recovery_reason": (
                "nonterminal_status_without_live_worker"
                if launcher == "systemd" and not wait
                else "nonterminal_status_without_worker_lock"
            ),
            "requested_work_completed": False,
        }
        write_json(status_file, stale)
        write_json(directory / "latest.json", stale)
        lock.close()
        return stale

    if launcher == "systemd" and request.get("mode") == "runtime":
        try:
            _require_research_offmarket(
                datetime.now(IST),
                request,
                label=(
                    "captured_baseline"
                    if request.get("profile") == "captured_baseline"
                    else "paired_replay"
                ),
            )
        except ValueError as exc:
            lock.close()
            # A deferred request must remain launchable on a later poll.
            return {
                "state": "busy",
                "backtest_completed": False,
                "error_code": str(exc),
            }

    if launcher not in {"direct", "systemd"}:
        failed = {
            **request,
            "state": "failed",
            "backtest_completed": False,
            "component_backtest_completed": False,
            "runtime_replay_completed": False,
            "requested_work_completed": False,
            "launch_attempt": 0,
            "error_type": "ResearchLauncherInvalid",
            "error_code": "research_launcher_invalid",
        }
        write_json(status_file, failed)
        write_json(directory / "latest.json", failed)
        lock.close()
        return failed

    if launcher == "systemd" and not wait:
        unit_state = _systemd_unit_state()
        if unit_state is None:
            failed = {
                **request,
                "state": "failed",
                "backtest_completed": False,
                "component_backtest_completed": False,
                "runtime_replay_completed": False,
                "requested_work_completed": False,
                "launch_attempt": 0,
                "launcher": "systemd",
                "worker_unit": _SYSTEMD_RESEARCH_UNIT,
                "error_type": "ResearchLauncherUnavailable",
                "error_code": "research_launcher_state_unavailable",
            }
            write_json(status_file, failed)
            write_json(directory / "latest.json", failed)
            lock.close()
            return failed
        if unit_state in _SYSTEMD_BUSY_STATES:
            lock.close()
            return {
                "state": "busy",
                "backtest_completed": False,
                "worker_unit": _SYSTEMD_RESEARCH_UNIT,
            }

    env = dict(os.environ)
    env.update(
        ENABLE_LIVE="false",
        ENABLE_LIVE_TRADING="false",
        ORDERS__ENABLE_LIVE="false",
        EXECUTION_MODE="SHADOW",
        PAPER_MODE="true",
        SHADOW_MODE="true",
        SUPABASE_TRADE_REPLICATION_ENABLED="false",
        SUPABASE_LOG_ARCHIVE_ENABLED="false",
        PYTHONPATH=str(root / "src"),
    )
    interpreter = root / ".venv/bin/python"
    if not interpreter.is_file():
        interpreter = Path(sys.executable)
    if original_data_dir is not None:
        env["DATA_DIR"] = str(original_data_dir)
    queued = {
        **request,
        "state": "queued",
        "backtest_completed": False,
        "component_backtest_completed": False,
        "runtime_replay_completed": False,
        "requested_work_completed": False,
        "launch_attempt": 1,
        "launcher": "direct" if wait else launcher,
    }
    if launcher == "systemd" and not wait:
        queued["launch_revision"] = _current_revision(root)
        queued["worker_unit"] = _SYSTEMD_RESEARCH_UNIT
    write_json(status_file, queued)
    write_json(directory / "latest.json", queued)

    if launcher == "systemd" and not wait:
        try:
            _launch_systemd_worker(
                root,
                request,
                interpreter=interpreter,
                env_file=env_file,
            )
        except (OSError, ValueError) as exc:
            queued.update(
                state="failed",
                error_type=type(exc).__name__,
                error_code=(
                    "epoch_audit_data_dir_invalid"
                    if isinstance(exc, ValueError)
                    else "research_systemd_launch_failed"
                ),
            )
            write_json(status_file, queued)
            write_json(directory / "latest.json", queued)
        finally:
            lock.close()
        return queued

    try:
        with (directory / request["id"] / "worker.log").open("a") as log:
            process = subprocess.Popen(
                [
                    str(interpreter),
                    str(root / "scripts/run_research_job.py"),
                    "--worker",
                    "--request-id",
                    request["id"],
                    "--env-file",
                    env_file,
                ],
                cwd=root,
                env=env,
                pass_fds=(lock.fileno(),),
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            if wait:
                # A systemd oneshot kills remaining children when it exits.
                # Keep that parent alive; direct/manual callers remain bounded.
                wait_timeout = _worker_wait_timeout_seconds(request)
                try:
                    process.wait(timeout=wait_timeout)
                except subprocess.TimeoutExpired:
                    _terminate_worker(process)
                    queued = _read_job_status(status_file, queued)
                    queued.update(
                        state="failed",
                        error_type="WorkerTimeout",
                        timed_out_stage=queued.get("stage"),
                        worker_timeout_seconds=wait_timeout,
                    )
                    write_json(status_file, queued)
                    write_json(directory / "latest.json", queued)
                else:
                    queued = _read_job_status(status_file, queued)
                    if queued.get("state") in {"queued", "collecting"}:
                        queued.update(
                            state="failed",
                            error_type="WorkerExitedWithoutResult",
                        )
                        write_json(status_file, queued)
                        write_json(directory / "latest.json", queued)
    except OSError as exc:
        queued.update(state="failed", error_type=type(exc).__name__)
        write_json(status_file, queued)
        write_json(directory / "latest.json", queued)
    finally:
        # Direct child holds the descriptor until it exits, including HTTP timeouts.
        lock.close()
    return queued


def new_request(days: int = 30, mode: str = "all") -> dict[str, Any]:
    return {"id": f"dashboard-{uuid.uuid4().hex}", "days": days, "mode": mode}


def partition_replay_runs(
    path: Path,
    destination: Path,
    *,
    unavailable: dict[str, dict[str, str | float]] | None = None,
    epoch_indexes: list[int] | None = None,
) -> list[tuple[str, Path]]:
    """Isolate process epochs; optionally mark unprovable epochs unavailable."""
    from nifty_scalper_bot.storage.replay_archive import (
        archive_fingerprint,
        iter_session,
    )

    if unavailable is not None:
        unavailable.clear()
    source_sha = archive_fingerprint(path)
    spans: dict[str, tuple[str, str]] = {}
    upstream_issues: dict[str, str] | None = {} if unavailable is not None else None
    prior_run: str | None = None
    for event in iter_session(path, upstream_issues=upstream_issues):
        run_id = event["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("replay_run_id_invalid")
        at = event["available_at"]
        if run_id != prior_run:
            if run_id in spans:
                raise ValueError("replay_epoch_noncontiguous")
            if len(spans) >= _MAX_REPLAY_EPOCHS:
                raise ValueError("replay_epoch_count_exceeded")
            spans[run_id] = (at, at)
            prior_run = run_id
        else:
            spans[run_id] = (spans[run_id][0], at)

    # The strict default is unchanged. Explicit gap-aware analysis must not
    # treat missing upstream accounting as proof of a clean epoch.
    skipped = upstream_issues or {}
    indexed = dict(enumerate(spans, 1))
    wanted = {
        index: run_id
        for index, run_id in indexed.items()
        if epoch_indexes is None or index in epoch_indexes
    }
    if (
        len(spans) == 1
        and wanted
        and not skipped
        and (epoch_indexes is None or len(wanted) == len(epoch_indexes))
    ):
        if archive_fingerprint(path) != source_sha:
            raise ValueError("replay_archive_changed_during_partition")
        return [(next(iter(spans)), path)]

    shards = {
        run_id: destination / f"epoch-{index:02d}" / path.name.removesuffix(".gz")
        for index, run_id in wanted.items()
        if run_id not in skipped
    }
    try:
        # At most 16 verified epochs; buffer each shard once, not once per tick.
        with ExitStack() as stack:
            handles = {}
            for run_id, shard in shards.items():
                shard.parent.mkdir(parents=True, exist_ok=True)
                handles[run_id] = stack.enter_context(shard.open("w", encoding="utf-8"))
            refreshed_issues: dict[str, str] | None = (
                {} if upstream_issues is not None else None
            )
            for event in iter_session(path, upstream_issues=refreshed_issues):
                handle = handles.get(event["run_id"])
                if handle is not None:
                    handle.write(
                        json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
                    )
        if refreshed_issues != upstream_issues:
            raise ValueError("replay_capture_accounting_changed_during_partition")

        for run_id, shard in shards.items():
            shutil.copyfile(
                path.parent / f"{run_id}.integrity.json",
                shard.parent / f"{run_id}.integrity.json",
            )
            # Strict capture integrity is checked here; broker positions,
            # warm-up and starting state are validated independently by each
            # child replay. An unusable restart cannot mask other valid runs.
            shard_issues: dict[str, str] | None = {} if skipped else None
            sum(1 for _ in iter_session(shard, upstream_issues=shard_issues))
            if shard_issues:
                raise ValueError("replay_capture_accounting_changed_during_partition")
        if archive_fingerprint(path) != source_sha:
            raise ValueError("replay_archive_changed_during_partition")
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    if unavailable is not None:
        unavailable.update(
            {
                run_id: {
                    "error_code": reason,
                    "first_observed_ts": datetime.fromisoformat(
                        spans[run_id][0]
                    ).timestamp(),
                    "last_observed_ts": datetime.fromisoformat(
                        spans[run_id][1]
                    ).timestamp(),
                }
                for run_id, reason in skipped.items()
                if run_id in wanted.values()
            }
        )
        if epoch_indexes is not None:
            unavailable.update(
                {
                    f"epoch-{index:02d}": {
                        "error_code": "replay_epoch_not_recorded",
                        "epoch_index": index,
                    }
                    for index in epoch_indexes
                    if index not in indexed
                }
            )
        for index, run_id in wanted.items():
            if run_id in unavailable:
                unavailable[run_id]["epoch_index"] = index
    return list(shards.items())


def _run_captured_baseline_stress(
    root: Path,
    epoch_path: Path,
    output: Path,
    env: dict[str, str],
    interpreter: Path,
    deadline: float,
    *,
    slippage_scenarios: tuple[int, ...] = (10, 25, 50),
    preserve_captured_portfolio: bool = False,
) -> dict[str, Any]:
    """Replay the captured configuration unchanged at the requested stresses.

    This never toggles live trailing/strategy settings. Each scenario runs the
    normal isolated production-composition replay, not the paired ablation.
    """
    from nifty_scalper_bot.backtesting.runtime_research import (
        completed_strategy_evaluations,
    )
    from nifty_scalper_bot.storage.replay_archive import archive_fingerprint

    source_sha = archive_fingerprint(epoch_path)
    result: dict[str, Any] = {
        "profile": "captured_baseline",
        "state": "failed",
        "evidence_label": "RESEARCH_CANDIDATE",
        "archive_sha256": source_sha,
        "promotion_eligible": False,
        "captured_portfolio_required": preserve_captured_portfolio,
        "slippage_stress": [],
    }
    for bps in slippage_scenarios:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result["error_code"] = "replay_runtime_budget_exhausted"
            result["failed_stress_bps"] = bps
            result["timeout_scope"] = "job_budget"
            break
        directory = output / f"captured-baseline-{bps}bps"
        directory.mkdir(parents=True, exist_ok=True)
        command = [
            str(interpreter),
            str(root / "scripts/run_runtime_replay.py"),
            "--session",
            str(epoch_path.resolve()),
            "--output",
            str(directory.resolve()),
            "--slippage-bps",
            str(bps),
            "--regime-profile",
            "captured",
        ]
        if preserve_captured_portfolio:
            command.append("--preserve-captured-portfolio")
        timeout = min(600, remaining)
        # No --compare-adaptive and no ADAPTIVE_PROFIT_LOCK_ENABLED override:
        # the original archived configuration selects the live policy.
        try:
            with (directory / "worker.log").open("w") as log:
                worker = subprocess.run(
                    command,
                    cwd=directory,
                    env=env,
                    stdout=log,
                    stderr=log,
                    timeout=timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            result["error_code"] = "replay_timeout"
            result["failed_stress_bps"] = bps
            result["timeout_scope"] = (
                "job_budget" if remaining <= 600 else "scenario_budget"
            )
            result["timeout_seconds"] = round(timeout, 3)
            break
        except OSError:
            result["error_code"] = "replay_worker_unavailable"
            result["failed_stress_bps"] = bps
            break
        try:
            scenario = json.loads(
                (directory / "report.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            scenario = None
        raw_bps = (
            scenario.get("slippage_bps_per_side")
            if isinstance(scenario, dict)
            else None
        )
        if isinstance(raw_bps, (str, int, float)) and not isinstance(raw_bps, bool):
            try:
                recorded_bps = float(raw_bps)
            except ValueError:
                recorded_bps = -1.0
        else:
            recorded_bps = -1.0
        if (
            worker.returncode != 0
            or not isinstance(scenario, dict)
            or scenario.get("archive_sha256") != source_sha
            or recorded_bps != bps
            or (
                preserve_captured_portfolio
                and scenario.get("captured_portfolio_preserved") is not True
            )
        ):
            try:
                failure = json.loads(
                    (directory / "failure.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                failure = {}
            error = failure.get("error_code") if isinstance(failure, dict) else None
            result["error_code"] = (
                error
                if isinstance(error, str)
                and re.fullmatch(r"replay_[a-z0-9_]{1,80}", error)
                else "replay_baseline_scenario_failed"
            )
            result["failed_stress_bps"] = bps
            break
        # Keep readiness evidence even when no strategy invocation completed.
        # This is the existing bounded report reader, not a second replay.
        report_path = directory / "report.json"
        try:
            metadata = report_path.stat()
            summary = _read_vwap_arm_summary(
                report_path, metadata.st_mtime_ns, metadata.st_size
            )
        except OSError:
            summary = {}
        if summary.get("diagnostics") is not None:
            result["baseline_gate_diagnostics"] = summary["diagnostics"]
            result["baseline_gate_diagnostics_state"] = "retained_report"
        evaluations = completed_strategy_evaluations(scenario)
        if not evaluations:
            result["error_code"] = "replay_strategy_evaluation_unproven"
            result["failed_stress_bps"] = bps
            break
        orders = scenario.get("orders")
        account = scenario.get("modeled_account")
        positions = scenario.get("positions")
        if (
            not isinstance(orders, list)
            or not isinstance(account, dict)
            or not isinstance(positions, list)
        ):
            result["error_code"] = "replay_baseline_report_invalid"
            result["failed_stress_bps"] = bps
            break
        result["slippage_stress"].append(
            {
                "slippage_bps_per_side": bps,
                "archive_sha256": source_sha,
                "captured_revision": scenario.get("captured_revision"),
                "captured_portfolio_preserved": scenario.get(
                    "captured_portfolio_preserved"
                ),
                "regime_profile": scenario.get("regime_profile"),
                "regime_profile_source": scenario.get("regime_profile_source"),
                "adaptive_policy_source": scenario.get("adaptive_policy_source"),
                "adaptive_profit_lock_enabled": scenario.get(
                    "adaptive_profit_lock_enabled"
                ),
                "strategy_evaluations": evaluations,
                "order_count": len(orders),
                "open_position_count": len(positions),
                "after_cost_modeled_equity_pnl": account.get("net_equity_pnl"),
                "modeled_fees": account.get("fees"),
                "max_equity_drawdown": scenario.get("max_equity_drawdown"),
                "risk_stops_and_fills_are_modeled": True,
                "exchange_stop_execution_proven": False,
                "result_file": f"captured-baseline-{bps}bps/report.json",
            }
        )
    if (
        len(result["slippage_stress"]) == len(slippage_scenarios)
        and archive_fingerprint(epoch_path) == source_sha
    ):
        result["state"] = "completed"
    elif result.get("error_code") is None:
        result["error_code"] = "replay_archive_changed_during_stress"
    return result


def run_recorded_replays(
    root: Path,
    request: dict[str, Any],
    *,
    source_dir: Path | None = None,
    report_dir: Path | None = None,
    preserve_captured_portfolio: bool = False,
) -> dict[str, Any]:
    """Replay captured sessions in isolated processes, with optional offline paths."""
    if preserve_captured_portfolio and request.get("profile") != "captured_baseline":
        raise ValueError("replay_preserved_portfolio_requires_captured_baseline")
    if source_dir is None:
        from nifty_scalper_bot.config.paths import get_data_dir

        source_dir = get_data_dir() / "replay_archive"
    source = source_dir.resolve()
    destination = (
        report_dir if report_dir is not None else root / "data/research" / request["id"]
    ).resolve()
    if source == destination or destination.is_relative_to(source):
        raise ValueError("replay_output_overlaps_source")
    output = destination / "runtime"
    report: dict[str, Any] = {
        "scope": "production_composition_recorded_feed_replay",
        "live_equivalent": False,
        "sessions": [],
        "missing_dates": [],
        "requested_start": request["start"],
        "requested_end": request["end"],
    }
    epoch_indexes = request.get("epoch_indexes")
    if epoch_indexes is not None:
        report["scope"] = "production_composition_selected_epoch_replay"
        report["requested_epoch_indexes"] = epoch_indexes
    cursor = date.fromisoformat(request["start"])
    end = date.fromisoformat(request["end"])
    budget = _runtime_budget_seconds(request)
    report["budget_seconds"] = budget
    report["budget_exhausted"] = False
    deadline = time.monotonic() + budget
    while cursor <= end:
        day = cursor.isoformat()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            report["budget_exhausted"] = True
            report["deferred_from"] = day
            break
        path = source / f"{day}.jsonl"
        if not path.is_file():
            path = source / f"{day}.jsonl.gz"
        if not path.is_file():
            # Calendar dates; holidays are not assumed to be missing trading data.
            report["missing_dates"].append(day)
            cursor += timedelta(days=1)
            continue
        directory = output / day
        directory.mkdir(parents=True, exist_ok=True)
        scratch = directory / "_epochs"
        unavailable: dict[str, dict[str, str | float]] = {}
        try:
            epochs = partition_replay_runs(
                path, scratch, unavailable=unavailable, epoch_indexes=epoch_indexes
            )
        except (OSError, ValueError) as exc:
            code = str(exc)
            report["sessions"].append(
                {
                    "date": day,
                    "state": "failed",
                    "error_code": (
                        code
                        if code.startswith("replay_") and len(code) <= 100
                        else "replay_archive_unusable"
                    ),
                }
            )
            cursor += timedelta(days=1)
            continue
        report["sessions"].extend(
            {"date": day, "run_id": run_id, "state": "unavailable", **details}
            for run_id, details in unavailable.items()
        )
        try:
            for run_id, epoch_path in epochs:
                label = epoch_path.parent.name if epoch_path != path else "epoch-01"
                epoch_index = int(label.removeprefix("epoch-"))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    report["budget_exhausted"] = True
                    report["deferred_from"] = day
                    report["deferred_epoch"] = epoch_index
                    break
                run_directory = (
                    directory
                    if epoch_path == path and epoch_indexes is None
                    else directory / f"result-{label}"
                )
                run_directory.mkdir(parents=True, exist_ok=True)
                # No operator credentials or live broker access cross this boundary.
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if key in {"PATH", "LANG", "LC_ALL", "TZ", "VIRTUAL_ENV"}
                }
                env.update(
                    REPLAY_ISOLATED_PROCESS="true",
                    EXECUTION_MODE="LIVE_SIMULATION",
                    ENABLE_LIVE="false",
                    ENABLE_LIVE_TRADING="false",
                    BROKER_API_KEY="offline_replay",
                    BROKER_API_SECRET="offline_replay",
                    BROKER_ACCESS_TOKEN="offline_replay",
                    ALLOW_NETWORK="false",
                    ALLOW_REAL_BROKER="false",
                    DATA_DIR=str(run_directory.resolve()),
                    PYTHONPATH=str(root / "src"),
                )
                interpreter = root / ".venv/bin/python"
                if not interpreter.is_file():
                    interpreter = Path(sys.executable)
                if request.get("profile") == "captured_baseline":
                    baseline = _run_captured_baseline_stress(
                        root,
                        epoch_path,
                        run_directory,
                        env,
                        interpreter,
                        deadline,
                        slippage_scenarios=(25,) if epoch_indexes else (10, 25, 50),
                        preserve_captured_portfolio=preserve_captured_portfolio,
                    )
                    report["sessions"].append(
                        {
                            "date": day,
                            "run_id": run_id,
                            **baseline,
                            "epoch_index": epoch_index,
                        }
                    )
                    continue
                remaining = min(
                    _runtime_budget_seconds(request, per_epoch=True),
                    deadline - time.monotonic(),
                )
                if remaining <= _RUNTIME_REPLAY_REPORT_GRACE_SECONDS + 1:
                    report["budget_exhausted"] = True
                    report["deferred_from"] = day
                    report["deferred_epoch"] = epoch_index
                    break
                local_range = request.get("profile") == "paired_local_range"
                directional_volatile = (
                    request.get("profile") == "paired_directional_volatile"
                )
                trend_compression = request.get("profile") == "paired_trend_compression"
                comparison_args = (
                    [
                        "--compare-local-range",
                        "--regime-profile",
                        "captured",
                        "--stress-bps",
                        "25",
                    ]
                    if local_range
                    else (
                        [
                            "--compare-directional-volatile",
                            "--regime-profile",
                            "captured",
                            "--stress-bps",
                            "25",
                        ]
                        if directional_volatile
                        else [
                            "--compare-adaptive",
                            "--regime-profile",
                            "captured",
                            "--stress-bps",
                            "10",
                            "25",
                            "50",
                        ]
                    )
                )
                if trend_compression:
                    comparison_args = [
                        "--compare-trend-compression",
                        "--regime-profile",
                        "captured",
                        "--stress-bps",
                        "25",
                    ]
                adaptive_continuation_distance = (
                    request.get("profile") == "paired_vwap_adaptive_distance"
                )
                if adaptive_continuation_distance:
                    comparison_args = [
                        "--compare-vwap-adaptive-distance",
                        "--regime-profile",
                        "captured",
                        "--stress-bps",
                        "25",
                    ]
                local_anchor = request.get("profile") == "paired_vwap_local_anchor"
                if local_anchor:
                    comparison_args = [
                        "--compare-vwap-local-anchor",
                        "--regime-profile",
                        "captured",
                        "--stress-bps",
                        "25",
                    ]
                ofi_recovery = request.get("profile") == "paired_ofi_recovery"
                if ofi_recovery:
                    comparison_args = [
                        "--compare-ofi-recovery",
                        "--regime-profile",
                        "captured",
                        "--stress-bps",
                        "25",
                    ]
                with (run_directory / "worker.log").open("w") as log:
                    try:
                        result = subprocess.run(
                            [
                                str(interpreter),
                                str(root / "scripts/run_runtime_replay.py"),
                                "--session",
                                str(epoch_path.resolve()),
                                "--output",
                                str(run_directory.resolve()),
                                "--budget-seconds",
                                str(remaining - _RUNTIME_REPLAY_REPORT_GRACE_SECONDS),
                                *comparison_args,
                            ],
                            cwd=run_directory,
                            env=env,
                            stdout=log,
                            stderr=log,
                            timeout=remaining,
                        )
                    except subprocess.TimeoutExpired:
                        report["sessions"].append(
                            {
                                "date": day,
                                "run_id": run_id,
                                "epoch_index": epoch_index,
                                "state": "failed",
                                "error_code": "replay_timeout",
                            }
                        )
                    else:
                        evidence = run_directory / "paired-comparison.json"
                        if evidence.is_file():
                            try:
                                payload = json.loads(evidence.read_text())
                            except (OSError, ValueError):
                                payload = {}
                            if not isinstance(payload, dict):
                                payload = {}
                            success = (
                                result.returncode == 0
                                and payload.get("state") == "MODELED_COMPARISON_ONLY"
                            )
                            report["sessions"].append(
                                {
                                    "date": day,
                                    "run_id": run_id,
                                    "epoch_index": epoch_index,
                                    "state": "completed" if success else "failed",
                                    "comparison_state": payload.get("state"),
                                    **(
                                        {
                                            "profile": request.get("profile"),
                                            "archive_sha256": payload.get(
                                                "archive_sha256"
                                            ),
                                        }
                                        if (
                                            local_range
                                            or directional_volatile
                                            or trend_compression
                                            or adaptive_continuation_distance
                                            or local_anchor
                                            or ofi_recovery
                                        )
                                        else {}
                                    ),
                                    "error_code": payload.get("blocker")
                                    or payload.get("error_code"),
                                    "worker_error_code": payload.get(
                                        "worker_error_code"
                                    ),
                                    "failed_scenario": payload.get("failed_scenario"),
                                    "timeout_scope": payload.get("timeout_scope"),
                                    "timeout_seconds": payload.get("timeout_seconds"),
                                    "stress": payload.get("stress", []),
                                    "promotion_eligible": False,
                                }
                            )
                        else:
                            report["sessions"].append(
                                {
                                    "date": day,
                                    "run_id": run_id,
                                    "epoch_index": epoch_index,
                                    "state": "failed",
                                    "error_code": "replay_worker_exited_without_report",
                                }
                            )
        finally:
            if scratch.exists():
                shutil.rmtree(scratch, ignore_errors=True)
        if report["budget_exhausted"]:
            break
        cursor += timedelta(days=1)
    if any(row.get("timeout_scope") == "job_budget" for row in report["sessions"]):
        report["budget_exhausted"] = True
    completed = sum(row["state"] == "completed" for row in report["sessions"])
    failed = sum(row["state"] == "failed" for row in report["sessions"])
    report["completed_sessions"] = completed
    report["failed_sessions"] = failed
    excluded = sum(row["state"] == "unavailable" for row in report["sessions"])
    report["unavailable_sessions"] = excluded
    scope_completed = bool(report["sessions"]) and (
        not report["budget_exhausted"] and failed == 0 and excluded == 0
    )
    report["available_sessions_fully_processed"] = (
        epoch_indexes is None and scope_completed
    )
    if epoch_indexes is not None:
        report["requested_epochs_fully_processed"] = scope_completed
    report["state"] = (
        "completed"
        if completed and scope_completed
        else "partial" if completed else "blocked"
    )
    report["full_requested_period_covered"] = (
        False  # calendar/quote/initial-state parity remains unverified
    )
    if not report["sessions"]:
        report["blocker"] = "recorded_live_feed_unavailable"
    write_json(destination / "runtime_replay.json", report)
    return report
