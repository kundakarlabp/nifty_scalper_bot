"""Purpose: Archive finalized NIFTY trading-session logs off the hot path.

Responsibilities:
- build_daily_log_archiver uses GitHub-owned Supabase monitoring defaults.
- DailyLogArchiver.archive_once snapshots bounded IST journald sessions.
- Include bounded pre-open startup and persisted release-restart evidence without
  changing the trading-session research window or inferring continuous readiness.
- Archive bounded runtime replay aggregates without copying private tapes;
  update a finalized archive only when its sanitized runtime results change;
  publish each bounded queued audit summary independently after off-market
  restarts without rewriting logs.
- Archive bounded post-close parity and exact-contract markout summaries;
  retry transient replay settlement failures once before finalizing. Exchange
  holidays retain operational logs without running trading-session research.
- Preserve sanitized broker audit observations in the existing session journal
  so a quiet-mode final archive retains in-session evidence.
- archive_interval_seconds enforces a minimum reporting interval.

Boundaries: Observability only; the local journal/engine remain authoritative.
Safety: Archiving failures cannot create orders, change risk or enable LIVE.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from nifty_scalper_bot.config.defaults import DEFAULT_SUPABASE_ARCHIVE_URL
from nifty_scalper_bot.config.env_utils import (
    resolve_build_sha,
    supabase_telemetry_enabled,
)
from nifty_scalper_bot.infra.session_startup_audit import audit_session_startups
from nifty_scalper_bot.utils.logging import get_logger
from nifty_scalper_bot.utils.market_hours import is_exchange_holiday

LOGGER = get_logger(__name__)
_IST = ZoneInfo("Asia/Kolkata")
_PREOPEN = time(8, 45)
_OPEN = time(9, 15)
# Only fixed operational markers and bounded nonsecret fields leave the host.
_PREOPEN_EVENT = re.compile(
    r"STARTUP_PHASE phase=[a-z_]{1,64}"
    r"|STARTUP_WS_START_DONE"
    r"|STARTUP_PHASE_FAILED phase=[a-z_]{1,64} exception=[A-Za-z_][A-Za-z0-9_]{0,63}"
    r"|BROKER_AUTH_INVALID_AT_STARTUP"
    r"(?: reason_code=(?:credential_rejected|session_expired|http_401|http_403"
    r"|authentication_rejected)\b)?"
    r"|BROKER_BALANCE_UNAVAILABLE_AT_STARTUP"
    r"|candidate deployed; broker authentication unavailable, trading remains blocked"
    r"|RAW_WS_CAPTURE_UNAVAILABLE error_type=[A-Za-z_][A-Za-z0-9_]{0,63}"
    r"|RAW_WS_CAPTURE_STATUS enabled=(?:True|False) archive_ready=(?:True|False) "
    r"received=[0-9]{1,12} capture_errors=[0-9]{1,12} written=[0-9]{1,12} "
    r"dropped=[0-9]{1,12} failed=[0-9]{1,12}"
    r"|VWAP_EARLY_TREND_CONTEXT_GATE_CONFIG "
    r"min_conf=[0-9]{1,5}\.[0-9]{2} max_age_s=[0-9]{1,6}\.[0-9]{2} "
    r"trend_momentum_enabled=(?:True|False) live_neutral_slope_enabled=(?:True|False) "
    r"strict_continuation=(?:True|False) live_rebreak_quote_required=(?:True|False) "
    r"guarded_retest_pilot=(?:True|False)"
    r"|RECONCILE_COMPLETE"
    r"|STARTUP_MODE_TRANSITION from=[A-Z_]{1,32} to=[A-Z_]{1,32}"
    r"|LIVE_VALIDATION_CHECKLIST "
    r"live_mode=(?:True|False) market_open=(?:True|False) "
    r"evaluation_ready=(?:True|False) execution_ready=(?:True|False) "
    r"broker_auth_ok=(?:True|False) broker_balance_ok=(?:True|False) "
    r"emergency_clear=(?:True|False) risk_green=(?:True|False) "
    r"live_orders_armed=(?:True|False)"
    r"|AUTO mode transition restart request rejected; will retry on next watchdog tick"
    r"|verified unloaded QUIET process; safe control-plane handoff"
    r"|Routine automatic engine restart coalesced after recent healthy release"
    r"|Recovery blocked: do not restart an unverified checkout"
    r"|Automatic recovery deferred: broker exposure/order state not proven safe"
    r"|Automatic release deferred: broker exposure, armed engine, "
    r"or unavailable safety proof"
    r"|RELEASE_RESTART_PROVENANCE stage=(?:requested|verified_healthy|rolled_back) "
    r"previous_sha=[0-9a-f]{7,12} candidate_sha=[0-9a-f]{7,12} "
    r"auto=(?:true|false) force_restart=(?:true|false)"
)
_CLOSE = time(15, 30)
_RESEARCH_SETTLE = timedelta(minutes=3)
DEFAULT_ARCHIVE_URL = DEFAULT_SUPABASE_ARCHIVE_URL
Transport = Callable[[str, Mapping[str, Any], float], Mapping[str, Any]]


def _release_restart_lines(path: Path, start: datetime, end: datetime) -> list[str]:
    """Read only bounded, allowlisted restart events from the release owner's file."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            offset = max(0, stream.tell() - 65536)
            stream.seek(offset)
            if offset:
                stream.readline(65536)  # The first record may be truncated.
            raw_lines = stream.read(65536).splitlines()[-256:]
    except FileNotFoundError:
        return []
    lines: list[str] = []
    for raw in raw_lines:
        try:
            row = json.loads(raw)
            if (
                not isinstance(row, dict)
                or type(row.get("version")) is not int
                or row["version"] != 1
            ):
                continue
            stage = row.get("stage")
            previous, candidate = row.get("previous_sha"), row.get("candidate_sha")
            timestamp = row.get("at_ist")
            auto, force = row.get("auto"), row.get("force_restart")
            if (
                stage not in ("requested", "verified_healthy", "rolled_back")
                or not isinstance(previous, str)
                or not re.fullmatch(r"[0-9a-f]{40}", previous)
                or not isinstance(candidate, str)
                or not re.fullmatch(r"[0-9a-f]{40}", candidate)
                or not isinstance(timestamp, str)
                or len(timestamp) > 40
                or not isinstance(auto, bool)
                or not isinstance(force, bool)
            ):
                continue
            instant = datetime.fromisoformat(timestamp)
            if instant.tzinfo is None or not start <= instant < end:
                continue
            instant = instant.astimezone(_IST)
            lines.append(
                f"[{instant:%Y-%m-%d %H:%M:%S} IST] RELEASE_RESTART_PROVENANCE "
                f"stage={stage} previous_sha={previous[:12]} "
                f"candidate_sha={candidate[:12]} auto={str(auto).lower()} "
                f"force_restart={str(force).lower()}"
            )
        except (ValueError, TypeError, UnicodeError, RecursionError):
            continue
    return list(dict.fromkeys(lines))


def archive_interval_seconds() -> float:
    try:
        raw = os.getenv("SUPABASE_LOG_ARCHIVE_INTERVAL_SECONDS", "300")
        return max(60.0, float(raw))
    except (TypeError, ValueError):
        return 300.0


def build_daily_log_archiver(
    *,
    broker_report: Callable[[], Mapping[str, Any]] | None = None,
) -> "DailyLogArchiver | None":
    if not supabase_telemetry_enabled("SUPABASE_LOG_ARCHIVE_ENABLED"):
        return None
    return DailyLogArchiver(
        endpoint_url=os.getenv("SUPABASE_LOG_ARCHIVE_URL", DEFAULT_ARCHIVE_URL),
        service_name=os.getenv("BOT_SERVICE_NAME", "niftybot"),
        broker_report=broker_report,
    )


class DailyLogArchiver:
    """Snapshot one IST trading session from journald into the remote archive."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        service_name: str = "niftybot",
        timeout_seconds: float = 15.0,
        transport: Transport | None = None,
        log_reader: Callable[[datetime, datetime], str] | None = None,
        research_runner: Callable[[date, str], Mapping[str, Any]] | None = None,
        startup_log_reader: Callable[[datetime, datetime], str] | None = None,
        broker_report: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self._endpoint_url = str(endpoint_url).strip()
        self._service_name = str(service_name).strip() or "niftybot"
        self._timeout_seconds = max(1.0, float(timeout_seconds))
        self._transport = transport or _post_json
        self._log_reader = log_reader or self._read_journal
        self._broker_report = broker_report
        self._startup_log_reader = startup_log_reader or (
            self._read_startup_journal if log_reader is None else None
        )
        self._startup_evidence_date: date | None = None
        self._startup_evidence = ""
        self._capture_storage_probe_enabled = log_reader is None
        # The real host enables post-close research; injected log readers in
        # isolated tests require an explicitly provided research runner.
        if research_runner is None and log_reader is None:
            from nifty_scalper_bot.infra.market_research_report import (
                run_postmarket_research,
            )

            research_runner = run_postmarket_research
        self._research_runner = research_runner
        self._finalized_session_date: date | None = None
        self._research_retry_date: date | None = None
        self._finalized_payload: dict[str, Any] | None = None
        self._finalized_runtime_lines: tuple[str, ...] = ()
        self._published_runtime_groups: set[tuple[str, ...]] = set()

    def _runtime_lines(self) -> tuple[str, ...]:
        """Read bounded worker status independently of session tape analysis."""
        if not self._capture_storage_probe_enabled:
            return ()
        try:
            from nifty_scalper_bot.infra.market_research_report import (
                runtime_research_log_lines,
            )
            from nifty_scalper_bot.ops.research_jobs import (
                read_manifest_epoch_statuses,
                read_status,
            )

            root = Path(__file__).resolve().parents[3]
            statuses = read_manifest_epoch_statuses(root)
            latest = read_status(root)
            if isinstance(latest, Mapping) and all(
                item.get("id") != latest.get("id") for item in statuses
            ):
                statuses.append(latest)
            return tuple(
                line
                for status in statuses
                for line in runtime_research_log_lines(status)
            )
        except Exception as exc:  # noqa: BLE001 - archive must survive
            LOGGER.warning(
                "RESEARCH_RUNTIME_STATUS_UNAVAILABLE error_type=%s",
                type(exc).__name__,
            )
        return ()

    @staticmethod
    def _runtime_report_groups(lines: tuple[str, ...]) -> list[tuple[str, ...]]:
        """Keep each report's existing status header and scoped session rows."""
        groups: list[list[str]] = []
        for line in lines:
            if line.startswith("RESEARCH_RUNTIME_STATUS "):
                groups.append([line])
            elif groups and line.startswith("RESEARCH_RUNTIME_SESSION "):
                groups[-1].append(line)
            else:
                raise ValueError("invalid_runtime_research_marker")
        return [tuple(group) for group in groups]

    @classmethod
    def _split_runtime_reports(
        cls, lines: tuple[str, ...]
    ) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
        """Dated reports belong to their source archive; undated reports stay local."""
        legacy: list[str] = []
        scoped: list[tuple[str, ...]] = []
        for group in cls._runtime_report_groups(lines):
            header = json.loads(group[0].split(" ", 1)[1])
            if all(
                isinstance(header.get(key), str)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", header[key])
                for key in ("start", "end")
            ):
                scoped.append(group)
            else:
                legacy.extend(group)
        return tuple(legacy), scoped

    def _publish_runtime_groups(self, groups: list[tuple[str, ...]]) -> bool:
        """Relay each scope independently, retaining failed groups for retry."""
        self._published_runtime_groups.intersection_update(groups)
        published = False
        first_error: Exception | None = None
        for group in groups:
            if group in self._published_runtime_groups:
                continue
            try:
                response = self._transport(
                    self._endpoint_url,
                    {"runtime_research_lines": list(group)},
                    self._timeout_seconds,
                )
                if response.get("ok") is not True:
                    raise RuntimeError("runtime research summary rejected")
            except Exception as exc:  # noqa: BLE001 - one date must not starve others
                LOGGER.warning(
                    "RESEARCH_RUNTIME_RELAY_FAILED error_type=%s", type(exc).__name__
                )
                if first_error is None:
                    first_error = exc
                continue
            self._published_runtime_groups.add(group)
            published = True
        if first_error is not None and not published:
            raise first_error
        return published

    def _send_archive(
        self,
        payload: dict[str, Any],
        current: datetime,
        replay_lines: tuple[str, ...],
    ) -> dict[str, Any]:
        """Append only bounded runtime telemetry, preserving the frozen journal."""
        text = str(payload["log_text"])
        if replay_lines:
            prefix = f"[{current.strftime('%Y-%m-%d %H:%M:%S')} IST] "
            text += "\n" + "\n".join(prefix + line for line in replay_lines)
        updated = dict(
            payload,
            captured_at=current.astimezone(timezone.utc).isoformat(),
            log_text=text,
            line_count=len(text.splitlines()),
            byte_count=len(text.encode("utf-8")),
        )
        response = self._transport(self._endpoint_url, updated, self._timeout_seconds)
        if response.get("ok") is not True:
            raise RuntimeError(f"daily log archive rejected: {response}")
        # The receiver replaces the session summary on a full archive write.
        # Invalidate only cached scoped reports that could have been stored there.
        day = str(payload["trading_date"])
        for group in tuple(self._published_runtime_groups):
            header = json.loads(group[0].split(" ", 1)[1])
            if header["start"] <= day <= header["end"]:
                self._published_runtime_groups.discard(group)
        return {
            "archived": True,
            "line_count": updated["line_count"],
            "finalized": bool(updated["finalized"]),
        }

    def _refresh_finalized_runtime(self, current: datetime) -> dict[str, Any]:
        """Do not reread journald or rescan the tape for a new worker result."""
        legacy, scoped = self._split_runtime_reports(self._runtime_lines())
        result = None
        if self._finalized_payload is not None:
            if legacy and legacy != self._finalized_runtime_lines:
                result = self._send_archive(self._finalized_payload, current, legacy)
                self._finalized_runtime_lines = legacy
        if self._publish_runtime_groups(scoped):
            return result or {"archived": True, "research_only": True}
        return result or {"archived": False, "reason": "already_finalized"}

    def archive_once(self, now: datetime | None = None) -> dict[str, Any]:
        current = (now or datetime.now(timezone.utc)).astimezone(_IST)
        if current.weekday() >= 5 or current.time() < _OPEN:
            if self._finalized_payload is not None:
                return self._refresh_finalized_runtime(current)
            _, scoped = self._split_runtime_reports(self._runtime_lines())
            if self._publish_runtime_groups(scoped):
                return {"archived": True, "research_only": True}
            return {"archived": False, "reason": "outside_session"}

        session_date = current.date()
        start = datetime.combine(session_date, _OPEN, tzinfo=_IST)
        close = datetime.combine(session_date, _CLOSE, tzinfo=_IST)
        settled = current >= close + _RESEARCH_SETTLE
        if settled and self._finalized_session_date == session_date:
            return self._refresh_finalized_runtime(current)
        end = min(current, close)
        text = self._log_reader(start, end)
        if not text.strip():
            return {"archived": False, "reason": "no_logs"}
        if self._capture_storage_probe_enabled:
            try:
                from nifty_scalper_bot.infra.market_research_report import (
                    capture_storage_status,
                )

                storage = capture_storage_status(session_date)
                prefix = f"[{current.strftime('%Y-%m-%d %H:%M:%S')} IST] "
                text += (
                    "\n"
                    + prefix
                    + "REPLAY_CAPTURE_STORAGE "
                    + json.dumps(storage, separators=(",", ":"), allow_nan=False)
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning(
                    "REPLAY_CAPTURE_STORAGE_UNAVAILABLE error_type=%s",
                    type(exc).__name__,
                )

        if self._broker_report is not None and not is_exchange_holiday(session_date):
            try:
                report = self._broker_report()
                encoded = json.dumps(report, separators=(",", ":"), allow_nan=False)
                # The quiet-mode archiver has no broker callback. Retain this
                # already-sanitized observation in the existing service journal.
                # The embedded observed_at remains the evidence clock.
                LOGGER.info("BROKER_RECONCILIATION %s", encoded)
                prefix = f"[{current.strftime('%Y-%m-%d %H:%M:%S')} IST] "
                text += "\n" + prefix + "BROKER_RECONCILIATION " + encoded
            except Exception as exc:  # diagnostics cannot interrupt log archival
                LOGGER.warning(
                    "BROKER_RECONCILIATION_ARCHIVE_FAILED error_type=%s",
                    type(exc).__name__,
                )

        replay_lines, scoped_reports = self._split_runtime_reports(
            self._runtime_lines()
        )

        # Keep replay and integrity sidecars out of the remote payload.
        # Run only after the final options session and writer settle window;
        # append bounded results to the already-authorized journal transport.
        retry_research = False
        if (
            settled
            and self._research_runner is not None
            and not is_exchange_holiday(session_date)
        ):
            try:
                from nifty_scalper_bot.infra.market_research_report import (
                    research_report_log_lines,
                )

                research = self._research_runner(session_date, text)
                retry_research = (
                    self._research_retry_date != session_date
                    and research.get("status") == "unavailable"
                    and research.get("blocker")
                    in {
                        "replay_capture_writer_not_settled",
                        "replay_archive_changed_between_passes",
                    }
                )
                lines_for_archive = research_report_log_lines(research)
            except Exception as exc:  # noqa: BLE001 - archive must survive
                LOGGER.warning(
                    "RESEARCH_POSTMARKET_UNAVAILABLE error_type=%s",
                    type(exc).__name__,
                )
                fallback = {
                    "v": 1,
                    "status": "unavailable",
                    "blocker": "postmarket_runner_failed",
                }
                lines_for_archive = [
                    "RESEARCH_SESSION_EVIDENCE "
                    + json.dumps(fallback, separators=(",", ":"))
                ]
            if lines_for_archive:
                prefix = f"[{current.strftime('%Y-%m-%d %H:%M:%S')} IST] "
                text += "\n" + "\n".join(prefix + line for line in lines_for_archive)
        # Keep the pre-open diagnostics out of the market-only research input.
        # The completed pre-open window needs reading only once per process/day.
        preopen = datetime.combine(session_date, _PREOPEN, tzinfo=_IST)
        if (
            self._startup_log_reader is not None
            and self._startup_evidence_date != session_date
        ):
            try:
                self._startup_evidence = self._startup_log_reader(preopen, start)
                self._startup_evidence_date = session_date
            except Exception as exc:  # noqa: BLE001 - archive must survive
                LOGGER.warning(
                    "PREOPEN_STARTUP_EVIDENCE_UNAVAILABLE error_type=%s",
                    type(exc).__name__,
                )
        if self._startup_evidence_date == session_date and self._startup_evidence:
            text = self._startup_evidence + "\n" + text
        if self._capture_storage_probe_enabled:
            # The release runner is outside the bot service's journal. Its
            # existing append-only file owns provenance for intraday restarts.
            try:
                release_path = (
                    Path(__file__).resolve().parents[3]
                    / "data"
                    / "release_restart_events.jsonl"
                )
                release_lines = _release_restart_lines(release_path, preopen, end)
                extra = [line for line in release_lines if line not in text]
                if extra:
                    text += "\n" + "\n".join(extra)
            except OSError as exc:
                LOGGER.warning(
                    "RELEASE_RESTART_PROVENANCE_UNAVAILABLE error_type=%s",
                    type(exc).__name__,
                )
        payload = {
            "trading_date": session_date.isoformat(),
            "captured_at": current.astimezone(timezone.utc).isoformat(),
            "source": "lightsail-journald",
            "build_sha": resolve_build_sha(),
            "log_text": text,
            "startup_audit": audit_session_startups(text),
            "first_log_at": (
                preopen
                if self._startup_evidence_date == session_date
                and self._startup_evidence
                else start
            )
            .astimezone(timezone.utc)
            .isoformat(),
            "last_log_at": end.astimezone(timezone.utc).isoformat(),
            "finalized": settled and not retry_research,
        }
        result = self._send_archive(payload, current, replay_lines)
        if retry_research:
            self._research_retry_date = session_date
        if payload["finalized"]:
            self._finalized_session_date = session_date
            if self._capture_storage_probe_enabled:
                # One frozen session payload only. The next finalized day
                # replaces it; worker status itself remains bounded.
                self._finalized_payload = payload
                self._finalized_runtime_lines = replay_lines
            # Publish after finalizing the session so the receiver can find it.
            # A failed historical date cannot undo a successful session upload.
            try:
                self._publish_runtime_groups(scoped_reports)
            except Exception as exc:  # noqa: BLE001 - retry on next archive poll
                LOGGER.warning(
                    "RESEARCH_RUNTIME_RELAY_DEFERRED error_type=%s", type(exc).__name__
                )
        return result

    def _read_startup_journal(self, start: datetime, end: datetime) -> str:
        result = subprocess.run(
            [
                "journalctl",
                "-u",
                self._service_name,
                "-u",
                "niftybot-autodeploy.service",
                "--since",
                start.isoformat(),
                "--until",
                end.isoformat(),
                "--grep",
                _PREOPEN_EVENT.pattern,
                "--no-pager",
                "-n",
                "400",
                "-o",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        # journalctl --grep returns 1 for an empty result, without an error.
        if (
            result.returncode == 1
            and not result.stdout.strip()
            and not result.stderr.strip()
        ):
            return ""
        if result.returncode != 0:
            raise RuntimeError("pre-open journal read failed")
        lines: list[str] = []
        for raw in result.stdout.splitlines():
            try:
                row = json.loads(raw)
                message = row["MESSAGE"]
                instant = datetime.fromtimestamp(
                    int(row["__REALTIME_TIMESTAMP"]) / 1_000_000, tz=_IST
                )
                if not isinstance(message, str) or not start <= instant < end:
                    continue
                event = _PREOPEN_EVENT.search(message)
                if event:
                    lines.append(
                        f"[{instant.strftime('%Y-%m-%d %H:%M:%S')} IST] {event.group()}"
                    )
            except (ValueError, TypeError, KeyError, OverflowError, OSError):
                continue
        return "\n".join(lines)

    def _read_journal(self, start: datetime, end: datetime) -> str:
        result = subprocess.run(
            [
                "journalctl",
                "-u",
                self._service_name,
                "--since",
                start.isoformat(),
                "--until",
                end.isoformat(),
                "--no-pager",
                "-o",
                "cat",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "journalctl failed")
        return result.stdout.rstrip()


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    timeout_seconds: float,
) -> Mapping[str, Any]:
    response = requests.post(
        url,
        json=dict(payload),
        timeout=timeout_seconds,
        headers={"Content-Type": "application/json", "X-Nifty-Source": "lightsail"},
    )
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, Mapping):
        raise RuntimeError("daily log archive returned a non-object response")
    return body


__all__ = [
    "DEFAULT_ARCHIVE_URL",
    "DailyLogArchiver",
    "archive_interval_seconds",
    "build_daily_log_archiver",
]
