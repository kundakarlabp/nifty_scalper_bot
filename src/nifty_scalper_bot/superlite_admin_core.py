"""Purpose: Provide bounded status and filesystem access for isolated admin UI.

Responsibilities:
- Read release state, engine health and bounded operator quality diagnostics.
- Report runtime provenance separately from checkout and cached Git refs.
- Verify host-local engine/admin/Streamlit HTTP liveness independently.
- Keep admin settings and journal operations outside the trading engine.

Boundaries: This control plane never owns strategy, broker or release activation.
Safety: Publish only fixed liveness fields; never expose secrets or internal URLs.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from fastapi import HTTPException, Request

APP_DIR = Path(os.getenv("BOT_APP_DIR", "/home/ubuntu/nifty_scalper_bot"))
ENV_PATH = Path(os.getenv("BOT_ENV_FILE", "/home/ubuntu/.config/niftybot/niftybot.env"))
STATUS_PATH = Path(os.getenv("BOT_UPDATE_STATUS_FILE", str(APP_DIR / "data/auto_update_status.json")))
ENGINE_URL = os.getenv("BOT_API_URL", "http://127.0.0.1:8080").rstrip("/")
ENGINE_SERVICE = os.getenv("BOT_SERVICE_NAME", "niftybot")
STREAMLIT_SERVICE = os.getenv("BOT_STREAMLIT_SERVICE_NAME", "niftybot-streamlit")
DEPLOY_SERVICE = os.getenv("BOT_DEPLOY_SERVICE_NAME", "niftybot-autodeploy.service")
SECRET_RE = re.compile(
    r"(?i)(api[_ -]?key|api[_ -]?secret|access[_ -]?token|request[_ -]?token|password)"
    r"\s*[:=]\s*\S+"
)
SELECTED_PAIR_LOG_PATTERNS = (
    re.compile(
        r"ACTIVE_DYNAMIC_BASKET_COMMITTED.*?selected_ce=(\S+).*?selected_pe=(\S+).*?atm_strike=(\S+)"
    ),
    re.compile(
        r"CONTRACT_SSOT_ATM_PAIR_SELECTED.*?selected_ce=(\S+).*?selected_pe=(\S+).*?atm_strike=(\S+)"
    ),
)
ENV_CACHE: dict[str, Any] = {"at": 0.0, "data": {}}
STATUS_CACHE: dict[str, Any] = {"at": 0.0, "data": {}}
OVERVIEW_CACHE: dict[str, Any] = {"at": 0.0, "data": {}}
SERVICE_HEALTH_CACHE: dict[str, Any] = {"at": 0.0, "data": {}}


def read_env() -> dict[str, str]:
    now = time.monotonic()
    if now - float(ENV_CACHE["at"]) < 3 and ENV_CACHE["data"]:
        return dict(ENV_CACHE["data"])
    data: dict[str, str] = {}
    try:
        for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            data[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    ENV_CACHE.update({"at": now, "data": dict(data)})
    return data


def write_env(updates: dict[str, str]) -> None:
    """Atomically update supplied keys and retain every unspecified credential."""
    existing = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    output: list[str] = []
    seen: set[str] = set()
    for raw in existing:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            output.append(raw)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in updates:
            output.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            output.append(raw)
    output.extend(f"{key}={value}" for key, value in updates.items() if key not in seen)
    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".niftybot.env.", dir=str(ENV_PATH.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            target.write("\n".join(output).rstrip() + "\n")
            target.flush()
            os.fsync(target.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, ENV_PATH)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    ENV_CACHE.update({"at": 0.0, "data": {}})


def same_origin(request: Request) -> None:
    """Keep the UI password-free while rejecting cross-site browser form posts."""
    source = request.headers.get("origin") or request.headers.get("referer")
    if source and urllib.parse.urlparse(source).netloc != request.headers.get("host", ""):
        raise HTTPException(status_code=403, detail="cross-origin request rejected")


def systemctl(*args: str) -> None:
    subprocess.Popen(
        ["sudo", "systemctl", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def restart(service: str) -> None:
    systemctl("restart", "--no-block", service)


def _http_json(path: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(ENGINE_URL + path, timeout=1.2) as response:
            value = json.loads(response.read().decode("utf-8"))
            if isinstance(value, dict):
                return value
            return {"_error": "ENGINE HTTP INVALID RESPONSE"}
    except TimeoutError:
        return {"_error": "ENGINE HTTP TIMEOUT"}
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, TimeoutError):
            return {"_error": "ENGINE HTTP TIMEOUT"}
        return {"_error": "ENGINE HTTP UNRESPONSIVE"}
    except (OSError, ValueError):
        return {"_error": "ENGINE HTTP UNRESPONSIVE"}


def _streamlit_reachable() -> bool:
    """Read the localhost Streamlit health path without following redirects."""
    connection = http.client.HTTPConnection("127.0.0.1", 8501, timeout=1.0)
    try:
        connection.request("GET", "/_stcore/health")
        response = connection.getresponse()
        return response.status == 200 and response.read(16).strip() == b"ok"
    except (OSError, TimeoutError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def service_health_snapshot() -> dict[str, Any]:
    """Expose a cached allowlisted probe of three independent local services.

    This tests HTTP liveness from the admin host, not external firewall reachability
    or permission to place an option trade. No broker, user or environment values
    are forwarded to API callers.
    """
    now = time.monotonic()
    if now - float(SERVICE_HEALTH_CACHE["at"]) < 10 and SERVICE_HEALTH_CACHE["data"]:
        return dict(SERVICE_HEALTH_CACHE["data"])
    live = _http_json("/livez")
    engine_ok = bool(live) and not bool(live.get("_error"))
    release = _update_state()
    raw_state = release.get("state")
    release_state = (
        raw_state
        if isinstance(raw_state, str) and re.fullmatch(r"[a-z_]{1,60}", raw_state)
        else "unknown"
    )
    result = {
        "scope": "host_local_only",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "engine_http_responsive": engine_ok,
        "engine_quiet": bool(live.get("quiet")) if engine_ok else None,
        "admin_http_responsive": True,
        "streamlit_http_responsive": _streamlit_reachable(),
        "release_state": release_state,
    }
    SERVICE_HEALTH_CACHE.update({"at": now, "data": dict(result)})
    return result


def _git_ref(ref: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(APP_DIR), "rev-parse", "--short", ref],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "—"


def bounded_logs(lines: int = 400, contains: str = "") -> str:
    limit = max(50, min(int(lines), 5000))
    try:
        result = subprocess.run(
            ["journalctl", "-u", ENGINE_SERVICE, "-n", str(limit), "--no-pager", "-o", "cat"],
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
        text = result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        text = ""
    rows = [SECRET_RE.sub(r"\1=[REDACTED]", row) for row in text.splitlines()]
    needle = contains.strip().lower()
    if needle:
        rows = [row for row in rows if needle in row.lower()]
    return "\n".join(rows)


def _parse_status_timestamp(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _update_state() -> dict[str, Any]:
    try:
        value = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        data = value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}
    transient = {
        "fetching",
        "validating",
        "deploying",
        "restarting",
        "recovering_runtime",
    }
    state = str(data.get("state") or "").lower()
    if state in transient:
        timeout = float(os.getenv("BOT_UPDATER_STALE_TIMEOUT_SECONDS", "900") or 900)
        raw_ts = data.get("updated_at") or data.get("updated_ts") or data.get("ts") or data.get("timestamp")
        parsed_ts = _parse_status_timestamp(raw_ts)
        if parsed_ts is None:
            stale = dict(data)
            stale["previous_state"] = data.get("state")
            stale["state"] = "stale_interrupted"
            stale["stale"] = True
            stale["stale_reason"] = "malformed_timestamp"
            stale["stale_after_seconds"] = timeout
            return stale
        age = time.time() - parsed_ts
        if age > timeout:
            stale = dict(data)
            stale["previous_state"] = data.get("state")
            stale["state"] = "stale_interrupted"
            stale["stale"] = True
            stale["stale_after_seconds"] = timeout
            return stale
    return data


def _service_process_known() -> bool | None:
    try:
        result = subprocess.run(["systemctl", "is-active", "--quiet", ENGINE_SERVICE], timeout=1.0, check=False)
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None


def _clean_selected_value(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text in {"None", "none", "null", "—", "-"} else text


def _normalise_selected_payload(payload: Mapping[str, Any] | None, *, source: str) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    ce = _clean_selected_value(
        payload.get("ce")
        or payload.get("selected_ce")
        or payload.get("atm_ce")
        or payload.get("call")
    )
    pe = _clean_selected_value(
        payload.get("pe")
        or payload.get("selected_pe")
        or payload.get("atm_pe")
        or payload.get("put")
    )
    atm = payload.get("atm") or payload.get("atm_strike") or payload.get("strike")
    if not ce and not pe:
        return {}
    result: dict[str, Any] = {"_source": source}
    if ce:
        result["ce"] = ce
    if pe:
        result["pe"] = pe
    if atm not in (None, ""):
        result["atm"] = atm
    for key in ("ce_ready", "pe_ready", "execution_ready", "evaluation_ready", "basket_version"):
        if key in payload:
            result[key] = payload[key]
    return result


def _extract_selected_from_structured(*payloads: Mapping[str, Any]) -> dict[str, Any]:
    for payload_index, payload in enumerate(payloads):
        if not isinstance(payload, Mapping):
            continue
        source_name = "health_trading" if payload_index == 0 else "trading_status"
        for key in ("selected", "selected_options", "active_selection", "active_basket"):
            selected = _normalise_selected_payload(payload.get(key), source=f"{source_name}.{key}")
            if selected:
                return selected
        selected = _normalise_selected_payload(payload, source=f"{source_name}.top_level")
        if selected:
            return selected
    return {}


def _extract_selected_from_logs(recent_logs: str) -> dict[str, Any]:
    for line in reversed(str(recent_logs or "").splitlines()):
        for pattern in SELECTED_PAIR_LOG_PATTERNS:
            match = pattern.search(line)
            if match:
                return {
                    "ce": match.group(1),
                    "pe": match.group(2),
                    "atm": match.group(3),
                    "_source": "journal:active_dynamic_basket" if "ACTIVE_DYNAMIC_BASKET_COMMITTED" in line else "journal:contract_ssot",
                }
    return {}


# fmt: off  # Keep the compact status contract legible and stable.
def quick_overview() -> dict[str, Any]:
    """Bounded, cached UI heartbeat; no git, journal, or systemctl calls.

    The expensive full diagnostic snapshot is available separately and never
    used for background browser polling. An engine timeout is not reported as
    healthy, and the operator-requested mode is never substituted for runtime.
    """
    now = time.monotonic()
    if now - float(OVERVIEW_CACHE["at"]) < 12 and OVERVIEW_CACHE["data"]:
        return dict(OVERVIEW_CACHE["data"])
    livez = _http_json("/livez")
    trading = _http_json("/health/trading")
    mode = _http_json("/trading/status")
    engine_ok = bool(livez) and not livez.get("_error")
    trading_ok = bool(trading) and not trading.get("_error")
    mode_ok = bool(mode) and not mode.get("_error")
    broker = trading.get("broker") if trading_ok else None
    broker = broker if isinstance(broker, dict) else {}
    update = _update_state()
    data = {
        "engine_ok": engine_ok,
        "bot_loaded": bool(livez.get("bot_loaded")) if engine_ok else False,
        "quiet": bool(livez.get("quiet")) if engine_ok else False,
        "broker_authenticated": (
            trading.get("broker_authentication")
            or broker.get("authentication")
            or "unknown"
        ) if trading_ok and engine_ok else "unknown",
        "mode": (
            str(mode.get("execution_mode") or mode.get("mode") or "UNKNOWN").upper()
            if engine_ok and mode_ok
            else str(livez.get("operating_mode") or "UNKNOWN").upper()
            if engine_ok and livez.get("quiet") is True
            else "UNKNOWN"
        ),
        "primary_blocker": (
            str(trading.get("primary_blocker") or "")
            if trading_ok
            else "auto_quiet"
            if livez.get("quiet") is True
            else "Trading status unavailable"
        ) if engine_ok else "Engine unreachable",
        "runtime_sha": str(trading.get("build_sha") or "") if trading_ok else "",
        "updater_state": str(update.get("state") or "unknown"),
        "updater_updated_at": str(update.get("updated_at") or ""),
        "checked_at": int(time.time()),
    }
    OVERVIEW_CACHE.update({"at": now, "data": dict(data)})
    return data


# fmt: on


def status_snapshot() -> dict[str, Any]:
    now = time.monotonic()
    if now - float(STATUS_CACHE["at"]) < 5 and STATUS_CACHE["data"]:
        return dict(STATUS_CACHE["data"])
    livez = _http_json("/livez")
    trading = _http_json("/health/trading")
    mode = _http_json("/trading/status")
    engine_http_responsive = all(
        payload and not payload.get("_error") for payload in (livez, trading, mode)
    )
    blockers = [
        str(value) for value in trading.get("blockers") or [] if str(value).strip()
    ]
    execution_only = {
        "not_live_mode",
        "market_closed",
        "exchange_holiday",
        "outside_session",
    }
    operational_blockers = [value for value in blockers if value not in execution_only]
    selected_options = _extract_selected_from_structured(trading, mode)
    if not selected_options:
        selected_options = _extract_selected_from_logs(bounded_logs(180))
    selected_source = (
        selected_options.pop("_source", None)
        if isinstance(selected_options, dict)
        else None
    )
    checkout, remote = _git_ref("HEAD"), _git_ref("origin/main")
    runtime_sha = str(trading.get("build_sha") or mode.get("build_sha") or "").strip()
    running = runtime_sha[:7] if runtime_sha else "—"
    runtime_checkout_mismatch = bool(
        runtime_sha
        and checkout not in {"", "—"}
        and not runtime_sha.startswith(checkout)
    )
    # The engine owns these counters. Do not derive unique setups or trades
    # from repeated strategy evaluation occurrences or bounded log lines.
    signals = trading.get("signal_observability") or {}
    if not isinstance(signals, dict):
        signals = {}
    no_trade = trading.get("no_trade_diagnostics") or {}
    if not isinstance(no_trade, dict):
        no_trade = {}
    risk = trading.get("effective_risk_policy") or {}
    if not isinstance(risk, dict):
        risk = {}
    regime = signals.get("regime_evidence") or {}
    if not isinstance(regime, dict):
        regime = {}
    scorecard = {
        "scope": "current_engine_snapshot_not_full_session",
        "available": engine_http_responsive and bool(trading),
        "runner_last_eval_age_sec": signals.get("last_eval_age_sec"),
        "strategy_evaluation_basis": no_trade.get("basis"),
        "strategy_evaluations": no_trade.get("strategy_evaluations"),
        "dominant_rejection_reasons": no_trade.get("dominant_rejection_reasons"),
        "top_no_vote_reason_by_strategy": no_trade.get(
            "top_no_vote_reason_by_strategy"
        ),
        "risk_limited_contracts": no_trade.get("risk_limited_contracts"),
        "rejection_count_basis": "evaluations_not_unique_setups",
        "candidate_generated_since_start": no_trade.get(
            "candidate_generated_since_start"
        ),
        "candidate_approved_since_start": no_trade.get(
            "candidate_approved_since_start"
        ),
        "no_trade_reason": no_trade.get("reason"),
        "market_regime": regime.get("stable_regime"),
        "market_regime_reason": regime.get("stable_reason"),
        "latest_execution_rejection": signals.get("latest_execution_rejection"),
        "regime_confidence": regime.get("stable_confidence"),
        "risk_known": risk.get("known"),
        "per_trade_risk_pct": risk.get("per_trade_risk_pct"),
        "per_trade_budget_rupees": risk.get("per_trade_budget_rupees"),
        "daily_loss_cap_rupees": risk.get("max_day_loss_rupees"),
        "performance_evidence": "canonical_ledger_report_required",
    }
    strategy_readiness = trading.get("strategy_readiness") or {}
    if not engine_http_responsive:
        strategy_readiness = {}
    proof = (
        livez.get("install_proof")
        or trading.get("install_proof")
        or mode.get("install_proof")
    )
    data = {
        "service_process_known": _service_process_known(),
        "engine_liveness": (
            {"responsive": True, "loaded": livez.get("bot_loaded") is True}
            if livez and not livez.get("_error")
            else {"responsive": False, "loaded": None}
        ),
        "install_proof": proof if isinstance(proof, dict) else {},
        "process_up": bool(livez) and engine_http_responsive,
        "engine_http_responsive": engine_http_responsive,
        "engine_http_status": (
            "RESPONSIVE"
            if engine_http_responsive
            else (
                livez.get("_error")
                or trading.get("_error")
                or mode.get("_error")
                or "ENGINE HTTP UNRESPONSIVE"
            )
        ),
        "quiet": livez.get("quiet") is True and not livez.get("_error"),
        "bot_loaded": bool(livez.get("bot_loaded")) if engine_http_responsive else None,
        "engine_loaded": (
            bool(livez.get("bot_loaded")) if engine_http_responsive else False
        ),
        "operational_ready": bool(livez.get("bot_loaded"))
        and engine_http_responsive
        and not operational_blockers,
        "evaluation_ready": (
            trading.get("evaluation_ready", trading.get("ready"))
            if engine_http_responsive
            else None
        ),
        "live_orders_armed": (
            bool(trading.get("live_orders_armed")) if engine_http_responsive else False
        ),
        "broker_authenticated": (
            (
                trading.get("broker_authentication")
                or (trading.get("broker") or {}).get("authentication")
                or "unknown"
            )
            if engine_http_responsive
            else "unknown"
        ),
        "reconciled": (
            (trading.get("reconciliation") or {}).get("completed")
            if engine_http_responsive
            else None
        ),
        "mode": str(
            mode.get("execution_mode")
            or ("ENGINE HTTP TIMEOUT" if not engine_http_responsive else "UNKNOWN")
        ).upper(),
        "broker": trading.get("broker") or {},
        "reconciliation": trading.get("reconciliation") or {},
        "strategy_readiness": strategy_readiness,
        "primary_blocker": trading.get("primary_blocker")
        or (blockers[0] if blockers else None),
        "blockers": blockers,
        "operational_blockers": operational_blockers,
        "selected": selected_options,
        "selected_source": selected_source,
        "running": running,
        "runtime_sha": runtime_sha,
        "checkout_sha": checkout,
        "remote": remote,
        "remote_source": "cached_local_origin/main",
        "runtime_checkout_mismatch": runtime_checkout_mismatch,
        "stale": bool(
            runtime_sha
            and remote not in {"—", ""}
            and not runtime_sha.startswith(remote)
        ),
        "status_checked_at": int(time.time()),
        "trade_pipeline": (
            trading.get("trade_pipeline_state") or {} if engine_http_responsive else {}
        ),
        "updater": _update_state(),
        "trade_scorecard": scorecard,
    }
    STATUS_CACHE.update({"at": now, "data": dict(data)})
    return data


def exchange_request_token(
    api_key: str, api_secret: str, request_token: str
) -> tuple[bool, str]:
    try:
        checksum = hashlib.sha256(
            (api_key + request_token + api_secret).encode()
        ).hexdigest()
        payload = urllib.parse.urlencode(
            {"api_key": api_key, "request_token": request_token, "checksum": checksum}
        ).encode()
        request = urllib.request.Request(
            "https://api.kite.trade/session/token",
            data=payload,
            headers={
                "X-Kite-Version": "3",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
        token = str((result.get("data") or {}).get("access_token") or "")
        return (True, token) if token else (False, "access token missing in broker response")
    except Exception as exc:
        return False, str(exc)[:160]
