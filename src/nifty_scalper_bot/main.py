"""Purpose: Host the production FastAPI process and its trading runtime lifecycle.

Responsibilities: Initialize canonical settings, supervise the app background task,
expose /livez, /readyz, /releasez and structured health/status diagnostics,
and authenticate host-local administrative daily-risk requests,
and provide explicit startup/shutdown management.
Health also reports effective, read-only canonical risk settings and a safe
allowlisted summary of the actual loaded runtime strategy profile.
Health labels separate execution permission from observed signal pipeline activity;
failed contextless startup reports fixed nonsecret broker dependency codes.
Lifespan supplies the existing engine context to the archive's broker audit.
Read-only status unifies source-owned per-symbol feed proof, tick percentiles,
strategy evidence, risk readiness, and last historical execution rejection.
Key interfaces: lifespan, livez, readyz and trading/status handlers.
Boundaries: This HTTP shell does not own market direction, risk or order policy;
core/app.py orchestrates the trading components.
Safety: A responsive HTTP server is not proof of a trading-ready broker session;
failed startup must remain observable and must not report false readiness.
"""

import asyncio
import logging
import os
import socket
import sys
from contextlib import asynccontextmanager, suppress
from importlib import import_module
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from nifty_scalper_bot.config.defaults import (
    DEFAULT_OPTION_EXEC_MIN_BARS as _DEFAULT_OPT_MIN_BARS,
)
from nifty_scalper_bot.config.paths import get_data_dir
from nifty_scalper_bot.core.runtime_install_proof import build_runtime_install_proof
from nifty_scalper_bot.infra.broker_reconciliation import read_broker_reconciliation
from nifty_scalper_bot.infra.scheduled_tasks import (
    get_trade_replication_status,
    start_daily_log_archive_task,
    start_replay_compaction_task,
    start_runtime_heartbeat_task,
    start_trade_replication_task,
)
from nifty_scalper_bot.journal.trade_ledger import load_trade_ledger_rows
from nifty_scalper_bot.utils.async_helpers import safe_task
from nifty_scalper_bot.utils.errors import (
    BrokerAuthenticationError,
    BrokerBalanceUnavailableError,
)
from nifty_scalper_bot.utils.metrics import ensure_multiproc_dir

# -------------------------------------------------------
# BASIC PROCESS SETUP - PRODUCTION-GRADE ENV LOADING
# -------------------------------------------------------

sys.stdout.reconfigure(line_buffering=True)


def _load_env_file() -> None:
    """Initialize the canonical settings loader; never search dotenv here.

    Importing settings runs its validated, fail-closed bootstrap once per
    process. Repeated imports cannot introduce another configuration path.
    """
    import_module("nifty_scalper_bot.config.settings")


def _ensure_data_directory() -> None:
    """Ensure canonical DATA_DIR exists. Args: none. Returns: None. Raises: OSError."""
    data_dir = get_data_dir()
    os.environ["DATA_DIR"] = str(data_dir)
    print(f"✅ DATA DIRECTORY: {data_dir}", flush=True)


_load_env_file()
_ensure_data_directory()

# Prepare the Prometheus multiprocess directory before any child process or
# metric collector reads the env var.  ``ensure_multiproc_dir`` is idempotent
# and tolerates read-only filesystems — it falls back to a PID-scoped dir or
# disables multiprocess mode entirely without raising.
try:
    _PROM_DIR = ensure_multiproc_dir(clear_stale=True)
    if _PROM_DIR is not None:
        print(f"✅ PROMETHEUS_MULTIPROC_DIR={_PROM_DIR}", flush=True)
    else:
        print(
            "⚠️ PROMETHEUS_MULTIPROC_DIR unavailable — metrics in-process only",
            flush=True,
        )
except Exception as _prom_exc:  # pragma: no cover - defensive
    print(f"⚠️ Prometheus dir setup failed: {_prom_exc}", flush=True)

logging.basicConfig(level="INFO", stream=sys.stdout)
LOG = logging.getLogger("nifty_scalper_bot.main")
STARTUP_INSTANCE_ID = os.getenv("STARTUP_INSTANCE_ID") or uuid4().hex
STARTUP_HOSTNAME = socket.gethostname()
from nifty_scalper_bot.config.env_utils import resolve_build_sha

STARTUP_BUILD_SHA = resolve_build_sha()
_BOT_START_GUARD = False
print(
    "🚀 PYTHON START: Initializing "
    f"startup_instance={STARTUP_INSTANCE_ID} "
    f"pid={os.getpid()} hostname={STARTUP_HOSTNAME} "
    f"build_sha={STARTUP_BUILD_SHA}",
    flush=True,
)


# -------------------------------------------------------
# FASTAPI LIFESPAN (SUPERVISOR ONLY)
# -------------------------------------------------------


def _try_acquire_bot_start_guard() -> bool:
    """Acquire process-local trading-engine startup guard if available."""

    global _BOT_START_GUARD
    if _BOT_START_GUARD:
        return False
    _BOT_START_GUARD = True
    return True


def _release_bot_start_guard() -> None:
    """Release process-local trading-engine startup guard."""

    global _BOT_START_GUARD
    _BOT_START_GUARD = False


_EVENT_LOOP_LAG_MS = 0.0


async def _event_loop_lag_monitor() -> None:
    global _EVENT_LOOP_LAG_MS
    threshold_ms = float(os.getenv("EVENT_LOOP_LAG_WARN_MS", "500") or 500)
    interval_s = float(os.getenv("EVENT_LOOP_LAG_INTERVAL_SECONDS", "0.5") or 0.5)
    last_warn = 0.0
    loop = asyncio.get_running_loop()
    expected = loop.time() + interval_s
    while True:
        await asyncio.sleep(interval_s)
        now = loop.time()
        lag_ms = max(0.0, (now - expected) * 1000.0)
        _EVENT_LOOP_LAG_MS = lag_ms
        expected = now + interval_s
        if lag_ms >= threshold_ms and now - last_warn >= 30.0:
            last_warn = now
            pending = None
            drain_state = None
            quote_inflight = None
            persistence_state = None
            try:
                ctx = _latest_context()
                mdm = (
                    getattr(ctx, "market_data_manager", None)
                    if ctx is not None
                    else None
                )
                stats_fn = getattr(mdm, "get_tick_pressure_stats", None)
                if callable(stats_fn):
                    stats = stats_fn() or {}
                    pending = stats.get("pending_ticks")
                    drain_state = {
                        "scheduled": stats.get("drain_scheduled"),
                        "active": stats.get("active_drains"),
                    }
                datahub = getattr(ctx, "data_hub", None) if ctx is not None else None
                inflight_fn = getattr(datahub, "quote_checkpoint_inflight", None)
                if callable(inflight_fn):
                    quote_inflight = inflight_fn()
                status_fn = getattr(datahub, "persistence_status", None)
                if callable(status_fn):
                    persistence_state = status_fn()
            except Exception:
                pass
            LOG.warning(
                "EVENT_LOOP_LAG_HIGH lag_ms=%.1f tick_pending=%s drain_state=%s quote_checkpoint_inflight=%s persistence_state=%s",
                lag_ms,
                pending,
                drain_state,
                quote_inflight,
                persistence_state,
            )


async def _run_bot_background(
    app: FastAPI,
    *,
    startup_delay: float = 5.0,
    app_factory=None,
) -> None:
    """Start the trading engine once for a FastAPI process lifespan."""

    if not _try_acquire_bot_start_guard():
        LOG.error(
            "Duplicate trading-engine startup blocked "
            "startup_instance=%s pid=%s hostname=%s build_sha=%s",
            STARTUP_INSTANCE_ID,
            os.getpid(),
            STARTUP_HOSTNAME,
            STARTUP_BUILD_SHA,
        )
        return

    try:
        print("⏳ BACKGROUND: Waiting 5s for Server Port Bind...", flush=True)
        await asyncio.sleep(startup_delay)
        app.state.bot_starting = True

        print("📦 BACKGROUND: Importing Trading Engine...", flush=True)
        if app_factory is None:
            from nifty_scalper_bot.core.app import NiftyScalperApp

            app_factory = NiftyScalperApp

        print("🤖 BACKGROUND: Initializing Bot...", flush=True)
        bot = app_factory()
        app.state.bot = bot

        print("▶️ BACKGROUND: Starting Trading Loop...", flush=True)
        await bot.start()
        app.state.bot_started = True
        app.state.bot_starting = False

        print("🟢 BACKGROUND: Bot fully operational", flush=True)

    except asyncio.CancelledError:
        print("🛑 BACKGROUND: Task Cancelled", flush=True)
        raise

    except Exception as exc:
        app.state.bot_error = str(exc)
        # The raw exception may contain confidential broker details. Export
        # only an explicit typed classification through the heartbeat surface.
        app.state.bot_startup_failure_code = (
            "broker_authentication_invalid"
            if isinstance(exc, BrokerAuthenticationError)
            else (
                "broker_balance_unavailable"
                if isinstance(exc, BrokerBalanceUnavailableError)
                else "startup_failed"
            )
        )
        app.state.bot_started = False
        app.state.bot_starting = False
        print(f"⚠️ BOT STARTUP WARNING: {exc}", flush=True)
        warmup_tokens = ("WARMING_UP", "DATA_WARMUP", "HISTORICAL_READY")
        is_warmup_like = any(token in str(exc).upper() for token in warmup_tokens)
        if is_warmup_like:
            LOG.info(
                "run_bot_background warmup continuation: %s",
                exc,
            )
            LOG.warning("Condition met: bot entered warmup mode after startup delay")
        else:
            LOG.error("Failure in run_bot_background: %s", exc, exc_info=exc)
            LOG.warning(
                "Condition met: bot entered degraded mode after startup failure"
            )

    finally:
        _release_bot_start_guard()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bot = None
    app.state.bot_error = None
    app.state.bot_startup_failure_code = None
    app.state.bot_started = False
    app.state.bot_starting = False
    app.state.startup_instance_id = STARTUP_INSTANCE_ID
    app.state.startup_pid = os.getpid()
    app.state.startup_hostname = STARTUP_HOSTNAME
    app.state.startup_build_sha = STARTUP_BUILD_SHA

    replication_task = start_trade_replication_task(get_data_dir() / "trades.db")
    log_archive_task = start_daily_log_archive_task(
        broker_report=lambda: read_broker_reconciliation(_latest_context()),
    )
    replay_compaction_task = start_replay_compaction_task()
    heartbeat_task = start_runtime_heartbeat_task()
    task = safe_task(_run_bot_background(app))
    lag_task = safe_task(_event_loop_lag_monitor())
    yield

    try:
        for running_task in (
            replication_task,
            log_archive_task,
            replay_compaction_task,
            heartbeat_task,
            task,
            lag_task,
        ):
            if running_task is not None and not running_task.done():
                running_task.cancel()
                with suppress(asyncio.CancelledError):
                    await running_task
        if app.state.bot:
            await app.state.bot.stop()
    except Exception:
        __import__("logging").getLogger(__name__).exception(
            "[CRITICAL] unhandled exception", exc_info=True
        )


# -------------------------------------------------------
# FASTAPI APP
# -------------------------------------------------------

app = FastAPI(lifespan=lifespan)
app.state.bot = None
app.state.bot_error = None
app.state.bot_startup_failure_code = None
app.state.bot_started = False
app.state.bot_starting = False

# Browser admin dashboard (credentials, logs, daily token, restart) for
# non-technical operation on a plain VM. Routes are password-protected.
try:
    from nifty_scalper_bot.admin_dashboard import router as _admin_router

    app.include_router(_admin_router)
except Exception as _admin_exc:  # noqa: BLE001
    import logging as _logging

    _logging.getLogger(__name__).warning("admin dashboard not mounted: %s", _admin_exc)


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Nifty Scalper Bot",
        "startup_instance_id": STARTUP_INSTANCE_ID,
        "pid": os.getpid(),
        "hostname": STARTUP_HOSTNAME,
        "build_sha": STARTUP_BUILD_SHA,
    }


@app.get("/health")
def health():
    return readyz()


@app.get("/diagnostics/completed-trades")
def completed_trades(limit: int = 100):
    """Return bounded read-only rows from the canonical completed-trade ledger."""
    rows = load_trade_ledger_rows(get_data_dir() / "trades.db", limit=limit)
    return {
        "source": "trade_ledger",
        "count": len(rows),
        "limit": max(1, min(1000, int(limit))),
        "trades": rows,
        "build_sha": STARTUP_BUILD_SHA,
    }


@app.get("/livez")
def livez():
    return {
        "status": "alive",
        "bot_loaded": app.state.bot is not None,
        "engine_http_responsive": True,
        "event_loop_lag_ms": round(float(_EVENT_LOOP_LAG_MS), 3),
        "install_proof": build_runtime_install_proof(_latest_context()),
    }


def _latest_context() -> Any:
    bot = getattr(app.state, "bot", None)
    ctx = getattr(bot, "_ctx", None)
    if ctx is not None:
        return ctx
    try:
        from nifty_scalper_bot.core.app import get_latest_bot_context

        return get_latest_bot_context()
    except Exception:
        return None


def _require_local_risk_command(request: Request, action: str) -> None:
    """Require an unproxied loopback peer and a recent signed owner command."""
    from nifty_scalper_bot.admin_owner_auth import verify_local_engine_command

    peer = request.client.host if request.client else ""
    if peer not in {"127.0.0.1", "::1"} or any(
        key in request.headers for key in ("x-forwarded-for", "forwarded", "x-real-ip")
    ):
        raise HTTPException(status_code=403, detail="risk_control_loopback_only")
    token = request.headers.get("x-nifty-internal-command", "")
    if not verify_local_engine_command(token, action):
        raise HTTPException(status_code=403, detail="risk_control_authorization_failed")


def _risk_control_state(ctx: Any) -> dict[str, Any]:
    """Report the actual engine risk-switch budget, not cash affordability."""
    risk = getattr(ctx, "risk_manager", None)
    if risk is None:
        risk = getattr(getattr(ctx, "order_manager", None), "_risk_manager", None)
    if risk is None:
        raise HTTPException(status_code=503, detail="live_risk_manager_unavailable")
    switches = getattr(risk, "_switches", None)
    if switches is None:
        raise HTTPException(status_code=503, detail="live_risk_switches_unavailable")
    cap = float(switches.max_day_loss)
    loss = float(switches.day_loss())
    manager = getattr(risk, "position_manager", None)
    date_reader = getattr(manager, "_trading_date_ist", None)
    today = str(date_reader()) if callable(date_reader) else ""
    return {
        "trading_date": today,
        "daily_loss_cap": round(cap, 2),
        "day_loss_since_reset": round(loss, 2),
        "remaining_daily_risk_budget": round(max(cap - loss, 0.0), 2),
        "reset_applied_today": bool(
            today and getattr(risk, "_operator_reset_trading_date", "") == today
        ),
        "consecutive_losses": int(switches.consecutive_losses()),
        "cooldown_remaining_seconds": round(switches.cooldown_remaining(), 1),
        "breaker_tripped": bool(getattr(risk, "_breaker_tripped", False)),
        "breaker_reason": str(getattr(risk, "_breaker_reason", "") or "")[:120],
    }


@app.get("/internal/admin/risk/status")  # type: ignore[untyped-decorator]
def local_risk_status(request: Request) -> dict[str, Any]:
    _require_local_risk_command(request, "risk_status")
    ctx = _latest_context()
    if ctx is None:
        raise HTTPException(status_code=503, detail="live_engine_unavailable")
    return _risk_control_state(ctx)


@app.post("/internal/admin/risk/reset-day")  # type: ignore[untyped-decorator]
def local_risk_reset(request: Request) -> dict[str, Any]:
    """One verified host-local operator rebase; no restart or broker order."""
    _require_local_risk_command(request, "risk_reset")
    ctx = _latest_context()
    if ctx is None:
        raise HTTPException(status_code=503, detail="live_engine_unavailable")
    if (
        not bool(getattr(ctx, "position_reconciliation_completed", False))
        or bool(getattr(ctx, "position_reconciliation_failed", False))
        or bool(getattr(ctx, "unprotected_broker_positions", None))
    ):
        raise HTTPException(status_code=409, detail="broker_reconciliation_unverified")
    risk = getattr(ctx, "risk_manager", None)
    if risk is None:
        risk = getattr(getattr(ctx, "order_manager", None), "_risk_manager", None)
    manager = getattr(risk, "position_manager", None)
    if (
        manager is None
        or not callable(getattr(manager, "get_all_positions", None))
        or not callable(getattr(manager, "get_pending_orders", None))
    ):
        raise HTTPException(status_code=503, detail="position_state_unavailable")
    if manager.get_all_positions() or manager.get_pending_orders():
        raise HTTPException(status_code=409, detail="broker_positions_or_orders_open")
    resetter = getattr(risk, "operator_reset_daily_loss_budget", None)
    if not callable(resetter):
        raise HTTPException(status_code=503, detail="live_risk_manager_unavailable")
    try:
        result = resetter()
    except ValueError as exc:
        if str(exc) == "daily_risk_reset_already_applied":
            raise HTTPException(status_code=409, detail=str(exc)) from None
        raise HTTPException(
            status_code=503, detail="daily_risk_state_unverified"
        ) from None
    except Exception:
        LOG.exception("OPERATOR_DAILY_RISK_RESET_FAILED")
        raise HTTPException(status_code=503, detail="daily_risk_reset_failed") from None
    return {"state": "applied", "risk": _risk_control_state(ctx), "prior": result}


def _context_blockers(ctx) -> list[str]:  # noqa: ANN001
    blockers: list[str] = []
    decision = getattr(ctx, "readiness_decision", None)
    decision_blockers = list(getattr(decision, "blocker_list", ()) or ())
    blockers.extend(str(item) for item in decision_blockers if item)
    if bool(getattr(ctx, "broker_auth_invalid", False)):
        blockers.append("broker_auth_invalid")
    if not bool(getattr(ctx, "broker_balance_valid", False)):
        blockers.append("broker_balance_unavailable")
    if bool(getattr(ctx, "position_reconciliation_failed", False)):
        blockers.append("position_reconciliation_failed")
    if not bool(getattr(ctx, "position_reconciliation_completed", False)):
        blockers.append("position_reconciliation_incomplete")
    if bool(getattr(ctx, "unprotected_broker_positions", set())):
        blockers.append("unprotected_broker_position")
    live_block_reason = getattr(ctx, "live_block_reason", None)
    if live_block_reason:
        reason = str(live_block_reason).split(":", 1)[-1]
        if reason:
            blockers.append(reason)
    return list(dict.fromkeys(blockers))


_NON_OPERATIONAL_READYZ_BLOCKERS = {
    "market_closed",
    "exchange_holiday",
    "outside_session",
}


def _symbol_bar_counts(ctx, symbol):  # noqa: ANN001
    if not symbol:
        return {"mdm": 0, "runner": 0, "indicator": 0}
    mdm = getattr(ctx, "market_data_manager", None)
    runner = getattr(ctx, "strategy_runner", None)
    try:
        mdm_count = (
            int(mdm.ohlc_count(symbol))
            if callable(getattr(mdm, "ohlc_count", None))
            else len(mdm.get_ohlc_bars(symbol) or [])
        )
    except Exception:
        mdm_count = 0
    try:
        runner_count = (
            int(runner.runner_history_count(symbol))
            if callable(getattr(runner, "runner_history_count", None))
            else 0
        )
    except Exception:
        runner_count = 0
    try:
        indicator_count = (
            int(runner.indicator_history_count(symbol))
            if callable(getattr(runner, "indicator_history_count", None))
            else 0
        )
    except Exception:
        indicator_count = 0
    return {"mdm": mdm_count, "runner": runner_count, "indicator": indicator_count}


def _broker_session_status(ctx):  # noqa: ANN001
    feed_authentication_proven = False
    feed_health_getter = getattr(
        getattr(ctx, "market_data_manager", None), "trading_feed_health", None
    )
    if callable(feed_health_getter):
        try:
            feed_health = feed_health_getter()
            symbol_readiness = (
                feed_health.get("required_symbol_readiness", {})
                if isinstance(feed_health, dict)
                else {}
            )
            feed_authentication_proven = any(
                bool(readiness.get("ready"))
                and bool(readiness.get("subscription_confirmed"))
                and bool(readiness.get("current_generation_tick_received"))
                for readiness in symbol_readiness.values()
                if isinstance(readiness, dict)
            )
        except Exception:  # noqa: BLE001 - health reporting must remain available
            feed_authentication_proven = False
    market_data_authenticated = bool(
        getattr(ctx, "market_data_authenticated", False)
        or getattr(ctx, "broker_authenticated", False)
        or getattr(ctx, "broker_auth_verified", False)
        or feed_authentication_proven
    )
    funds_endpoint_verified = bool(getattr(ctx, "broker_balance_valid", False))
    order_manager = getattr(ctx, "order_manager", None) or getattr(
        ctx, "runtime_order_manager", None
    )
    order_endpoint_verified = bool(
        getattr(ctx, "order_endpoint_verified", False)
        or getattr(ctx, "broker_order_endpoint_verified", False)
        or getattr(order_manager, "order_endpoint_verified", False)
        or getattr(order_manager, "broker_order_endpoint_verified", False)
    )
    auth_invalid = bool(
        getattr(ctx, "broker_auth_invalid", False)
        or getattr(ctx, "broker_session_invalid", False)
    )
    if auth_invalid:
        state = "invalid"
        authentication_known = True
    elif order_endpoint_verified:
        state = "order_verified"
        authentication_known = True
    elif funds_endpoint_verified:
        state = "funds_verified"
        authentication_known = True
    elif market_data_authenticated:
        state = "market_data_only"
        authentication_known = True
    else:
        state = "unknown"
        authentication_known = False
    return {
        "broker_session_state": state,
        "authentication_known": authentication_known,
        "market_data_authenticated": market_data_authenticated,
        "funds_endpoint_verified": funds_endpoint_verified,
        "order_endpoint_verified": order_endpoint_verified,
        # Successful fills from a previous run do not prove that the
        # current process has validated a fresh order request.
        "order_endpoint_verification_scope": "process_local",
        "order_endpoint_verification_state": (
            "verified" if order_endpoint_verified else "not_yet_proven_by_live_order"
        ),
        "order_endpoint_verification_required_for_readiness": False,
    }


def _live_order_readiness(ctx, *, blockers=None):  # noqa: ANN001
    blockers = list(blockers or _context_blockers(ctx))
    broker_status = _broker_session_status(ctx)
    reconciliation_completed = bool(
        getattr(ctx, "position_reconciliation_completed", False)
    )
    reconciliation_failed = bool(getattr(ctx, "position_reconciliation_failed", False))
    unresolved = bool(
        getattr(ctx, "unprotected_broker_positions", set())
        or getattr(ctx, "unresolved_reconciliation_symbols", set())
    )
    mdm = getattr(ctx, "market_data_manager", None)
    pipeline_overloaded = bool(getattr(mdm, "pipeline_overloaded", False))
    ready = bool(
        broker_status["funds_endpoint_verified"]
        and reconciliation_completed
        and not reconciliation_failed
        and not unresolved
        and bool(
            getattr(ctx, "evaluation_ready", getattr(ctx, "data_hard_ready", False))
        )
        and not pipeline_overloaded
        and not blockers
    )
    missing = []
    if not broker_status["funds_endpoint_verified"]:
        missing.append("funds_endpoint_unverified")
    if not reconciliation_completed:
        missing.append("position_reconciliation_incomplete")
    if reconciliation_failed:
        missing.append("position_reconciliation_failed")
    if unresolved:
        missing.append("unprotected_or_unresolved_position")
    if pipeline_overloaded:
        missing.append("data_pipeline_overloaded")
    missing.extend(str(b) for b in blockers if b)
    return {"ready": ready, "missing": list(dict.fromkeys(missing))}


def _signal_observability(ctx: Any) -> dict[str, Any]:
    """Return bounded, read-only strategy observability for health consumers."""
    runner = getattr(ctx, "strategy_runner", None)
    getter = getattr(runner, "get_status", None)
    if not callable(getter):
        return {}
    try:
        status = dict(getter() or {})
    except Exception:
        return {}
    # Use the production builder's already-captured profile, not legacy YAML,
    # and expose only strategy names/roles (never decision_environment values).
    profile = getattr(runner, "_strategy_profile", None)
    if not isinstance(profile, dict):
        profile = {}
    configured = profile.get("strategies")
    effective_profile: dict[str, Any] = {"known": False}
    if isinstance(configured, dict) and all(
        isinstance(configured.get(field), list)
        for field in ("active", "trigger_capable", "context_only")
    ):
        effective_profile = {
            "known": True,
            "version": profile.get("version"),
            "mode": configured.get("mode"),
            "active": list(configured["active"]),
            "trigger_capable": list(configured["trigger_capable"]),
            "context_only": list(configured["context_only"]),
        }
    # Read the same central regime authority used by the strategy manager.
    # Without this, "non_breakout_regime" cannot be differentiated from stale
    # or under-evidenced regime state in the production health response.
    regime_evidence: dict[str, Any] = {}
    strategy_manager = getattr(runner, "_strategy_manager", None)
    regime_manager = getattr(strategy_manager, "_regime_manager", None)
    if regime_manager is not None:
        try:
            stable = regime_manager.get_latest_snapshot()
            raw_getter = getattr(regime_manager, "get_raw_snapshot", None)
            raw = raw_getter() if callable(raw_getter) else None
            regime_evidence = {
                "stable_regime": getattr(stable, "regime", None),
                "stable_symbol": getattr(stable, "symbol", None),
                "stable_confidence": getattr(stable, "confidence", None),
                "stable_reason": getattr(stable, "reason", None),
                "stable_updated_at": getattr(stable, "updated_at", None),
                "raw_regime": getattr(raw, "regime", None),
                "raw_symbol": getattr(raw, "symbol", None),
                "raw_confidence": getattr(raw, "confidence", None),
                "raw_reason": getattr(raw, "reason", None),
                "raw_updated_at": getattr(raw, "updated_at", None),
            }
        except Exception:
            regime_evidence = {"diagnostic_error": "regime_snapshot_unavailable"}
    return {
        "regime_evidence": regime_evidence,
        "effective_strategy_profile": effective_profile,
        "runner_tick_count": status.get("tick_count"),
        "phase9_evaluation_count": status.get("phase9_evaluation_count"),
        "legacy_activity_count": status.get("legacy_activity_count"),
        "last_tick_age_sec": status.get("last_tick_age_sec"),
        "last_eval_age_sec": status.get("last_eval_age_sec"),
        "runner_state": status.get("runner_state"),
        "candidate_generated_count": status.get("candidate_generated_count"),
        "approved_candidate_count": status.get("approved_candidate_count"),
        "candidate_generated_window_count": status.get(
            "candidate_generated_window_count"
        ),
        "approved_candidate_window_count": status.get(
            "approved_candidate_window_count"
        ),
        "completed_strategy_evaluations_window": status.get(
            "completed_strategy_evaluations_window", {}
        ),
        "completed_strategy_evaluations_total": status.get(
            "completed_strategy_evaluations_total", {}
        ),
        "no_vote_reason_counts_by_strategy_window": status.get(
            "no_vote_reason_counts_by_strategy_window", {}
        ),
        "no_vote_reason_counts_by_strategy_total": status.get(
            "no_vote_reason_counts_by_strategy_total", {}
        ),
        "last_trigger_qualified_age_sec": status.get("last_trigger_qualified_age_sec"),
        "setup_lifecycle": status.get("setup_lifecycle", {}),
        "latest_execution_rejection": status.get("latest_execution_rejection"),
    }


def _no_trade_diagnostics(
    signals: dict[str, Any], affordability: dict[str, Any] | None
) -> dict[str, Any]:
    """Explain no-entry telemetry without changing live admission policy."""
    if not signals:
        return {"reason": "strategy_telemetry_unavailable", "basis": "unknown"}
    evaluated = signals.get("completed_strategy_evaluations_window") or {}
    reasons = signals.get("no_vote_reason_counts_by_strategy_window") or {}
    basis = "recent_window"
    if not evaluated:
        evaluated = signals.get("completed_strategy_evaluations_total") or {}
        reasons = signals.get("no_vote_reason_counts_by_strategy_total") or {}
        basis = "since_start"
    top_reasons = {}
    reason_occurrences: dict[str, int] = {}
    for strategy, counts in reasons.items():
        if not isinstance(counts, dict):
            continue
        positive_counts = {
            str(reason): count
            for reason, value in counts.items()
            if not isinstance(value, bool)
            and isinstance(value, int)
            and (count := value) > 0
        }
        if not positive_counts:
            continue
        reason, count = max(
            positive_counts.items(), key=lambda item: (item[1], item[0])
        )
        top_reasons[str(strategy)] = {"reason": reason, "count": count}
        for key, value in positive_counts.items():
            reason_occurrences[key] = reason_occurrences.get(key, 0) + value
    dominant_rejection_reasons = [
        {"reason": key, "occurrences": count}
        for key, count in sorted(
            reason_occurrences.items(), key=lambda item: (-item[1], item[0])
        )[:8]
    ]
    candidates = signals.get("candidate_generated_count")
    approved = signals.get("approved_candidate_count")
    if not evaluated:
        reason = "awaiting_strategy_evaluations"
    elif candidates == 0:
        reason = "no_valid_strategy_trigger_since_start"
    elif approved == 0:
        reason = "candidates_not_approved_since_start"
    else:
        reason = "approved_candidate_seen_since_start"
    # Cash affordability is not stop-risk affordability; report known risk
    # failures separately rather than claiming a broker or engine outage.
    risk_limited = sorted(
        str(symbol)
        for symbol, evidence in (affordability or {}).items()
        if isinstance(evidence, dict) and evidence.get("capacity_blocker") == "risk"
    )
    return {
        "reason": reason,
        "basis": basis,
        "strategy_evaluations": evaluated,
        "top_no_vote_reason_by_strategy": top_reasons,
        "dominant_rejection_reasons": dominant_rejection_reasons,
        "rejection_counts_semantics": "per_strategy_evaluation_occurrences_not_trades",
        "candidate_generated_since_start": candidates,
        "candidate_approved_since_start": approved,
        "risk_limited_contracts": risk_limited,
        "risk_limit_is_independent_of_signal_generation": True,
        "setup_lifecycle": signals.get("setup_lifecycle") or {},
    }


def _trade_pipeline_state(
    live_orders_armed: bool, diagnostics: dict[str, Any]
) -> dict[str, str]:
    """Describe observed pipeline evidence, not a promise of an order."""
    if not live_orders_armed:
        return {"stage": "NOT_ARMED", "reason": "live_order_readiness_blocked"}
    reason = str(diagnostics.get("reason") or "strategy_telemetry_unavailable")
    stages = {
        "awaiting_strategy_evaluations": "EVALUATION_PENDING",
        "no_valid_strategy_trigger_since_start": "SIGNAL_WAITING",
        "candidates_not_approved_since_start": "CANDIDATE_NOT_APPROVED",
        "approved_candidate_seen_since_start": "CANDIDATE_SEEN_HISTORICALLY",
    }
    return {"stage": stages.get(reason, "UNKNOWN"), "reason": reason}


def _bar_minute_identity(row):  # noqa: ANN001
    """Canonical UTC minute key for observational candle comparison."""
    from datetime import datetime, timezone

    if isinstance(row, (datetime, str, int, float)):
        raw = row
    elif isinstance(row, dict):
        raw = row.get("timestamp") or row.get("start") or row.get("date")
    else:
        raw = getattr(row, "timestamp", None)
    try:
        if isinstance(raw, datetime):
            stamp = raw
        elif isinstance(raw, (int, float)):
            stamp = datetime.fromtimestamp(float(raw), timezone.utc)
        elif isinstance(raw, str):
            stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        else:
            return None
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _history_tail_diagnostics(ctx, symbol, *, limit=12):  # noqa: ANN001
    """Compare recent candle identities without modifying trading readiness."""
    size = max(1, min(16, int(limit)))
    timestamps = {"mdm": [], "runner": [], "indicator": []}
    mdm = getattr(ctx, "market_data_manager", None)
    get_bars = getattr(mdm, "get_ohlc_bars", None)
    if callable(get_bars):
        try:
            try:
                mdm_rows = get_bars(symbol, limit=size) or []
            except TypeError:
                mdm_rows = get_bars(symbol) or []
            timestamps["mdm"] = [
                minute
                for row in mdm_rows[-size:]
                if (minute := _bar_minute_identity(row)) is not None
            ]
        except Exception:  # noqa: BLE001 - diagnostics only
            pass

    runner = getattr(ctx, "strategy_runner", None)
    getter = getattr(runner, "history_tail_timestamps", None)
    if callable(getter):
        try:
            payload = getter(symbol, limit=size) or {}
            for source in ("runner", "indicator"):
                timestamps[source] = [
                    minute
                    for row in (payload.get(source) or [])[-size:]
                    if (minute := _bar_minute_identity(row)) is not None
                ]
        except Exception:  # noqa: BLE001 - diagnostics only
            pass

    populated = [values for values in timestamps.values() if values]
    if len(populated) < 3:
        classification = "identities_unavailable"
    elif all(values == populated[0] for values in populated[1:]):
        classification = "recent_tails_aligned"
    else:
        classification = "recent_tail_divergence"

    # A shifted sample window or repeated minute may explain a count delta
    # without demonstrating any live data loss. Report precise, bounded
    # identities relative to the MDM source; never infer an execution veto.
    all_present = all(timestamps.values())
    duplicate_minutes = {}
    for source, values in timestamps.items():
        seen = set()
        duplicates = set()
        for minute in values:
            if minute in seen:
                duplicates.add(minute)
            seen.add(minute)
        duplicate_minutes[source] = sorted(duplicates)[:size]

    latest_minute_agreement = (
        len({max(values) for values in timestamps.values()}) == 1
        if all_present
        else None
    )
    sample_window_boundary_difference = (
        len({min(values) for values in timestamps.values()}) > 1
        if all_present
        else None
    )
    matching_tail_suffix_bars = 0
    if all_present:
        for group in zip(
            *[reversed(timestamps[source]) for source in ("mdm", "runner", "indicator")]
        ):
            if len(set(group)) != 1:
                break
            matching_tail_suffix_bars += 1

    missing_vs_mdm = {}
    extra_vs_mdm = {}
    outside_shared_window = {}
    latest_minute_offset = {}
    shared_window_exists = None
    if all_present:
        # UTC minute identities are validated by _bar_minute_identity above.
        # The signed offset makes latest-bar divergence explicit even when all
        # in-window comparisons are empty after intersection clipping.
        from datetime import datetime

        mdm_latest = datetime.strptime(max(timestamps["mdm"]), "%Y-%m-%dT%H:%MZ")
        for source in ("runner", "indicator"):
            source_latest = datetime.strptime(
                max(timestamps[source]), "%Y-%m-%dT%H:%MZ"
            )
            latest_minute_offset[source] = int(
                (source_latest - mdm_latest).total_seconds() / 60
            )

        overlap_start = max(min(values) for values in timestamps.values())
        overlap_end = min(max(values) for values in timestamps.values())
        shared_window_exists = overlap_start <= overlap_end
        if shared_window_exists:
            shared_sets = {}
            for source, values in timestamps.items():
                shared_sets[source] = {
                    minute
                    for minute in values
                    if overlap_start <= minute <= overlap_end
                }
                outside_shared_window[source] = {
                    "older": sorted({v for v in values if v < overlap_start})[:size],
                    "newer": sorted({v for v in values if v > overlap_end})[:size],
                }
            for source in ("runner", "indicator"):
                missing_vs_mdm[source] = sorted(
                    shared_sets["mdm"] - shared_sets[source]
                )[:size]
                extra_vs_mdm[source] = sorted(shared_sets[source] - shared_sets["mdm"])[
                    :size
                ]

    return {
        "diagnostic_only": True,
        "classification": classification,
        "latest_minute_agreement": latest_minute_agreement,
        "shared_window_exists": shared_window_exists,
        "latest_minute_offset_vs_mdm_minutes": latest_minute_offset,
        "outside_shared_window_by_source": outside_shared_window,
        "matching_tail_suffix_bars": matching_tail_suffix_bars,
        "sample_window_boundary_difference": sample_window_boundary_difference,
        "duplicate_minute_ids_by_source": duplicate_minutes,
        "missing_vs_mdm_by_source": missing_vs_mdm,
        "extra_vs_mdm_by_source": extra_vs_mdm,
        "sample_size": size,
        "latest_minute_by_source": {
            source: max(values) if values else None
            for source, values in timestamps.items()
        },
        "sampled_count_by_source": {
            source: len(values) for source, values in timestamps.items()
        },
        "shared_recent_minutes": len(
            set(timestamps["mdm"])
            & set(timestamps["runner"])
            & set(timestamps["indicator"])
        ),
    }


def _history_count_diagnostics(history, *, ctx=None, selected=None):  # noqa: ANN001
    """Explain historical-bar count deltas without changing readiness.

    Runner retention can include a still-forming bar or distinct history range.
    A count difference cannot establish missing candles; timestamps are needed
    for that diagnosis. The canonical execution history floor remains unchanged.
    """
    required = max(1, int(history.get("required_execution_bars", 30)))
    per_side = {}
    for side in ("ce", "pe"):
        counts = history.get(side, {}) or {}
        mdm = max(0, int(counts.get("mdm", 0) or 0))
        indicator = max(0, int(counts.get("indicator", 0) or 0))
        runner = max(0, int(counts.get("runner", 0) or 0))
        per_side[side] = {
            "minimum_ready": min(mdm, indicator, runner) >= required,
            "mdm_minus_indicator": mdm - indicator,
            "runner_minus_indicator": runner - indicator,
            "count_mismatch": len({mdm, indicator, runner}) != 1,
        }
        if (
            per_side[side]["count_mismatch"]
            and ctx is not None
            and isinstance(selected, dict)
            and selected.get(side)
        ):
            per_side[side]["recent_timestamp_identity"] = _history_tail_diagnostics(
                ctx, selected[side]
            )
    return {
        "diagnostic_only": True,
        "execution_history_ready": all(
            part["minimum_ready"] for part in per_side.values()
        ),
        "count_mismatch": any(part["count_mismatch"] for part in per_side.values()),
        "per_side": per_side,
        "interpretation": "count_delta_requires_timestamp_identity_audit",
    }


def _effective_risk_policy_status(ctx: Any) -> dict[str, Any]:
    """Report the canonical LIVE risk manager's effective limits, never enforce them."""
    import math

    from nifty_scalper_bot.config.defaults import DEFAULT_LIVE_PER_TRADE_RISK_PCT

    manager = getattr(ctx, "risk_manager", None) or getattr(
        getattr(ctx, "order_manager", None), "_risk_manager", None
    )
    settings = getattr(manager, "settings", None)
    try:
        pct = float(getattr(settings, "per_trade_risk_pct"))
        if not math.isfinite(pct) or pct < 0:
            raise ValueError("invalid risk percentage")
    except (TypeError, ValueError, AttributeError):
        return {"known": False, "source": "risk_manager_unavailable"}

    policy_limit = float(DEFAULT_LIVE_PER_TRADE_RISK_PCT)
    # Live env normalization caps against the GitHub-owned policy. A value
    # equal to the cap cannot distinguish a default from an equal override.
    if pct < policy_limit:
        source = "stricter_effective_setting"
    elif pct == policy_limit:
        source = "github_policy_or_equal_override"
    else:
        source = "above_github_policy_investigate"
    validated = bool(getattr(ctx, "broker_balance_valid", False))
    balance: float | None = None
    try:
        balance = float(getattr(ctx, "last_valid_broker_balance"))
        if not validated or not math.isfinite(balance) or balance < 0:
            raise ValueError("broker balance not currently validated")
    except (TypeError, ValueError, AttributeError):
        balance = None
    switches = getattr(manager, "_switches", None)
    daily_cap: float | None = None
    try:
        daily_cap = float(getattr(switches, "max_day_loss"))
        if not math.isfinite(daily_cap) or daily_cap < 0:
            daily_cap = None
    except (TypeError, ValueError, AttributeError):
        daily_cap = None
    budget = round(balance * pct / 100.0, 2) if balance is not None else None
    return {
        "known": True,
        "per_trade_risk_pct": pct,
        "github_policy_ceiling_pct": policy_limit,
        "source": source,
        "validated_balance": balance,
        "per_trade_budget_rupees": budget,
        "max_day_loss_rupees": daily_cap,
        "timestamp_basis": "current_runtime_snapshot",
        "warning": "risk_above_github_policy" if pct > policy_limit else None,
        "authority": "RiskManager",
    }


def _structured_runtime_status(ctx):  # noqa: ANN001
    basket = getattr(ctx, "active_contract_basket", None) or {}

    def _get(key):
        return (
            basket.get(key) if isinstance(basket, dict) else getattr(basket, key, None)
        )

    selected_ce = getattr(ctx, "selected_ce", None) or _get("selected_ce")
    selected_pe = getattr(ctx, "selected_pe", None) or _get("selected_pe")
    selected = {
        "atm": getattr(ctx, "atm_strike", None) or _get("atm_strike"),
        "ce": selected_ce,
        "pe": selected_pe,
    }
    required = int(
        os.getenv(
            "READINESS_OPTION_EXEC_MIN_BARS",
            os.getenv("OPTION_EXECUTION_MIN_BARS", str(_DEFAULT_OPT_MIN_BARS)),
        )
        or _DEFAULT_OPT_MIN_BARS
    )
    mdm = getattr(ctx, "market_data_manager", None)
    stats_fn = getattr(mdm, "get_tick_pressure_stats", None)
    tick_pressure = stats_fn() if callable(stats_fn) else {}
    feed_health_fn = getattr(mdm, "trading_feed_health", None)
    try:
        feed_health = feed_health_fn() if callable(feed_health_fn) else {}
    except Exception as exc:
        LOG.warning("Trading feed-health status unavailable: %s", type(exc).__name__)
        feed_health = {"diagnostic_error": "feed_health_unavailable"}
    history = {
        "required_execution_bars": required,
        "ce": _symbol_bar_counts(ctx, selected_ce),
        "pe": _symbol_bar_counts(ctx, selected_pe),
    }
    broker_status = _broker_session_status(ctx)
    auth_state = {
        "order_verified": "authenticated",
        "invalid": "invalid",
        "funds_verified": "authenticated",
        "market_data_only": "unknown",
        "unknown": "unknown",
    }.get(str(broker_status["broker_session_state"]), "unknown")
    return {
        "effective_risk_policy": _effective_risk_policy_status(ctx),
        "selected": selected,
        "history": history,
        "history_diagnostics": _history_count_diagnostics(
            history, ctx=ctx, selected=selected
        ),
        "selected_execution_ready": {
            symbol: bool(getattr(ctx, f"selected_{side}_exec_ready", False))
            for side, symbol in (("ce", selected_ce), ("pe", selected_pe))
            if symbol
        },
        "state": {
            "startup_ready": bool(
                getattr(ctx, "startup_ready", getattr(ctx, "data_hard_ready", False))
            ),
            "data_hard_ready": bool(getattr(ctx, "data_hard_ready", False)),
            "evaluation_ready": bool(getattr(ctx, "evaluation_ready", False)),
            "live_orders_armed": bool(getattr(ctx, "live_orders_armed", False)),
            "execution_capacity_ready": bool(
                getattr(ctx, "execution_capacity_ready", False)
            ),
        },
        "minimum_lot_affordability": dict(
            getattr(ctx, "minimum_lot_affordability_by_symbol", {}) or {}
        ),
        "broker_authentication": auth_state,
        **broker_status,
        "event_loop_lag_ms": round(float(_EVENT_LOOP_LAG_MS), 3),
        "tick_pressure": tick_pressure,
        "trading_feed_health": feed_health,
        "install_proof": build_runtime_install_proof(ctx),
        "build_sha": STARTUP_BUILD_SHA,
    }


def _readiness_rejection_timeline(
    structured: dict[str, Any],
    signals: dict[str, Any],
    *,
    live_orders_armed: bool,
) -> dict[str, Any]:
    """As-of snapshot of canonical stages plus last terminal execution rejection.

    Entries are not a simulated event history. The terminal rejection has
    its own occurrence time and must never override CURRENT readiness.
    """
    from datetime import datetime, timezone

    feed = structured.get("trading_feed_health") or {}
    state = structured.get("state") or {}
    risk = structured.get("effective_risk_policy") or {}
    rejection = signals.get("latest_execution_rejection")
    return {
        "basis": "current_stage_snapshot_plus_historical_last_rejection",
        "as_of_utc": datetime.now(timezone.utc).isoformat(),
        "stages": [
            {
                "stage": "data",
                "ready": feed.get("trading_feed_healthy"),
                "symbol_evidence": feed.get("required_symbol_readiness") or {},
                "stale_required_symbols": feed.get("stale_required_symbols") or [],
                "recovery_active": feed.get("required_symbol_recovery_active"),
                "latency_percentiles_ms": (
                    (structured.get("tick_pressure") or {}).get(
                        "tick_latency_percentiles", {}
                    )
                ),
            },
            {
                "stage": "strategy",
                "last_eval_age_sec": signals.get("last_eval_age_sec"),
                "candidate_generated_since_start": signals.get(
                    "candidate_generated_count"
                ),
                "approved_since_start": signals.get("approved_candidate_count"),
                "setup_lifecycle": signals.get("setup_lifecycle") or {},
            },
            {
                "stage": "risk",
                "capacity_ready": state.get("execution_capacity_ready"),
                "policy_known": risk.get("known"),
                "minimum_lot_affordability": (
                    structured.get("minimum_lot_affordability") or {}
                ),
            },
            {
                "stage": "execution",
                "live_orders_armed": bool(live_orders_armed),
                "latest_rejection": rejection,
                "latest_rejection_is_historical": True,
            },
        ],
    }


@app.get("/readyz")
def readyz():
    if app.state.bot_error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "degraded",
                "ready": False,
                "primary_blocker": "startup_failed",
                "error": app.state.bot_error,
            },
        )

    ctx = _latest_context()
    if not bool(getattr(app.state, "bot_started", False)) or ctx is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "starting",
                "ready": False,
                "primary_blocker": "startup_incomplete",
            },
        )

    blockers = _context_blockers(ctx)
    execution_mode = os.getenv("EXECUTION_MODE", "SHADOW").strip().upper()
    enable_live = os.getenv("ENABLE_LIVE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    live_mode = enable_live and execution_mode == "LIVE"
    if live_mode:
        auth_state = _structured_runtime_status(ctx).get(
            "broker_authentication", "unknown"
        )
        if auth_state == "invalid":
            blockers.insert(0, "broker_authentication_invalid")
        elif auth_state != "authenticated":
            blockers.insert(0, "broker_authentication_unknown")
    blockers = list(dict.fromkeys(blockers))
    operational_blockers = [
        blocker
        for blocker in blockers
        if blocker not in _NON_OPERATIONAL_READYZ_BLOCKERS
    ]
    auth_state = _structured_runtime_status(ctx).get("broker_authentication")
    ready = (
        (not live_mode or auth_state == "authenticated")
        and not bool(getattr(ctx, "broker_auth_invalid", False))
        and bool(getattr(ctx, "broker_balance_valid", False))
        and bool(getattr(ctx, "position_reconciliation_completed", False))
        and not bool(getattr(ctx, "position_reconciliation_failed", False))
        and not operational_blockers
    )
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "blocked",
            "ready": ready,
            "primary_blocker": (
                operational_blockers[0]
                if operational_blockers
                else blockers[0] if blockers else None
            ),
            "blockers": blockers,
        },
    )


@app.get("/health/trading")
def health_trading():
    from nifty_scalper_bot.core.trading_switch import release_entry_hold_active

    release_hold = release_entry_hold_active()
    ctx = _latest_context()
    if ctx is None:
        failed = getattr(app.state, "bot_error", None) is not None
        failure_code = getattr(app.state, "bot_startup_failure_code", None)
        blocker = "startup_failed" if failed else "startup_incomplete"
        primary = (
            failure_code
            if failed
            and failure_code
            in {
                "broker_authentication_invalid",
                "broker_balance_unavailable",
            }
            else blocker
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "blocked" if failed else "starting",
                "ready": False,
                "live_orders_armed": False,
                "primary_blocker": primary,
                "blockers": list(dict.fromkeys([primary, blocker])),
                "install_proof": build_runtime_install_proof(None),
            },
        )
    decision = getattr(ctx, "readiness_decision", None)
    blockers = _context_blockers(ctx)
    if release_hold and "release_entry_hold" not in blockers:
        blockers = [*blockers, "release_entry_hold"]
    live_orders_armed = bool(
        getattr(decision, "live_orders_armed", getattr(ctx, "live_orders_armed", False))
    )
    live_orders_armed = live_orders_armed and not release_hold
    execution_ready = bool(
        getattr(decision, "execution_ready", getattr(ctx, "execution_armed", False))
    )
    primary = getattr(decision, "primary_blocker", None) or (
        blockers[0] if blockers else None
    )
    if not live_orders_armed and not primary:
        primary = "startup_pipeline_incomplete"
        blockers = blockers or [primary]
    structured_status = _structured_runtime_status(ctx)
    auth_state = structured_status.get("broker_authentication", "unknown")
    live_order_readiness = _live_order_readiness(ctx, blockers=blockers)
    reconciliation_completed = bool(
        getattr(ctx, "position_reconciliation_completed", False)
    )
    signal_observability = _signal_observability(ctx)
    from nifty_scalper_bot.ops.strategy_readiness import build_strategy_readiness

    strategy_readiness = build_strategy_readiness(
        structured_status, signal_observability
    )
    no_trade_diagnostics = _no_trade_diagnostics(
        signal_observability, structured_status.get("minimum_lot_affordability")
    )
    trade_pipeline_state = _trade_pipeline_state(
        live_orders_armed and not blockers, no_trade_diagnostics
    )
    return JSONResponse(
        status_code=200,
        content={
            "status": "armed" if live_orders_armed else "blocked",
            "ready": execution_ready and not blockers,
            "live_orders_armed": live_orders_armed and not blockers,
            "release_entry_hold_active": release_hold,
            "primary_blocker": primary,
            "blockers": [b for b in blockers if b],
            "trade_replication": get_trade_replication_status(),
            **structured_status,
            "broker": {
                "ready": bool(getattr(ctx, "broker_ready", False)),
                "authentication": auth_state,
                "authenticated": auth_state == "authenticated",
                "auth_invalid": bool(getattr(ctx, "broker_auth_invalid", False)),
                "balance_valid": bool(getattr(ctx, "broker_balance_valid", False)),
                "balance": getattr(ctx, "last_valid_broker_balance", None),
                "balance_error": getattr(ctx, "broker_balance_error", None),
                "broker_session_state": structured_status.get("broker_session_state"),
                "authentication_known": structured_status.get("authentication_known"),
                "market_data_authenticated": structured_status.get(
                    "market_data_authenticated"
                ),
                "funds_endpoint_verified": structured_status.get(
                    "funds_endpoint_verified"
                ),
                "order_endpoint_verified": structured_status.get(
                    "order_endpoint_verified"
                ),
                "order_endpoint_verification_scope": structured_status.get(
                    "order_endpoint_verification_scope"
                ),
                "order_endpoint_verification_state": structured_status.get(
                    "order_endpoint_verification_state"
                ),
                "order_endpoint_verification_required_for_readiness": (
                    structured_status.get(
                        "order_endpoint_verification_required_for_readiness"
                    )
                ),
            },
            "signal_observability": signal_observability,
            "strategy_readiness": strategy_readiness,
            "readiness_rejection_timeline": _readiness_rejection_timeline(
                structured_status,
                signal_observability,
                live_orders_armed=live_orders_armed and not blockers,
            ),
            "no_trade_diagnostics": no_trade_diagnostics,
            "trade_pipeline_state": trade_pipeline_state,
            "live_order_readiness": live_order_readiness,
            "reconciliation": {
                "started": bool(getattr(ctx, "position_reconciliation_started", False)),
                "completed": reconciliation_completed,
                "failed": bool(getattr(ctx, "position_reconciliation_failed", False)),
                "error": getattr(ctx, "position_reconciliation_error", None),
                "reconciliation_started": bool(
                    getattr(ctx, "position_reconciliation_started", False)
                ),
                "reconciliation_completed": reconciliation_completed,
                "reconciliation_failed": bool(
                    getattr(ctx, "position_reconciliation_failed", False)
                ),
                "unprotected_positions": sorted(
                    getattr(ctx, "unprotected_broker_positions", set()) or []
                ),
            },
        },
    )


@app.get("/debug/env")
def debug_env():
    """Expose minimal safe env diagnostics when explicitly enabled."""
    if os.getenv("ALLOW_DEBUG_ENV", "false").lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(status_code=404, detail="Not found")

    return {
        "ENABLE_LIVE": os.getenv("ENABLE_LIVE", "NOT_SET"),
        "EXECUTION_MODE": os.getenv("EXECUTION_MODE", "NOT_SET"),
        "DATA_DIR": os.getenv("DATA_DIR", "NOT_SET"),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    """Prometheus scrape endpoint.

    Exposes every metric registered in-process plus any sibling process
    metrics when ``PROMETHEUS_MULTIPROC_DIR`` is honoured.  Guarded for the
    rare case where ``prometheus_client`` is not importable so that a missing
    dependency never breaks the HTTP server itself.
    """

    try:
        from prometheus_client import (  # type: ignore[attr-defined]
            CONTENT_TYPE_LATEST,
            CollectorRegistry,
            generate_latest,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        LOG.error("prometheus_client unavailable: %s", exc)
        return PlainTextResponse(
            "# prometheus_client_unavailable\n",
            media_type="text/plain; charset=utf-8",
        )

    registry: CollectorRegistry | None = None
    try:
        from prometheus_client import multiprocess  # type: ignore[attr-defined]

        if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
            registry = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry)  # type: ignore[attr-defined]
    except Exception as exc:  # pragma: no cover - defensive
        LOG.debug("multiprocess registry unavailable: %s", exc)
        registry = None

    payload = generate_latest(registry) if registry is not None else generate_latest()
    return PlainTextResponse(
        payload.decode("utf-8", errors="replace"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/trading/status")
def trading_status():
    """Check if bot is configured for LIVE trading."""
    from nifty_scalper_bot.ops.research_jobs import read_status

    enable_live = os.getenv("ENABLE_LIVE", "false").lower() == "true"
    exec_mode = os.getenv("EXECUTION_MODE", "SHADOW")

    ctx = _latest_context()
    structured = (
        _structured_runtime_status(ctx)
        if ctx is not None
        else {"install_proof": build_runtime_install_proof(None)}
    )
    configured_for_live = enable_live and exec_mode.upper() == "LIVE"
    runtime_state = structured.get("state", {}) if isinstance(structured, dict) else {}
    can_place_live_order_now = bool(
        configured_for_live
        and isinstance(runtime_state, dict)
        and runtime_state.get("live_orders_armed")
    )
    signal_observability = _signal_observability(ctx) if ctx is not None else {}
    no_trade_diagnostics = _no_trade_diagnostics(
        signal_observability, structured.get("minimum_lot_affordability")
    )
    trade_pipeline_state = _trade_pipeline_state(
        can_place_live_order_now, no_trade_diagnostics
    )
    return {
        "enable_live": enable_live,
        "research_job": read_status(
            Path(os.getenv("BOT_APP_DIR", "/home/ubuntu/nifty_scalper_bot"))
        ),
        "replay_capture": (
            getattr(
                getattr(ctx, "market_data_manager", None), "_replay_archive", None
            ).stats()
            if getattr(
                getattr(ctx, "market_data_manager", None), "_replay_archive", None
            )
            is not None
            else {"state": "waiting_for_live_basket"}
        ),
        "execution_mode": exec_mode,
        "configured_for_live": configured_for_live,
        "can_place_live_order_now": can_place_live_order_now,
        # Compatibility key reports execution permission, never a signal,
        # an order attempt or a successful fill.
        "will_trade": can_place_live_order_now,
        "will_trade_semantics": "execution_permission_only_not_signal_or_order",
        "trade_pipeline_state": trade_pipeline_state,
        "readiness_rejection_timeline": _readiness_rejection_timeline(
            structured,
            signal_observability,
            live_orders_armed=can_place_live_order_now,
        ),
        # Historical terminal rejection evidence, not a current readiness veto.
        "latest_execution_rejection": signal_observability.get(
            "latest_execution_rejection"
        ),
        "engine_http_responsive": True,
        "bot_loaded": app.state.bot is not None,
        "event_loop_lag_ms": round(float(_EVENT_LOOP_LAG_MS), 3),
        **structured,
        "bot_status": (
            "running"
            if app.state.bot
            else ("degraded" if app.state.bot_error else "starting")
        ),
        "warning": (
            None
            if enable_live
            else "⚠️ ENABLE_LIVE is not 'true' - bot will NOT execute real trades!"
        ),
    }
