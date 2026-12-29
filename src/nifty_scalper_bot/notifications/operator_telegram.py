"""Single active Telegram operator command registry for the NIFTY scalper bot.

Runtime role:
- Owns the production Telegram command registry.
- Reports runtime state through grouped read-only probes and bounded plain-text replies.
- Reads live BotContext authorities before legacy dependency projections;
  keeps the last strategy verdict, cached entry precheck and P&L diagnostics separate.
- Owns aliases, authorization and execution-report classification directly.
- Exposes guarded control commands for pausing/resuming/shadow mode and emergency handling.
- Lets the private operator confirm a scoped VWAP pilot setting and queue
  the existing broker-safe restart; reports configured versus effective state.
- Never submits entry orders. Destructive controls require confirmation except the kill-switch emergency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
import inspect
import logging
import os
import secrets
import time
from typing import Any

from telegram import InputFile, Update
from telegram.ext import Application, CommandHandler, ContextTypes

from nifty_scalper_bot.config.env_utils import resolve_build_sha as _resolve_build_sha
from nifty_scalper_bot.execution.readiness import is_pnl_diagnostic_reason
from nifty_scalper_bot.infra.diagnostics import LOG_TAP
from nifty_scalper_bot.risk.expiry_gate import expiry_theta_block, midday_pause_block

LOG = logging.getLogger(__name__)
Handler = Callable[[Update, ContextTypes.DEFAULT_TYPE, Any], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class CommandSpec:
    name: str
    description: str
    handler: Handler
    category: str = "Core"
    safety: str = "read-only"


async def safe_reply(update: Update, text: str) -> None:
    from nifty_scalper_bot.notifications.telegram_webhook_enhanced import iter_chunks

    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if message is None:
        LOG.warning("TELEGRAM_REPLY_SKIPPED reason=message_missing")
        return
    for chunk in iter_chunks(str(text)):
        try:
            await message.reply_text(chunk)
        except Exception as exc:
            LOG.warning("TELEGRAM_REPLY_FAILED error_type=%s", type(exc).__name__)
            raise
    LOG.info("TELEGRAM_REPLY_SENT command=%s", _command_name_from_update(update))


def _message_text(update: Update) -> str:
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    return str(getattr(message, "text", "") or "").strip()


def _command_args(update: Update) -> list[str]:
    return _message_text(update).split()[1:]


def _chat_id(update: Update) -> int | None:
    chat = getattr(update, "effective_chat", None)
    if chat is None:
        message = getattr(update, "effective_message", None) or getattr(update, "message", None)
        chat = getattr(message, "chat", None)
    raw = getattr(chat, "id", None)
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _expected_chat_id(service: Any) -> int | None:
    for source in (service, getattr(service, "deps", None)):
        raw = getattr(source, "chat_id", None)
        if raw is None:
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None
    return None


async def require_authorized_chat(update: Update, service: Any, *, command: str = "unknown") -> bool:
    received = _chat_id(update)
    expected = _expected_chat_id(service)
    if expected is not None and received == expected:
        LOG.info("TELEGRAM_COMMAND_AUTHORIZED command=%s", command)
        return True
    LOG.warning(
        "TELEGRAM_COMMAND_REJECTED_UNAUTHORIZED received_chat_id=%s expected_chat_id=%s",
        received,
        expected,
    )
    return False


def _bool(value: Any) -> str:
    if value is None or isinstance(value, str):
        return "WARN"
    return "OK" if bool(value) else "BLOCKED"


def _value(value: Any, missing: str = "WARN: unavailable") -> str:
    return missing if value is None or value == "" else str(value)


def _first_attr(obj: Any, names: Sequence[str]) -> Any:
    for name in names:
        if obj is None:
            return None
        if hasattr(obj, name):
            value = getattr(obj, name)
            if callable(value) and not inspect.iscoroutinefunction(value):
                try:
                    value = value()
                except TypeError:
                    pass
                except Exception as exc:  # noqa: BLE001 - diagnostic boundary
                    return f"WARN: {name} failed: {type(exc).__name__}"
            if value is not None:
                return value
    return None


def _safe_call(func: Any, *args: Any, **kwargs: Any) -> Any:
    if not callable(func):
        return None
    try:
        return func(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - diagnostic/control boundary
        return f"WARN: {getattr(func, '__name__', 'call')} failed: {type(exc).__name__}"


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _obj_to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return asdict(value)
        except Exception:  # noqa: BLE001
            return {}
    data: dict[str, Any] = {}
    for name in dir(value):
        if name.startswith("_"):
            continue
        try:
            attr = getattr(value, name)
        except Exception:  # noqa: BLE001
            continue
        if not callable(attr):
            data[name] = attr
    return data


def _compact(value: Any, *, limit: int = 180) -> str:
    if value is None or value == "":
        return "WARN: unavailable"
    if isinstance(value, Mapping):
        items = list(value.items())
        text = ", ".join(f"{k}={v}" for k, v in items[:8])
        if len(items) > 8:
            text += f", +{len(items) - 8} more"
    elif isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        text = ", ".join(str(v) for v in seq[:8])
        if len(seq) > 8:
            text += f", +{len(seq) - 8} more"
        text = f"[{text}]"
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _format_regime_gate(value: Any) -> str:
    if isinstance(value, tuple) and len(value) == 3:
        allowed, reasons, regime = value
        if isinstance(allowed, bool):
            detail = "allowed" if allowed else "blocked"
            result = f"{detail}; regime={regime or 'unknown'}"
            if reasons and not allowed:
                result += f"; reasons={_compact(reasons)}"
            return result
    return _value(value)


def _count(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return value
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return value


def _format_gate(value: Any) -> str:
    if isinstance(value, tuple) and len(value) == 2:
        return f"blocked={bool(value[0])} reason={value[1]}"
    if isinstance(value, Mapping):
        return _compact(value)
    return _value(value)


def _dep(service: Any, *names: str) -> Any:
    deps = getattr(service, "deps", service)
    for name in names:
        value = getattr(deps, name, None)
        if value is not None:
            return value
    return None


def _context(service: Any) -> Any:
    return _dep(service, "bot_context") or service


def _runtime_component(service: Any, ctx: Any, *names: str) -> Any:
    """Read current component wiring without changing control-command resolution."""
    for name in names:
        value = getattr(ctx, name, None)
        if value is not None:
            return value
    return _dep(service, *names)


def _snapshot_map(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _quote_age_ms(mdm: Any, data_hub: Any, symbol: Any) -> float | None:
    for source in (mdm, data_hub):
        for field, scale in (("quote_age_ms", 1), ("quote_age_s", 1000)):
            value = _symbol_metric(source, symbol, (field,))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ms = float(value) * scale
                # MDM uses this sentinel for an absent cached quote.
                if 0 <= ms < 1_000_000_000:
                    return ms
    return None


def _extract_quote_summary(source: Any, symbol: Any) -> str | None:
    if not source or not symbol:
        return None
    quote = None
    get_quote = getattr(source, "get_quote", None)
    if callable(get_quote):
        try:
            signature = inspect.signature(get_quote)
            quote = get_quote(str(symbol), allow_pull=False) if "allow_pull" in signature.parameters else get_quote(str(symbol))
        except Exception as exc:  # noqa: BLE001
            return f"WARN: quote failed: {type(exc).__name__}"
    if quote is None:
        return None
    q = _obj_to_dict(quote)
    bid = q.get("bid") or q.get("best_bid")
    ask = q.get("ask") or q.get("best_ask")
    ltp = q.get("ltp") or q.get("last_price") or q.get("price")
    depth = q.get("depth") or q.get("market_depth")
    stale = q.get("stale") if "stale" in q else q.get("is_stale")
    parts = [f"ltp={ltp}", f"bid={bid}", f"ask={ask}", f"depth={'yes' if depth else 'no'}"]
    if stale is not None:
        parts.append(f"stale={stale}")
    return _compact(", ".join(parts), limit=180)


def _symbol_metric(source: Any, symbol: Any, names: Sequence[str]) -> Any:
    if not source or not symbol:
        return None
    for name in names:
        func = getattr(source, name, None)
        if callable(func):
            value = _safe_call(func, str(symbol))
            if value is not None:
                return value
        elif hasattr(source, name):
            value = getattr(source, name)
            if isinstance(value, Mapping):
                return value.get(str(symbol)) or value.get(str(symbol).upper())
            if value is not None:
                return value
    return None


def _bar_count(source: Any, symbol: Any) -> Any:
    bars = _symbol_metric(source, symbol, ("get_ohlc_bars", "get_ohlc", "bars_for_symbol"))
    return bars if isinstance(bars, str) else _count(bars)


def _runtime_snapshot(service: Any) -> dict[str, Any]:
    ctx = _context(service)
    mdm = _runtime_component(service, ctx, "market_data_manager")
    data_hub = _runtime_component(service, ctx, "data_hub")
    runner = _runtime_component(service, ctx, "strategy_runner")
    strategy_manager = _runtime_component(
        service, ctx, "strategy_manager"
    ) or _first_attr(runner, ("strategy_manager",))
    risk = _runtime_component(service, ctx, "risk_manager")
    order = _runtime_component(service, ctx, "order_manager", "safe_order_manager")
    broker = _runtime_component(service, ctx, "broker_client", "broker")
    position_manager = _runtime_component(
        service, ctx, "position_manager"
    ) or _first_attr(order, ("position_manager",))
    bracket_manager = _runtime_component(service, ctx, "bracket_manager") or getattr(
        order, "_bracket_manager", None
    )
    websocket = _runtime_component(
        service, ctx, "websocket_manager", "streamer", "stream_supervisor"
    )
    regime_manager = _runtime_component(
        service, ctx, "market_regime_manager", "regime_manager"
    )
    ws_snapshot = _snapshot_map(_safe_call(getattr(mdm, "ws_status_snapshot", None)))
    if not ws_snapshot:
        ws_snapshot = _snapshot_map(
            _safe_call(getattr(websocket, "status_snapshot", None))
        )
    entry_diagnostics = _snapshot_map(
        _safe_call(getattr(order, "read_entry_diagnostics", None))
    )

    selected_ce = _first_attr(ctx, ("selected_ce", "atm_ce_symbol", "atm_ce", "ce_symbol", "call_symbol"))
    selected_pe = _first_attr(ctx, ("selected_pe", "atm_pe_symbol", "atm_pe", "pe_symbol", "put_symbol"))
    basket = _first_attr(ctx, ("active_contract_basket", "active_basket", "contract_basket", "basket"))
    if basket is not None and not isinstance(basket, str):
        selected_ce = selected_ce or _first_attr(basket, ("ce_symbol", "call_symbol", "selected_ce"))
        selected_pe = selected_pe or _first_attr(basket, ("pe_symbol", "put_symbol", "selected_pe"))

    live_orders_armed = _first_attr(ctx, ("live_orders_armed", "live_order_armed", "execution_armed"))
    if live_orders_armed is None:
        live_orders_armed = _first_attr(order, ("live_orders_armed", "is_live_armed"))
    live_block_reason = _first_attr(ctx, ("live_block_reason", "block_reason"))

    selector = _first_attr(runner, ("trade_candidate_selector",)) or _first_attr(runner, ("_trade_candidate_selector",))
    candidate_rejects = _first_attr(runner, ("latest_candidate_rejects", "last_candidate_rejects", "candidate_rejects")) or _first_attr(selector, ("last_rejects", "_last_rejects"))
    strategy_decision_dict: dict[str, Any] = {}
    rejection_by_side: dict[str, Any] = {}
    for side, symbol in (("CE", selected_ce), ("PE", selected_pe)):
        getter = getattr(strategy_manager, "get_last_no_signal_decision", None)
        if callable(getter) and symbol:
            result = _safe_call(getter, str(symbol))
            if result is None or isinstance(result, str):
                continue
            decision = _obj_to_dict(result)
            if not strategy_decision_dict:
                strategy_decision_dict = decision
            rejection = decision.get("strategy_reasons") or decision.get(
                "no_vote_reason_counts"
            )
            if rejection:
                rejection_by_side[side] = rejection
    if rejection_by_side:
        candidate_rejects = rejection_by_side

    risk_snapshot = _safe_call(getattr(risk, "snapshot", None)) if risk is not None else None
    risk_snapshot_dict = _obj_to_dict(risk_snapshot)
    daily_pnl = next(
        (
            risk_snapshot_dict[key]
            for key in ("daily_realized", "day_pnl", "daily_pnl")
            if risk_snapshot_dict.get(key) is not None
        ),
        None,
    )
    if daily_pnl is None:
        daily_pnl = _first_attr(risk, ("day_pnl", "daily_pnl", "_daily_realized_pnl"))
    daily_loss_limit = risk_snapshot_dict.get("daily_loss_limit")
    if daily_loss_limit is None:
        daily_loss_limit = _first_attr(
            risk, ("daily_loss_limit", "max_daily_loss", "max_daily_loss_absolute")
        )
    risk_settings = getattr(risk, "settings", None)
    trades_today = _first_attr(
        risk,
        ("trades_today", "daily_trade_count", "trade_count_today"),
    )
    if trades_today is None:
        trades_today = _first_attr(
            position_manager,
            ("trades_today", "daily_trade_count", "trade_count_today"),
        )
    max_trades = _first_attr(risk, ("max_trades_per_day", "daily_trade_limit"))
    if max_trades is None and risk_settings is not None:
        max_trades = _first_attr(risk_settings, ("max_trades_per_day", "daily_trade_limit"))

    midday_pause = _first_attr(ctx, ("midday_pause_active", "midday_pause_blocked"))
    if midday_pause is None:
        midday_pause = midday_pause_block()
    expiry_theta = _first_attr(ctx, ("expiry_theta_blocked", "expiry_theta_gate"))
    if expiry_theta is None:
        expiry_theta = expiry_theta_block()

    # PositionManager's pending orders are local, not a fresh broker orderbook.
    open_orders = _safe_call(getattr(position_manager, "get_pending_orders", None))
    open_positions = _first_attr(
        position_manager,
        ("open_positions", "positions", "get_open_positions"),
    )
    if open_positions is None:
        open_positions = _first_attr(
            order,
            ("open_positions", "positions", "get_open_positions"),
        )
    current_execution_blocker = live_block_reason or _first_attr(ctx, ("execution_block_reason",)) or _first_attr(order, ("execution_block_reason", "current_execution_blocker"))
    current_risk_breaker = _first_attr(
        risk,
        ("breaker_tripped", "is_breaker_tripped", "_breaker_tripped"),
    )
    if current_risk_breaker is None:
        current_risk_breaker = risk_snapshot_dict.get("breaker_tripped")
    current_risk_breaker_reason = _first_attr(risk, ("breaker_reason", "current_risk_breaker_reason")) or risk_snapshot_dict.get("breaker_reason")
    if not current_risk_breaker:
        current_risk_breaker_reason = None
    last_risk_rejection = _first_attr(risk, ("last_rejection", "last_reason", "last_reject_reason", "_last_rejection")) or risk_snapshot_dict.get("last_rejection")
    last_order_rejection = _first_attr(order, ("last_preflight_reject_reason", "last_reject_reason", "last_rejection", "last_skip_reason", "_last_skip_reason"))

    unresolved_summary: dict[str, Any] = {}
    summary_getter = getattr(position_manager, "unresolved_terminal_summary", None)
    if callable(summary_getter):
        summary = _safe_call(summary_getter)
        if isinstance(summary, Mapping):
            unresolved_summary = dict(summary)
    pnl_snapshot: dict[str, Any] = {}
    pnl_getter = getattr(position_manager, "pnl_reconciliation_snapshot", None)
    if callable(pnl_getter):
        raw = _safe_call(pnl_getter)
        if isinstance(raw, Mapping):
            pnl_snapshot = dict(raw)
    pnl_blocker = _safe_call(getattr(position_manager, "current_pnl_reconciliation_blocker", None))
    if (
        pnl_blocker
        and not current_execution_blocker
        and not is_pnl_diagnostic_reason(pnl_blocker)
    ):
        current_execution_blocker = str(pnl_blocker)

    broker_ready = _first_attr(ctx, ("broker_ready",))
    if broker_ready is None:
        broker_ready = _first_attr(
            broker,
            ("is_ready", "ready", "is_connected", "session_valid", "is_session_valid"),
        )

    snap: dict[str, Any] = {
        "mode": _first_attr(ctx, ("mode", "trading_mode", "effective_mode"))
        or getattr(service, "mode", None),
        "effective_mode": _first_attr(ctx, ("effective_mode", "execution_mode")),
        "market_state": _first_attr(
            ctx,
            ("market_state", "market_open", "market_session_state", "session_state"),
        ),
        "market_open": _first_attr(ctx, ("market_open", "is_market_open")),
        "selected_ce": selected_ce,
        "selected_pe": selected_pe,
        "spot_price": _first_attr(mdm, ("spot_ltp", "nifty_spot", "spot_price"))
        or _safe_call(getattr(mdm, "get_cached_ltp", None), "NSE:NIFTY"),
        "futures_symbol": (
            basket.get("futures_symbol")
            if isinstance(basket, Mapping)
            else _first_attr(basket, ("futures_symbol",))
        )
        or _first_attr(ctx, ("futures_symbol", "future_symbol")),
        "data_hard_ready": _first_attr(ctx, ("data_hard_ready", "market_data_ready")),
        "evaluation_ready": _first_attr(
            ctx, ("evaluation_ready", "strategy_evaluation_ready", "strategy_ready")
        ),
        "live_orders_armed": live_orders_armed,
        "live_block_reason": live_block_reason,
        "execution_block_reason": _first_attr(ctx, ("execution_block_reason",))
        or _first_attr(
            order, ("execution_block_reason", "last_execution_block_reason")
        ),
        "current_execution_blocker": current_execution_blocker,
        "current_risk_breaker": current_risk_breaker,
        "current_risk_breaker_reason": current_risk_breaker_reason,
        "current_pnl_reconciliation_blocker": pnl_blocker,
        "pnl_reconciliation": pnl_snapshot,
        "selected_ce_exec_ready": _first_attr(
            ctx, ("selected_ce_exec_ready", "ce_exec_ready")
        ),
        "selected_pe_exec_ready": _first_attr(
            ctx, ("selected_pe_exec_ready", "pe_exec_ready")
        ),
        "broker_ready": broker_ready,
        "candidate_rejects": candidate_rejects,
        "last_signal_reason": _first_attr(
            runner,
            ("last_signal_reason", "last_signal_reasons", "latest_signal_reason"),
        )
        or strategy_decision_dict.get("reason")
        or strategy_decision_dict.get("final_block_reason"),
        "regime_gate": _first_attr(
            strategy_manager, ("last_regime_gate", "_last_regime_gate")
        )
        or _first_attr(
            _dep(service, "regime_manager", "market_regime"),
            ("last_gate_reason", "get_filter_reasons"),
        ),
        "regime_state": _first_attr(
            _safe_call(getattr(regime_manager, "get_latest_snapshot", None)),
            ("regime",),
        )
        or _first_attr(
            _first_attr(strategy_manager, ("regime_state", "_regime_state")),
            ("regime",),
        ),
        "regime_raw_state": _first_attr(
            _safe_call(getattr(regime_manager, "get_raw_snapshot", None)), ("regime",)
        ),
        "adx_gate": _first_attr(
            runner,
            ("adx_gate", "last_adx_gate", "adx_gate_reason", "last_adx_gate_reason"),
        )
        or _first_attr(strategy_manager, ("adx_gate", "last_adx_gate_reason")),
        "orb_direction_block": _first_attr(
            runner,
            (
                "orb_direction_block",
                "orb_direction_used",
                "orb_direction_state",
                "_orb_direction_used",
            ),
        )
        or _first_attr(
            strategy_manager, ("orb_direction_block", "orb_direction_state")
        ),
        "recorded_underlying_direction": strategy_decision_dict.get(
            "underlying_direction_bias"
        ),
        "last_risk_rejection": last_risk_rejection,
        "risk_breaker": current_risk_breaker,
        "last_order_rejection": last_order_rejection,
        "daily_trades": trades_today,
        "max_trades_per_day": max_trades,
        "midday_pause": midday_pause,
        "expiry_theta_gate": expiry_theta,
        "open_orders": open_orders,
        "open_positions": open_positions,
        "bracket_manager": bracket_manager,
        "bracket_manager_attached": (
            bracket_manager is not None
            if bracket_manager is not None or hasattr(ctx, "bracket_manager")
            else None
        ),
        "local_entry_precheck": entry_diagnostics.get("precheck"),
        "local_entry_precheck_available": entry_diagnostics.get("precheck_available"),
        "kill_switch_latched": entry_diagnostics.get("kill_switch_latched"),
        "unresolved_exit": _first_attr(
            bracket_manager,
            (
                "has_unresolved_exit",
                "unresolved_exit",
                "get_first_unresolved_exit_bracket_id",
            ),
        ),
        "unresolved_terminal_count": unresolved_summary.get("count"),
        "unresolved_terminal_prior_sessions": unresolved_summary.get(
            "prior_session_count"
        ),
        "unresolved_terminal_this_session": unresolved_summary.get(
            "current_session_count"
        ),
        "oldest_unresolved_terminal_age_s": unresolved_summary.get("oldest_age_s"),
        "active_basket": basket,
        "active_symbol_tokens": _first_attr(ctx, ("active_symbol_tokens",))
        or _first_attr(mdm, ("active_symbol_tokens", "symbol_tokens")),
        "websocket_subscribed_tokens": ws_snapshot.get("tokens"),
        "ws_last_tick_age_s": ws_snapshot.get("last_tick_age_s"),
        "ws_last_pong_age_s": ws_snapshot.get("last_pong_age_s"),
        "mdm_tracked": _first_attr(
            mdm,
            ("tracked_snapshot", "list_tracked", "tracked_symbols", "_tracked_symbols"),
        ),
        "mdm": mdm,
        "data_hub": data_hub,
        "runner": runner,
        "strategy_manager": strategy_manager,
        "risk": risk,
        "risk_snapshot": risk_snapshot_dict,
        "daily_pnl": daily_pnl,
        "daily_loss_limit": daily_loss_limit,
        "order": order,
        "broker": broker,
        "position_manager": position_manager,
        "websocket": websocket,
    }
    snap["selected_ce_quote"] = _extract_quote_summary(data_hub, selected_ce) or _extract_quote_summary(mdm, selected_ce)
    snap["selected_pe_quote"] = _extract_quote_summary(data_hub, selected_pe) or _extract_quote_summary(mdm, selected_pe)
    snap["selected_ce_tick_age"] = _quote_age_ms(mdm, data_hub, selected_ce)
    snap["selected_pe_tick_age"] = _quote_age_ms(mdm, data_hub, selected_pe)
    snap["selected_ce_bars"] = _bar_count(data_hub, selected_ce) or _bar_count(mdm, selected_ce)
    snap["selected_pe_bars"] = _bar_count(data_hub, selected_pe) or _bar_count(mdm, selected_pe)
    return snap


def _lines(
    title: str,
    items: Mapping[str, Any],
    *,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> str:
    lines = [title]
    remaining = dict(items)
    for heading, keys in (groups or {}).items():
        lines.extend(("", heading))
        for key in keys:
            if key in remaining:
                lines.append(f"{key}: {_value(remaining.pop(key))}")
    if remaining:
        lines.append("")
        lines.extend(f"{key}: {_value(value)}" for key, value in remaining.items())
    return "\n".join(lines)


def _command_name_from_update(update: Update) -> str:
    text = _message_text(update)
    if not text.startswith("/"):
        return "unknown"
    return text.split()[0].lstrip("/").split("@", 1)[0].strip().lower() or "unknown"


def _make_bound_handler(service: Any, func: Handler) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    async def _bound(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        command = _command_name_from_update(update)
        LOG.info("TELEGRAM_COMMAND_RECEIVED command=%s chat_id=%s", command, _chat_id(update))
        if not await require_authorized_chat(update, service, command=command):
            return
        LOG.info("TELEGRAM_COMMAND_HANDLER_STARTED command=%s", command)
        try:
            await func(update, context, service)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            LOG.error(
                "TELEGRAM_COMMAND_HANDLER_ERROR command=%s error_type=%s error=%s",
                command,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            try:
                await safe_reply(update, f"ERROR: {type(exc).__name__}: {exc}")
            except Exception:
                LOG.warning("TELEGRAM_ERROR_REPLY_FAILED command=%s", command)
            return
        LOG.info("TELEGRAM_COMMAND_HANDLER_DONE command=%s", command)

    return _bound


def _why_reason(
    snap: Mapping[str, Any], *, include_local_precheck: bool = True
) -> str | None:
    for key in (
        "live_block_reason",
        "current_execution_blocker",
        "current_risk_breaker_reason",
        "local_entry_precheck",
        "last_signal_reason",
    ):
        if key == "local_entry_precheck" and not include_local_precheck:
            continue
        reason = snap.get(key)
        if reason:
            return str(reason)
    return None


def _operator_readiness(snap: Mapping[str, Any]) -> str:
    required = (
        "data_hard_ready",
        "evaluation_ready",
        "live_orders_armed",
        "broker_ready",
    )
    blockers = (
        "live_block_reason",
        "current_execution_blocker",
        "current_risk_breaker_reason",
        "risk_breaker",
        "kill_switch_latched",
        "local_entry_precheck",
    )
    if any(snap.get(key) for key in blockers) or any(
        snap.get(key) is False for key in required
    ):
        return "BLOCKED"
    if all(snap.get(key) is True for key in required):
        return "OK/WAIT"
    return "WAIT/UNVERIFIED"


def _component_state(name: str, value: Any) -> str:
    return "OK" if value is not None else f"WARN: {name} not attached"


def _recent_errors_text(short: bool = False) -> str:
    try:
        recent = LOG_TAP.recent(5 if short else 10, level="ERROR")
        if recent:
            return " | ".join(str(item) for item in recent[:3]) if short else "\n".join(str(item) for item in recent)
    except Exception as exc:  # noqa: BLE001
        LOG.debug("LOG_TAP unavailable: %s", exc)
    return "No recent errors available from runtime buffer."


def _parse_count(update: Update, default: int, lo: int, hi: int) -> int:
    try:
        parts = _message_text(update).split()
        if len(parts) > 1:
            return max(lo, min(int(parts[1]), hi))
    except Exception:
        pass
    return default


def _log_ring_tail(n: int) -> list[str]:
    from nifty_scalper_bot.notifications.telegram_controller import RING

    return RING.tail(n)


def _control_audit(command: str, service: Any, *, action: str, result: Any = None) -> None:
    LOG.warning(
        "TELEGRAM_CONTROL_COMMAND command=%s chat_id=%s action=%s result=%s",
        command,
        _expected_chat_id(service),
        action,
        result,
    )


def _confirmation_store(service: Any) -> dict[str, dict[str, Any]]:
    current = getattr(service, "_telegram_pending_confirmations", None)
    if not isinstance(current, dict):
        current = getattr(service, "_pending_confirmation", None)
    if not isinstance(current, dict):
        current = {}
    for name in ("_telegram_pending_confirmations", "_pending_confirmation"):
        try:
            setattr(service, name, current)
        except Exception:  # noqa: BLE001
            pass
    return current


async def _request_confirmation(update: Update, service: Any, *, action: str, description: str, callback: Callable[[], Any], ttl_seconds: int = 30) -> None:
    code = f"{secrets.randbelow(9000) + 1000}"
    _confirmation_store(service)[action] = {"code": code, "deadline": time.time() + ttl_seconds, "callback": callback, "description": description}
    _control_audit("confirm_request", service, action=action, result="pending")
    await safe_reply(update, f"CONFIRM REQUIRED: {description}\nType /confirm {action} {code} within {ttl_seconds} seconds.")


def _private_operator(update: Update, service: Any) -> bool:
    """Require the configured one-to-one operator, not a group participant."""
    expected = _expected_chat_id(service)
    chat = getattr(update, "effective_chat", None)
    user = getattr(update, "effective_user", None)
    return (
        expected is not None
        and expected > 0
        and _chat_id(update) == expected
        and getattr(chat, "type", None) == "private"
        and getattr(user, "id", None) == expected
    )


async def cmd_confirm(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    args = _command_args(update)
    if len(args) < 2:
        await safe_reply(update, "Usage: /confirm <action> <code>")
        return
    action, code = args[0].strip().lower(), args[1].strip()
    if action == "guarded_vwap" and not _private_operator(update, service):
        await safe_reply(
            update, "Guarded VWAP requires the authorized private operator chat."
        )
        return
    store = _confirmation_store(service)
    item = store.get(action)
    if not item:
        await safe_reply(update, f"No pending confirmation for {action}.")
        return
    if time.time() > float(item.get("deadline", 0.0)):
        store.pop(action, None)
        await safe_reply(update, f"Confirmation expired for {action}.")
        return
    if code != str(item.get("code")):
        await safe_reply(update, "Confirmation code mismatch.")
        return
    callback = item.get("callback")
    store.pop(action, None)
    if not callable(callback):
        await safe_reply(update, f"Confirmation callback missing for {action}.")
        return
    result = await _maybe_await(callback())
    _control_audit("confirm", service, action=action, result=result)
    await safe_reply(update, f"Confirmed {action}: {result if result is not None else 'done'}")


async def cmd_start(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(update, "✅ Nifty Scalper Bot online\n" f"chat_id: {_value(_chat_id(update))}\n" f"mode: {_value(snap.get('effective_mode') or snap.get('mode'))}\n" f"market: {_value(snap.get('market_state'))}\n" f"live_orders_armed: {_bool(snap.get('live_orders_armed'))}\nUse /help")


async def cmd_help(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    del service
    grouped: dict[str, list[CommandSpec]] = {}
    for spec in OPERATOR_COMMANDS:
        grouped.setdefault(spec.category, []).append(spec)
    lines = ["Operator commands"]
    for category, specs in grouped.items():
        lines.append(f"\n{category}")
        for spec in specs:
            safety = "" if spec.safety == "read-only" else f" [{spec.safety}]"
            lines.append(f"/{spec.name}{safety} - {spec.description}")
    await safe_reply(update, "\n".join(lines))


async def cmd_ping(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    del service
    await safe_reply(update, "pong")


async def cmd_status(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    top = snap.get("live_block_reason") or _why_reason(snap) or "none"
    items = {
        "top_blocker": top,
        "build_sha": _resolve_build_sha(),
        "mode": snap.get("mode"),
        "effective_mode": snap.get("effective_mode"),
        "market": snap.get("market_state"),
        "selected_ce": snap.get("selected_ce"),
        "selected_pe": snap.get("selected_pe"),
        "data_hard_ready": _bool(snap.get("data_hard_ready")),
        "evaluation_ready": _bool(snap.get("evaluation_ready")),
        "live_orders_armed": _bool(snap.get("live_orders_armed")),
        "live_block_reason": snap.get("live_block_reason") or "none",
    }
    status = _operator_readiness(snap)
    await safe_reply(
        update,
        _lines(
            f"Status: {status}",
            items,
            groups={
                "Runtime": (
                    "top_blocker",
                    "build_sha",
                    "mode",
                    "effective_mode",
                    "market",
                ),
                "Contracts": ("selected_ce", "selected_pe"),
                "Readiness": (
                    "data_hard_ready",
                    "evaluation_ready",
                    "live_orders_armed",
                    "live_block_reason",
                ),
            },
        ),
    )


async def cmd_health(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    top = snap.get("live_block_reason") or _why_reason(snap) or "none"
    overall = "BLOCKED" if snap.get("live_block_reason") else "WARN" if any(snap.get(k) is None for k in ("mdm", "broker", "runner", "risk", "order")) else "OK"
    await safe_reply(update, _lines(f"Health: {overall}", {"market_data": _component_state("MarketDataManager", snap.get("mdm")), "broker": _component_state("Broker", snap.get("broker")), "telegram": "OK", "strategy_runner": _component_state("StrategyRunner", snap.get("runner")), "risk_execution": "OK" if snap.get("risk") is not None and snap.get("order") is not None else "WARN: risk/execution not fully attached", "top_blocker": top}))


async def cmd_diag(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(
        update,
        _lines(
            "Diagnostics",
            {
                "broker": _bool(snap.get("broker_ready")),
                "websocket": _component_state("WebSocket", snap.get("websocket")),
                "mdm": _component_state("MarketDataManager", snap.get("mdm")),
                "selected_ce": snap.get("selected_ce"),
                "selected_pe": snap.get("selected_pe"),
                "data_hard_ready": _bool(snap.get("data_hard_ready")),
                "evaluation_ready": _bool(snap.get("evaluation_ready")),
                "runner": _component_state("StrategyRunner", snap.get("runner")),
                "live_orders_armed": _bool(snap.get("live_orders_armed")),
                "risk": _component_state("RiskManager", snap.get("risk")),
                "order": _component_state("OrderManager", snap.get("order")),
                "local_entry_precheck": _local_precheck_text(snap),
                "errors": _recent_errors_text(),
            },
            groups={
                "Connectivity": ("broker", "websocket"),
                "Market Data": ("mdm", "selected_ce", "selected_pe"),
                "Hydration": ("data_hard_ready", "evaluation_ready"),
                "Strategy/Core": ("runner",),
                "Execution/Risk": (
                    "live_orders_armed",
                    "risk",
                    "order",
                    "local_entry_precheck",
                ),
                "Last Errors": ("errors",),
            },
        ),
    )


async def cmd_why(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    # A cached entry veto is not proof that the last signal reached execution.
    reason = (
        _why_reason(snap, include_local_precheck=False) or "waiting_for_valid_signal"
    )
    await safe_reply(
        update,
        "Why no trade?\n"
        f"final_reason: {reason}\n"
        "readiness:\n"
        f"  market_open: {_bool(snap.get('market_open'))}\n"
        f"  live_orders_armed: {_bool(snap.get('live_orders_armed'))}\n"
        f"  live_block_reason: {_value(snap.get('live_block_reason'), 'none')}\n"
        f"  selected_ce_exec_ready: {_bool(snap.get('selected_ce_exec_ready'))}\n"
        f"  selected_pe_exec_ready: {_bool(snap.get('selected_pe_exec_ready'))}\n"
        "data:\n"
        f"  selected_ce: {_value(snap.get('selected_ce'))}\n"
        f"  selected_pe: {_value(snap.get('selected_pe'))}\n"
        f"  data_hard_ready: {_bool(snap.get('data_hard_ready'))}\n"
        f"  evaluation_ready: {_bool(snap.get('evaluation_ready'))}\n"
        "strategy:\n"
        f"  last_signal_reason: {_value(snap.get('last_signal_reason'), 'none')}\n"
        f"  candidate_rejects: {_compact(snap.get('candidate_rejects'))}\n"
        f"  regime_gate: {_format_regime_gate(snap.get('regime_gate'))}\n"
        f"  adx_gate: {_value(snap.get('adx_gate'), 'none')}\n"
        "discipline:\n"
        f"  midday_pause: {_format_gate(snap.get('midday_pause'))}\n"
        f"  expiry_theta_gate: {_format_gate(snap.get('expiry_theta_gate'))}\n"
        f"  daily_trades: {_value(snap.get('daily_trades'))}\n"
        f"  max_trades_per_day: {_value(snap.get('max_trades_per_day'))}\n"
        f"  orb_direction_block: {_compact(snap.get('orb_direction_block'))}\n"
        "execution:\n"
        f"  broker_ready: {_bool(snap.get('broker_ready'))}\n"
        "  current_execution_blocker: "
        f"{_value(snap.get('current_execution_blocker'), 'none')}\n"
        f"  local_entry_precheck: {_local_precheck_text(snap)}\n"
        "  current_pnl_reconciliation_blocker: "
        f"{_value(snap.get('current_pnl_reconciliation_blocker'), 'none')}\n"
        "  current_risk_breaker_reason: "
        f"{_value(snap.get('current_risk_breaker_reason'), 'none')}\n"
        "  unresolved_terminal_count: "
        f"{_value(snap.get('unresolved_terminal_count'), 'WARN: unavailable')}\n"
        "  oldest_unresolved_terminal_age_s: "
        f"{_value(snap.get('oldest_unresolved_terminal_age_s'), 'none')}\n"
        "recent_history:\n"
        f"  last_risk_rejection: {_value(snap.get('last_risk_rejection'), 'none')}\n"
        f"  last_order_rejection: {_value(snap.get('last_order_rejection'), 'none')}\n"
        f"  local_pending_orders: {_compact(_count(snap.get('open_orders')))}\n"
        f"  local_open_positions: {_compact(_count(snap.get('open_positions')))}",
    )


async def cmd_check(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(update, _lines("Check", {"connectivity": "OK" if snap.get("broker") or snap.get("websocket") else "WARN: broker/websocket not attached", "market": "OK" if snap.get("mdm") else "WARN: MarketDataManager not attached", "core": "OK" if snap.get("runner") else "WARN: StrategyRunner not attached", "execution": "OK" if snap.get("risk") and snap.get("order") else "WARN: risk/execution not fully attached", "errors": _recent_errors_text(short=True)}))


async def cmd_check_connectivity(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    websocket = snap.get("websocket")
    await safe_reply(update, _lines("Connectivity", {"broker_session": _first_attr(snap.get("broker"), ("is_session_valid", "session_valid", "is_connected")) or _component_state("Broker", snap.get("broker")), "websocket_connected": _first_attr(websocket, ("is_connected", "connected", "is_running")) or _component_state("WebSocket", websocket), "mdm_ready": _bool(_first_attr(snap.get("mdm"), ("is_ready", "ready"))), "datahub_live": _component_state("DataHub", snap.get("data_hub")), "telegram": "OK"}))


def _market_items(snap: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "spot_price": snap.get("spot_price"),
        "selected_ce": snap.get("selected_ce"),
        "selected_ce_quote": snap.get("selected_ce_quote"),
        "selected_ce_tick_age_ms": snap.get("selected_ce_tick_age"),
        "selected_ce_bars": snap.get("selected_ce_bars"),
        "selected_pe": snap.get("selected_pe"),
        "selected_pe_quote": snap.get("selected_pe_quote"),
        "selected_pe_tick_age_ms": snap.get("selected_pe_tick_age"),
        "selected_pe_bars": snap.get("selected_pe_bars"),
        "futures_symbol": snap.get("futures_symbol"),
        "active_basket_symbols": _count(snap.get("active_basket")),
        "active_symbol_tokens": _count(snap.get("active_symbol_tokens")),
        "websocket_subscribed_tokens": _count(snap.get("websocket_subscribed_tokens")),
        "mdm_tracked_symbols": _count(snap.get("mdm_tracked")),
    }


async def cmd_check_market(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    await cmd_market(update, _, service)


async def cmd_market(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    items = _market_items(snap)
    items.update({"data_hard_ready": _bool(snap.get("data_hard_ready")), "evaluation_ready": _bool(snap.get("evaluation_ready"))})
    ready = snap.get("data_hard_ready") is True and snap.get("evaluation_ready") is True
    await safe_reply(
        update,
        _lines(
            "Market: OK" if ready else "Market: WAIT",
            items,
            groups={
                "Underlying": ("spot_price", "futures_symbol"),
                "Call (CE)": (
                    "selected_ce",
                    "selected_ce_quote",
                    "selected_ce_tick_age_ms",
                    "selected_ce_bars",
                ),
                "Put (PE)": (
                    "selected_pe",
                    "selected_pe_quote",
                    "selected_pe_tick_age_ms",
                    "selected_pe_bars",
                ),
                "Readiness": ("data_hard_ready", "evaluation_ready"),
                "Subscriptions": (
                    "active_basket_symbols",
                    "active_symbol_tokens",
                    "websocket_subscribed_tokens",
                    "mdm_tracked_symbols",
                ),
            },
        ),
    )


async def cmd_check_core(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    ctx = _context(service)
    runner = snap.get("runner")
    await safe_reply(
        update,
        _lines(
            "Core",
            {
                "startup_phase": _first_attr(ctx, ("startup_phase", "phase")),
                "data_phase": _first_attr(ctx, ("data_phase", "readiness_mode")),
                "runner": _component_state("StrategyRunner", runner),
                "runner_running": _bool(
                    _first_attr(runner, ("running", "is_running", "_running"))
                ),
                "evaluation_ready": _bool(snap.get("evaluation_ready")),
                "last_strategy_gate_reason": snap.get("last_signal_reason") or "none",
                "last_candidate_rejects": _compact(snap.get("candidate_rejects")),
                "regime_current_state": _value(snap.get("regime_state")),
                "regime_raw_state": _value(snap.get("regime_raw_state")),
                "recorded_underlying_direction": _value(
                    snap.get("recorded_underlying_direction")
                ),
                "regime_gate": _format_regime_gate(snap.get("regime_gate")),
                "adx_gate": _value(snap.get("adx_gate"), "none"),
                "orb_direction_state": _compact(snap.get("orb_direction_block")),
            },
        ),
    )


def _local_precheck_text(snap: Mapping[str, Any]) -> str:
    return _value(
        snap.get("local_entry_precheck"),
        (
            "clear on cached state"
            if snap.get("local_entry_precheck_available")
            else "WARN: unverified"
        ),
    )


def _execution_items(snap: Mapping[str, Any]) -> dict[str, Any]:
    items = {
        "live_orders_armed": _bool(snap.get("live_orders_armed")),
        "live_block_reason": snap.get("live_block_reason") or "none",
        "execution_block_reason": _value(snap.get("execution_block_reason"), "none"),
        "selected_ce_exec_ready": _bool(snap.get("selected_ce_exec_ready")),
        "selected_pe_exec_ready": _bool(snap.get("selected_pe_exec_ready")),
        "broker_ready": _bool(snap.get("broker_ready")),
        "risk_breaker": (
            snap.get("risk_breaker")
            if snap.get("risk_breaker") is not None
            else _component_state("RiskManager", snap.get("risk"))
        ),
        "current_execution_blocker": snap.get("current_execution_blocker") or "none",
        "current_pnl_reconciliation_blocker": (
            snap.get("current_pnl_reconciliation_blocker") or "none"
        ),
        "current_risk_breaker_reason": (
            snap.get("current_risk_breaker_reason") or "none"
        ),
        "unresolved_terminal_count": snap.get("unresolved_terminal_count"),
        "unresolved_terminal_prior_sessions": snap.get(
            "unresolved_terminal_prior_sessions"
        ),
        "unresolved_terminal_this_session": snap.get(
            "unresolved_terminal_this_session"
        ),
        "oldest_unresolved_terminal_age_s": (
            snap.get("oldest_unresolved_terminal_age_s") or "none"
        ),
        "daily_trades": snap.get("daily_trades"),
        "max_trades_per_day": snap.get("max_trades_per_day"),
        "midday_pause": _format_gate(snap.get("midday_pause")),
        "expiry_theta_gate": _format_gate(snap.get("expiry_theta_gate")),
        "recent_last_order_rejection": snap.get("last_order_rejection") or "none",
        "recent_last_risk_rejection": snap.get("last_risk_rejection") or "none",
        "local_pending_orders": _count(snap.get("open_orders")),
        "local_open_positions": _count(snap.get("open_positions")),
        "local_entry_precheck": _local_precheck_text(snap),
        "bracket_manager_attached": _bool(snap.get("bracket_manager_attached")),
        "unresolved_exit": _value(snap.get("unresolved_exit"), "none"),
        "kill_switch_latched": snap.get("kill_switch_latched"),
    }

    last_order_rejection = snap.get("last_order_rejection")
    if last_order_rejection and not any(
        snap.get(key)
        for key in (
            "live_block_reason",
            "execution_block_reason",
            "current_execution_blocker",
            "current_pnl_reconciliation_blocker",
            "current_risk_breaker_reason",
        )
    ):
        items["stale_last_skip_reason"] = last_order_rejection
    return items


async def cmd_check_execution(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    await cmd_exec(update, _, service)


async def cmd_exec(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    blocker = snap.get("current_execution_blocker")
    if (
        blocker
        or snap.get("live_orders_armed") is False
        or snap.get("broker_ready") is False
        or snap.get("risk_breaker") is True
        or snap.get("kill_switch_latched") is True
        or snap.get("local_entry_precheck")
    ):
        status = "BLOCKED"
    elif all(
        snap.get(key) is True
        for key in (
            "live_orders_armed",
            "broker_ready",
            "local_entry_precheck_available",
        )
    ):
        status = "OK"
    else:
        status = "WAIT"
    await safe_reply(
        update,
        _lines(
            f"Execution: {status}",
            _execution_items(snap),
            groups={
                "Admission": (
                    "live_orders_armed",
                    "broker_ready",
                    "selected_ce_exec_ready",
                    "selected_pe_exec_ready",
                    "live_block_reason",
                    "execution_block_reason",
                    "current_execution_blocker",
                    "current_pnl_reconciliation_blocker",
                ),
                "Risk": (
                    "risk_breaker",
                    "current_risk_breaker_reason",
                    "daily_trades",
                    "max_trades_per_day",
                    "midday_pause",
                    "expiry_theta_gate",
                    "kill_switch_latched",
                ),
                "Exposure and protection": (
                    "local_pending_orders",
                    "local_open_positions",
                    "bracket_manager_attached",
                    "local_entry_precheck",
                    "unresolved_exit",
                    "unresolved_terminal_count",
                    "oldest_unresolved_terminal_age_s",
                    "unresolved_terminal_prior_sessions",
                    "unresolved_terminal_this_session",
                ),
                "Recent rejection history": (
                    "recent_last_order_rejection",
                    "recent_last_risk_rejection",
                    "stale_last_skip_reason",
                ),
            },
        ),
    )


async def cmd_risk(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(
        update,
        _lines(
            "Risk",
            {
                "breaker": snap.get("current_risk_breaker"),
                "breaker_reason": snap.get("current_risk_breaker_reason") or "none",
                "daily_pnl": snap.get("daily_pnl"),
                "daily_loss_limit": snap.get("daily_loss_limit"),
                "trades_today": snap.get("daily_trades"),
                "max_trades_per_day": snap.get("max_trades_per_day"),
                "last_risk_rejection": snap.get("last_risk_rejection") or "none",
            },
        ),
    )


async def cmd_positions(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    broker_positions = _first_attr(
        snap.get("broker"), ("positions", "get_positions", "get_open_positions")
    )
    local_positions = snap.get("open_positions")
    broker_count = _count(broker_positions)
    local_count = _count(local_positions)
    if not isinstance(broker_count, int) or not isinstance(local_count, int):
        match_hint = "WARN: position count unavailable"
    elif broker_count == local_count:
        match_hint = "COUNT MATCH: verify symbols and quantities via /reconcile"
    else:
        match_hint = "WARN: verify broker/local quantity"
    await safe_reply(
        update,
        _lines(
            "Positions",
            {
                "broker_positions": _compact(broker_positions),
                "broker_position_count": broker_count,
                "local_positions": _compact(local_positions),
                "local_position_count": local_count,
                "match_hint": match_hint,
            },
        ),
    )


def _active_bracket_summary(bracket_manager: Any) -> Any:
    if bracket_manager is None:
        return None
    for name in ("active_brackets", "brackets", "_active_brackets", "_brackets"):
        value = getattr(bracket_manager, name, None)
        if isinstance(value, Mapping):
            if not value:
                return "none"
            first_key = next(iter(value))
            data = _obj_to_dict(value[first_key])
            return {"bracket_id": first_key, "symbol": data.get("symbol"), "state": data.get("exit_state") or data.get("entry_status"), "qty": data.get("quantity"), "remaining": data.get("remaining_quantity"), "entry": data.get("entry_price"), "sl": data.get("sl_trigger_price") or data.get("current_sl"), "tp": data.get("tp_trigger_price") or data.get("current_target"), "exit_pending": data.get("exit_pending") or data.get("exit_in_progress")}
    getter = getattr(bracket_manager, "snapshot", None) or getattr(bracket_manager, "status", None)
    return _safe_call(getter) if callable(getter) else None


async def cmd_bracket(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(update, _lines("Bracket", {"attached": _bool(snap.get("bracket_manager_attached")), "unresolved_exit": _value(snap.get("unresolved_exit"), "none"), "active_bracket": _compact(_active_bracket_summary(snap.get("bracket_manager")))}))


async def cmd_reconcile(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    pm = snap.get("position_manager")
    order = snap.get("order")
    report = None
    for owner in (pm, order):
        for name in ("reconciliation_snapshot", "reconcile_snapshot", "reconciliation_report", "diagnostic_reconciliation_snapshot"):
            func = getattr(owner, name, None)
            if callable(func):
                report = _safe_call(func)
                if report is not None:
                    break
        if report is not None:
            break
    if report is None:
        report = {"broker_positions": _count(_first_attr(snap.get("broker"), ("positions", "get_positions", "get_open_positions"))), "local_positions": _count(snap.get("open_positions")), "open_orders": _count(snap.get("open_orders")), "unresolved_exit": snap.get("unresolved_exit") or "none", "orphan_positions": _first_attr(pm, ("orphan_count", "orphan_positions_count")) or 0}
    await safe_reply(update, _lines("Reconciliation (read-only)", _obj_to_dict(report) or {"summary": _compact(report)}))


async def cmd_doctor(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    reason = _why_reason(snap) or "waiting_for_valid_signal"
    status = _operator_readiness(snap)
    await safe_reply(
        update,
        _lines(
            "Doctor",
            {
                "status": status,
                "top_reason": reason,
                "data_hard_ready": _bool(snap.get("data_hard_ready")),
                "evaluation_ready": _bool(snap.get("evaluation_ready")),
                "live_orders_armed": _bool(snap.get("live_orders_armed")),
                "execution_blocker": snap.get("current_execution_blocker") or "none",
                "local_entry_precheck": _local_precheck_text(snap),
                "risk_breaker_reason": snap.get("current_risk_breaker_reason")
                or "none",
                "errors": _recent_errors_text(short=True),
            },
        ),
    )


async def cmd_today(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    pm = snap.get("position_manager")
    await safe_reply(
        update,
        _lines(
            "Today",
            {
                "daily_pnl": snap.get("daily_pnl"),
                "trades_today": snap.get("daily_trades"),
                "max_trades_per_day": snap.get("max_trades_per_day"),
                "open_positions": _count(snap.get("open_positions")),
                "open_orders": _count(snap.get("open_orders")),
                "last_trade": _compact(
                    _first_attr(pm, ("last_trade", "last_closed_trade", "latest_trade"))
                ),
                "last_order_rejection": snap.get("last_order_rejection") or "none",
                "last_risk_rejection": snap.get("last_risk_rejection") or "none",
            },
        ),
    )


async def cmd_latency(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(
        update,
        _lines(
            "Latency",
            {
                "selected_ce_tick_age_ms": snap.get("selected_ce_tick_age"),
                "selected_pe_tick_age_ms": snap.get("selected_pe_tick_age"),
                "ws_last_tick_age_s": snap.get("ws_last_tick_age_s"),
                "ws_last_pong_age_s": snap.get("ws_last_pong_age_s"),
                "order_latency_ms": _first_attr(
                    snap.get("order"),
                    (
                        "last_order_latency_ms",
                        "order_latency_ms",
                        "p95_order_latency_ms",
                    ),
                ),
                "rest_latency_ms": _first_attr(
                    snap.get("broker"),
                    ("last_latency_ms", "latency_ms", "p95_latency_ms"),
                ),
            },
        ),
    )


async def cmd_version(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    deps = getattr(service, "deps", service)
    sha = _resolve_build_sha()
    if sha == "unknown":
        sha = (
            getattr(deps, "git_sha", None)
            or getattr(service, "git_sha", None)
            or "unknown"
        )
    await safe_reply(
        update,
        _lines(
            "Version",
            {
                "app_version": getattr(deps, "app_version", None)
                or getattr(service, "app_version", None),
                "git_sha": sha,
                "build": getattr(deps, "build", None)
                or getattr(service, "build", None)
                or "unknown",
                "mode": getattr(service, "mode", None),
            },
        ),
    )


async def cmd_errors(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    del service
    await safe_reply(update, _recent_errors_text())


async def cmd_logs(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    del service
    n = _parse_count(update, default=80, lo=10, hi=200)
    text = await asyncio.to_thread(lambda: "\n".join(_log_ring_tail(n)))
    text = text or "No logs buffered yet."
    if len(text) > 3500:
        text = "…(truncated)…\n" + text[-3500:]
    await safe_reply(update, text)


async def cmd_dumplogs(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    del service
    import io
    import time as _time

    n = _parse_count(update, default=1500, lo=50, hi=2000)
    text = await asyncio.to_thread(lambda: "\n".join(_log_ring_tail(n)))
    text = (text or "No logs buffered yet.")[-200_000:]
    bio = io.BytesIO(text.encode("utf-8"))
    bio.name = f"niftybot-logs-{_time.strftime('%Y%m%d-%H%M%S')}.txt"
    chat = getattr(update, "effective_chat", None)
    sender = getattr(chat, "send_document", None) if chat is not None else None
    if sender is None:
        await safe_reply(update, "Cannot send a document to this chat.")
        return
    await sender(InputFile(bio))


def _session_window_ist(now: "datetime | None" = None) -> "tuple[str, str]":
    """Inclusive HH:MM bounds of the NSE trading session in IST."""
    start = os.getenv("SESSION_LOG_START_IST", "09:00")
    end = os.getenv("SESSION_LOG_END_IST", "15:30")
    return start, end


def _filter_session_lines(lines: "list[str]", start: str, end: str) -> "list[str]":
    """Keep lines whose leading HH:MM:SS falls inside the session window.

    Log lines begin with an IST wall-clock timestamp. Lines without a parseable
    leading timestamp (tracebacks, continuations) are RETAINED so multi-line
    records are not silently broken apart.
    Args: lines, start, end. Returns: filtered lines. Raises: none.
    """
    kept: list[str] = []
    inside = False
    for line in lines:
        stamp = line[:5]
        if len(line) >= 8 and line[2] == ":" and line[5] == ":" and stamp[:2].isdigit():
            inside = start <= stamp <= end
            if inside:
                kept.append(line)
            continue
        # Continuation line: follow the state of the record it belongs to.
        if inside:
            kept.append(line)
    return kept


async def cmd_sessionlogs(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    """Full trading-session logs (09:00-15:30 IST) as a downloadable file."""
    del service
    import gzip
    import io
    import time as _time

    start, end = _session_window_ist()
    ring_lines = await asyncio.to_thread(lambda: _log_ring_tail(200_000))
    session_lines = await asyncio.to_thread(
        _filter_session_lines, ring_lines, start, end
    )
    if not session_lines:
        await safe_reply(
            update,
            f"No buffered logs inside {start}-{end} IST yet. "
            f"({len(ring_lines)} lines buffered overall.)",
        )
        return

    text = "\n".join(session_lines)
    stamp = _time.strftime("%Y%m%d")
    raw = text.encode("utf-8")

    chat = getattr(update, "effective_chat", None)
    sender = getattr(chat, "send_document", None) if chat is not None else None
    if sender is None:
        await safe_reply(update, "Cannot send a document to this chat.")
        return

    # Telegram caps uploads; gzip keeps a full session comfortably inside it.
    if len(raw) > 4_000_000:
        payload = io.BytesIO(gzip.compress(raw))
        payload.name = f"niftybot-session-{stamp}.txt.gz"
    else:
        payload = io.BytesIO(raw)
        payload.name = f"niftybot-session-{stamp}.txt"

    await sender(InputFile(payload))
    await safe_reply(
        update,
        f"Session {start}-{end} IST: {len(session_lines)} lines "
        f"({len(raw) // 1024} KB uncompressed).",
    )


async def cmd_stderror(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    err = _first_attr(_context(service), ("last_exception", "last_error", "runtime_exception"))
    await safe_reply(update, str(err) if err else "No runtime exception captured.")


async def cmd_selftest(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    snap = _runtime_snapshot(service)
    await safe_reply(update, _lines("Selftest (read-only)", {"settings": "OK" if _expected_chat_id(service) is not None else "WARN: Telegram chat id missing", "telegram_authorized": "OK", "mdm": _component_state("MarketDataManager", snap.get("mdm")), "datahub": _component_state("DataHub", snap.get("data_hub")), "runner": _component_state("StrategyRunner", snap.get("runner")), "broker": _component_state("Broker", snap.get("broker")), "selected_ce": snap.get("selected_ce"), "selected_pe": snap.get("selected_pe"), "hydration": _bool(snap.get("data_hard_ready")), "readiness": _bool(snap.get("evaluation_ready"))}))


async def cmd_pause(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    ctx = _context(service)
    order = _dep(service, "order_manager", "safe_order_manager")
    for owner, names in ((service, ("pause_trading", "pause_entries")), (ctx, ("pause_trading", "pause_entries", "set_live_orders_armed")), (order, ("pause_trading", "pause_queue", "pause_entries"))):
        for name in names:
            func = getattr(owner, name, None)
            if callable(func):
                result = await _maybe_await(func(False) if name == "set_live_orders_armed" else func())
                _control_audit("pause", service, action="pause", result=result)
                await safe_reply(update, f"Paused new entries: {result if result is not None else name}")
                return
    _control_audit("pause", service, action="pause", result="not_wired")
    await safe_reply(update, "Pause handler not wired.")


async def cmd_resume(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    ctx = _context(service)
    order = _dep(service, "order_manager", "safe_order_manager")

    async def _resume() -> Any:
        for owner, names in ((service, ("resume_trading", "resume_entries")), (ctx, ("resume_trading", "resume_entries", "set_live_orders_armed")), (order, ("resume_trading", "resume_queue", "resume_entries"))):
            for name in names:
                func = getattr(owner, name, None)
                if callable(func):
                    return await _maybe_await(func(True) if name == "set_live_orders_armed" else func())
        return "resume handler not wired"

    await _request_confirmation(update, service, action="resume", description="resume new entries if runtime readiness allows it", callback=_resume)


async def cmd_shadow(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    args = [a.lower() for a in _command_args(update)]
    getter = getattr(service, "get_shadow_mode", None) or getattr(getattr(service, "deps", None), "get_shadow_mode", None)
    setter = getattr(service, "set_shadow_mode", None) or getattr(getattr(service, "deps", None), "set_shadow_mode", None)
    if not args:
        state = _safe_call(getter) if callable(getter) else getattr(service, "shadow_mode", None)
        await safe_reply(update, f"shadow_mode: {_value(state)}")
        return
    if args[0] not in {"on", "off"}:
        await safe_reply(update, "Usage: /shadow [on|off]")
        return
    enabled = args[0] == "on"

    async def _apply_shadow() -> Any:
        if callable(setter):
            return await _maybe_await(setter(enabled))
        try:
            setattr(service, "shadow_mode", enabled)
            return enabled
        except Exception:  # noqa: BLE001
            return "shadow setter not wired"

    if enabled:
        result = await _apply_shadow()
        _control_audit("shadow", service, action="shadow_on", result=result)
        await safe_reply(update, f"shadow_mode set to {enabled}: {result}")
        return
    await _request_confirmation(update, service, action="shadow_off", description="turn shadow mode OFF and allow live-routing policy to take effect", callback=_apply_shadow)


async def cmd_guarded_vwap(
    update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any
) -> None:
    """Inspect or confirm a single persisted pilot flag, never arm or place orders."""
    from nifty_scalper_bot.config.strategy_taxonomy import guarded_vwap_live_enabled
    from nifty_scalper_bot.ops.service_control import queue_validated_restart
    from nifty_scalper_bot.superlite_admin_core import ENV_PATH, read_env, write_env

    if not _private_operator(update, service):
        await safe_reply(
            update, "Guarded VWAP requires the authorized private operator chat."
        )
        return
    args = [arg.lower() for arg in _command_args(update)]
    if args not in ([], ["status"], ["on"], ["off"]):
        await safe_reply(update, "Usage: /guarded_vwap [status|on|off]")
        return

    def config_available() -> bool:
        return (
            os.getenv("DEPLOYMENT_PLATFORM") == "aws_lightsail"
            and ENV_PATH.is_file()
            and not ENV_PATH.is_symlink()
        )

    if not config_available():
        await safe_reply(
            update, "Guarded VWAP: protected runtime configuration unavailable."
        )
        return
    key = "ENABLE_GUARDED_VWAP_LIVE"
    if not args or args == ["status"]:
        configured = await asyncio.to_thread(read_env)
        if not configured:
            await safe_reply(update, "Guarded VWAP: cannot read configuration.")
            return
        value = configured.get(key, "false").strip().lower()
        requested = value in {"1", "true", "yes", "on"}
        await safe_reply(
            update,
            f"Guarded VWAP configured={str(requested).lower()} "
            f"effective={str(guarded_vwap_live_enabled()).lower()}. "
            "Effective state also requires existing LIVE authorization.",
        )
        return

    desired = "true" if args == ["on"] else "false"

    def persist_and_queue() -> str:
        if not config_available():
            return "not saved: protected runtime configuration unavailable"
        try:
            write_env({key: desired})
        except OSError:
            return "not saved: protected runtime configuration write failed"
        result = queue_validated_restart()
        if not result.ok:
            return f"configured={desired}; restart not confirmed: {result.message}"
        return f"configured={desired}; validated restart queued, not yet effective"

    async def apply_setting() -> str:
        return await asyncio.to_thread(persist_and_queue)

    await _request_confirmation(
        update,
        service,
        action="guarded_vwap",
        description=(
            f"Set {key}={desired}; request broker-safe restart. "
            "This experimental route affects real-money entry eligibility in "
            "already-authorized LIVE mode; no risk or global arm change."
        ),
        callback=apply_setting,
    )


async def _call_emergency_hook(func: Callable[..., Any], *, name: str) -> Any:
    for args, kwargs in (((), {"reason": "telegram_emergency"}), (("telegram_emergency",), {}), ((), {})):
        try:
            return await _maybe_await(func(*args, **kwargs))
        except TypeError:
            continue
    raise TypeError(f"{name} emergency hook signature unsupported")


async def cmd_emergency(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    order = _dep(service, "order_manager", "safe_order_manager")
    for owner in (service, order):
        for name in ("emergency_stop", "engage_kill_switch", "kill_switch"):
            func = getattr(owner, name, None)
            if callable(func):
                result = await _call_emergency_hook(func, name=name)
                _control_audit("emergency", service, action=name, result=result)
                await safe_reply(update, f"Emergency kill switch triggered: {result if result is not None else name}")
                return
    _control_audit("emergency", service, action="emergency", result="not_wired")
    await safe_reply(update, "Emergency handler not wired.")


async def cmd_flatten(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    order = _dep(service, "order_manager", "safe_order_manager")

    async def _flatten() -> Any:
        for owner in (service, order):
            for name in ("close_all_positions", "flatten_all", "flatten_positions"):
                func = getattr(owner, name, None)
                if callable(func):
                    return await _maybe_await(func())
        return "flatten handler not wired"

    await _request_confirmation(update, service, action="flatten", description="flatten bot-owned open positions", callback=_flatten)


async def cmd_cancel_pending(update: Update, _: ContextTypes.DEFAULT_TYPE, service: Any) -> None:
    order = _dep(service, "order_manager", "safe_order_manager")

    async def _cancel() -> Any:
        for name in ("cancel_pending_orders", "cancel_all_open_orders", "cancel_non_protective_orders"):
            func = getattr(order, name, None)
            if callable(func):
                return await _maybe_await(func())
        return "cancel-pending handler not wired"

    await _request_confirmation(update, service, action="cancel_pending", description="cancel pending non-protective/open orders", callback=_cancel)


OPERATOR_COMMANDS: list[CommandSpec] = [
    CommandSpec("start", "show bot online and compact command menu", cmd_start, "Core"),
    CommandSpec("help", "grouped operator command menu", cmd_help, "Core"),
    CommandSpec("ping", "simple bot responsiveness check", cmd_ping, "Core"),
    CommandSpec("status", "compact current runtime status", cmd_status, "Core"),
    CommandSpec(
        "why",
        "reason no trade was taken / current trade rejection reason",
        cmd_why,
        "Trading decisions",
    ),
    CommandSpec("doctor", "one-shot triage: status, blocker, execution and recent errors", cmd_doctor, "Core"),
    CommandSpec("health", "system health and important alerts", cmd_health, "Diagnostics"),
    CommandSpec("diag", "full diagnostics summary", cmd_diag, "Diagnostics"),
    CommandSpec("check", "subsystem readiness overview", cmd_check, "Diagnostics"),
    CommandSpec("check_connectivity", "broker, websocket, data, Telegram connectivity", cmd_check_connectivity, "Diagnostics"),
    CommandSpec(
        "check_market",
        "market data, selected CE/PE, hydration, quote/depth status",
        cmd_check_market,
        "Market",
    ),
    CommandSpec(
        "check_core",
        "strategy runner, regime, session, startup/readiness state",
        cmd_check_core,
        "Trading decisions",
    ),
    CommandSpec(
        "check_execution",
        "live-order arming, risk, positions, open orders, bracket status",
        cmd_check_execution,
        "Execution",
    ),
    CommandSpec("market", "operator-grade selected CE/PE quote, depth, age and bar status", cmd_market, "Market"),
    CommandSpec("exec", "execution state, blockers, open orders, positions and bracket protection", cmd_exec, "Execution"),
    CommandSpec(
        "risk",
        "daily risk, breaker, trades and latest rejection",
        cmd_risk,
        "Risk and performance",
    ),
    CommandSpec("positions", "broker/local position comparison", cmd_positions, "Execution"),
    CommandSpec("bracket", "active virtual bracket, SL/TP/trailing and unresolved-exit state", cmd_bracket, "Execution"),
    CommandSpec("reconcile", "read-only broker/local reconciliation report", cmd_reconcile, "Execution"),
    CommandSpec(
        "today",
        "today's P&L/trade count/open exposure summary",
        cmd_today,
        "Risk and performance",
    ),
    CommandSpec("latency", "quote, WebSocket, REST and order latency snapshot", cmd_latency, "Diagnostics"),
    CommandSpec("version", "app version, build and git SHA", cmd_version, "Diagnostics"),
    CommandSpec("errors", "recent error log summary", cmd_errors, "Logs"),
    CommandSpec("logs", "recent log lines inline (/logs [N])", cmd_logs, "Logs"),
    CommandSpec(
        "sessionlogs",
        "full trading session 09:00-15:30 IST as a file",
        cmd_sessionlogs,
        "Logs",
    ),
    CommandSpec("dumplogs", "download recent logs as a .txt file (/dumplogs [N])", cmd_dumplogs, "Logs"),
    CommandSpec("stderror", "last runtime exception/error details", cmd_stderror, "Logs"),
    CommandSpec("selftest", "run non-invasive system self-test", cmd_selftest, "Diagnostics"),
    CommandSpec("pause", "pause new entries while keeping protective exits alive", cmd_pause, "Control", "control"),
    CommandSpec("resume", "request confirmed resume of new entries", cmd_resume, "Control", "confirmed-control"),
    CommandSpec("shadow", "inspect or toggle shadow mode (/shadow [on|off])", cmd_shadow, "Control", "confirmed-control"),
    CommandSpec(
        "guarded_vwap",
        "inspect or request guarded VWAP pilot setting (/guarded_vwap [status|on|off])",
        cmd_guarded_vwap,
        "Control",
        "confirmed-control",
    ),
    CommandSpec("emergency", "immediate kill switch / disable live damage path", cmd_emergency, "Control", "emergency"),
    CommandSpec("flatten", "confirmed flatten of bot-owned open positions", cmd_flatten, "Control", "confirmed-destructive"),
    CommandSpec(
        "flat",
        "alias for confirmed flatten of bot-owned open positions",
        cmd_flatten,
        "Control",
        "confirmed-destructive",
    ),
    CommandSpec("cancel_pending", "confirmed cancel of pending non-protective/open orders", cmd_cancel_pending, "Control", "confirmed-destructive"),
    CommandSpec("confirm", "confirm a pending sensitive control command", cmd_confirm, "Control", "confirmation"),
]
OPERATOR_COMMAND_NAMES: tuple[str, ...] = tuple(spec.name for spec in OPERATOR_COMMANDS)


def _remove_command_handlers(application: Application) -> None:
    handlers = getattr(application, "handlers", None)
    if not isinstance(handlers, dict):
        return
    for group, group_handlers in list(handlers.items()):
        handlers[group] = [h for h in group_handlers if not isinstance(h, CommandHandler)]


def registered_command_names(application: Application) -> list[str]:
    commands: set[str] = set()
    handlers = getattr(application, "handlers", {})
    for group_handlers in getattr(handlers, "values", lambda: [])():
        for handler in group_handlers:
            raw = getattr(handler, "commands", None)
            if raw:
                commands.update(str(cmd) for cmd in raw)
    return sorted(commands)


def register_operator_commands(application: Application, service: Any) -> list[str]:
    _remove_command_handlers(application)
    for spec in OPERATOR_COMMANDS:
        application.add_handler(CommandHandler(spec.name, _make_bound_handler(service, spec.handler)))
    commands = registered_command_names(application)
    LOG.info("TELEGRAM_COMMAND_REGISTRY_FINAL commands=%s", commands)
    return commands


__all__ = [
    "CommandSpec",
    "OPERATOR_COMMANDS",
    "OPERATOR_COMMAND_NAMES",
    "register_operator_commands",
    "registered_command_names",
    "safe_reply",
    "require_authorized_chat",
]
