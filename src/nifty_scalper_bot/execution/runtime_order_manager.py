"""File purpose:
    Implement the single production order manager used by the trading runtime.

Key responsibilities:
    - Apply unresolved-exit entry blocking before broker submission.
    - Run bounded entry recovery and finalize partial-entry reconciliation.
    - Reject costly VWAP continuation retries against durable first-attempt prices.
    - Revalidate original entry limits and midpoint spread costs before
      repricing an unfilled broker order.
    - Finalize automatic TP1 only after protected entry price and sizing are final.
    - Preserve the original cumulative target-cost repair allowance.
    - Own bracket-anchor provenance and execution preflight quote selection directly;
      extract cached quote diagnostics once per candidate.
    - Delegate unchanged order operations to ``order_manager_core``.
    - Expose a cached-only entry diagnostic that never evaluates a live submission.

Operational constraints:
    - Protective exits must bypass entry blocking.
    - Recovery must remain bounded and must not create duplicate broker orders.
    - Skip downstream partial-fill/bracket reconciliation for regressive
      broker statuses without new fills; use preserved order status for
      late cumulative-fill reconciliation.
- Reattaches exactly matched delayed fills to canonical position and bracket owners.
"""

from __future__ import annotations

import inspect
import math
import os
import threading
import time
from contextlib import suppress
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import nifty_scalper_bot.execution.operator_control as _operator_control
from nifty_scalper_bot.execution import order_manager_core as _core
from nifty_scalper_bot.execution.affordability import _risk_budget_snapshot
from nifty_scalper_bot.execution.entry_geometry import (
    release_prebroker_entry_reservation,
)
from nifty_scalper_bot.execution.entry_recovery import (
    _finalize_partial_entry,
    _recover_submit,
    pending_entry_is_settled,
    pending_entry_is_terminal_unfilled,
    pending_entry_order_evidence,
)
from nifty_scalper_bot.execution.entry_recovery import (
    current_entry_blocker as _current_entry_blocker,
)
from nifty_scalper_bot.execution.native_entry_gate import (
    NO_BLOCK,
    block_result,
    configure_provider,
)
from nifty_scalper_bot.execution.position_snapshot import decode_position_snapshot
from nifty_scalper_bot.execution.readiness import resolve_quote_bid_ask_spread
from nifty_scalper_bot.risk.cost_model import (
    cost_half_spread_for_buy_entry,
    estimate_protective_stop_limit_loss,
    estimate_round_trip_cost,
    evaluate_net_reward_risk,
)
from nifty_scalper_bot.risk.net_rr_gate import minimum_target_for_net_rr
from nifty_scalper_bot.strategies.signal_identity import order_setup_context

_EXIT_IDENTITY_KWARGS = {"linked_entry_order_id", "trade_lifecycle_id", "bracket_id"}
_CORE_PLACE_ORDER_SIGNATURE = inspect.signature(_core.OrderManager.place_order)
_EXIT_TAG_PREFIXES = ("EXIT", "EXIT_", "SL_", "TP_", "EOD_")
_REDUCE_TAG_PREFIXES = ("FLATTEN", "EXIT_FLATTEN", "SQUAREOFF", "PANIC")
_ENTRY_PRICE_ANCHOR_LOCK = threading.RLock()


def _truthy_check_risk_disabled(value: Any) -> bool:
    return value is False or str(value).strip().lower() in {"0", "false", "no", "off"}


def _normalise_protective_intent_kwargs(
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Add explicit intent only for proven risk-bypassed protective orders."""
    cleaned = dict(kwargs)
    current_intent = str(cleaned.get("intent") or "").strip().upper()
    if current_intent:
        cleaned["intent"] = current_intent
        return cleaned

    tag = str(cleaned.get("tag") or "").strip().upper()
    if not tag or not _truthy_check_risk_disabled(cleaned.get("check_risk", True)):
        return cleaned

    if tag.startswith(_REDUCE_TAG_PREFIXES):
        cleaned["intent"] = "REDUCE"
        cleaned.setdefault("strategy_name", "operator_flatten")
    elif tag.startswith(_EXIT_TAG_PREFIXES):
        cleaned["intent"] = "EXIT"
        cleaned.setdefault("strategy_name", "protective_exit")
    return cleaned


def _bind_place_order(
    args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> dict[str, Any] | None:
    try:
        bound = _CORE_PLACE_ORDER_SIGNATURE.bind_partial(None, *args, **dict(kwargs))
        return {key: value for key, value in bound.arguments.items() if key != "self"}
    except Exception:
        return None


def _release_failed_prebroker_entry_reservation(
    manager: Any, kwargs: Mapping[str, Any]
) -> bool:
    """Release only a proven, normally returned pre-broker entry rejection."""
    try:
        released = release_prebroker_entry_reservation(manager, kwargs)
    except Exception:
        return False
    if not released:
        return False
    logger = getattr(manager, "_logger", None)
    log = getattr(logger, "info", None)
    if callable(log):
        log(
            "PREBROKER_ENTRY_RESERVATION_RELEASED symbol=%s reason=%s",
            kwargs.get("symbol"),
            (getattr(manager, "_last_order_decision", {}) or {}).get("block_reason"),
            extra={
                "event": "PREBROKER_ENTRY_RESERVATION_RELEASED",
                "symbol": kwargs.get("symbol"),
                "block_reason": (
                    getattr(manager, "_last_order_decision", {}) or {}
                ).get("block_reason"),
            },
        )
    return True


def _place_order_with_prebroker_reservation_cleanup(
    manager: Any,
    place_order: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Call native placement and clean up only a normal local rejection."""
    result = place_order(*args, **kwargs)
    if result is None:
        _release_failed_prebroker_entry_reservation(manager, kwargs)
    return result


def _strip_exit_identity_kwargs(
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return core-compatible kwargs while retaining supported exit identity.

    Older core ``place_order`` signatures did not accept these lifecycle fields,
    so this compatibility helper used to remove them.  The canonical core now
    accepts and persists them; keep the helper/API but stop discarding identity.
    """

    cleaned = dict(kwargs)
    identity = {key: cleaned[key] for key in _EXIT_IDENTITY_KWARGS if key in cleaned}
    return cleaned, identity


def _positive_float(value: Any) -> float | None:
    with suppress(TypeError, ValueError):
        parsed = float(value)
        if math.isfinite(parsed) and parsed > 0.0:
            return parsed
    return None


def _positive_int(value: Any) -> int:
    with suppress(TypeError, ValueError, OverflowError):
        parsed = int(float(value))
        if parsed > 0:
            return parsed
    return 0


def _cost_adjust_entry_target(manager: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Raise only a distance-anchored BUY option target enough to preserve net RR.

    The stop, entry, quantity and final risk gate are never changed. Explicit
    technical/absolute targets are immutable. If transaction costs require more
    than the original cumulative uplift allowed by ``minimum_target_for_net_rr``,
    return the order unchanged so the final risk gate still rejects it.
    """
    if not bool(kwargs.get("check_risk", True)):
        return kwargs
    if str(kwargs.get("intent") or "ENTRY").strip().upper() != "ENTRY":
        return kwargs
    if str(kwargs.get("side") or "").strip().upper() != "BUY":
        return kwargs
    symbol = str(kwargs.get("symbol") or "").strip().upper()
    if not symbol.endswith(("CE", "PE")):
        return kwargs

    provenance_raw = kwargs.get("trade_provenance")
    if not isinstance(provenance_raw, Mapping):
        return kwargs
    provenance = dict(provenance_raw)
    if str(provenance.get("bracket_anchor_mode") or "").strip().lower() != "distance":
        return kwargs
    if bool(provenance.get("net_rr_target_adjusted")):
        return kwargs

    entry = _positive_float(kwargs.get("price"))
    stop = _positive_float(kwargs.get("stop_loss"))
    target = _positive_float(kwargs.get("take_profit"))
    quantity = _positive_int(kwargs.get("quantity"))
    if entry is None or stop is None or target is None or quantity <= 0:
        return kwargs
    if not (stop < entry < target):
        return kwargs

    uplift_origin = None
    base_target = target
    if provenance.get("premium_cost_target_adjusted") is True:
        arrival = _positive_float(provenance.get("entry_arrival_price"))
        original_risk = _positive_float(
            provenance.get("premium_cost_floor_original_distance")
        )
        original_target = _positive_float(
            provenance.get("premium_cost_floor_original_target")
        )
        runner_target = _positive_float(provenance.get("premium_cost_adjusted_target"))
        if (
            arrival is None
            or original_risk is None
            or original_target is None
            or runner_target is None
            or not (original_risk < arrival < original_target < runner_target)
            or abs(target - (runner_target + (entry - arrival))) > 0.01
        ):
            # Missing or inconsistent provenance cannot grant another uplift.
            return kwargs
        uplift_origin = (arrival, original_risk, original_target)
        base_target = entry + (original_target - arrival)

    metadata: dict[str, Any] = {}
    quote_getter = getattr(manager, "_get_latest_quote_safe", None)
    diagnostics = getattr(manager, "_extract_quote_diagnostics", None)
    if callable(quote_getter):
        with suppress(Exception):
            quote = quote_getter(symbol) or {}
            quote_info = diagnostics(quote) if callable(diagnostics) else quote
            if isinstance(quote_info, Mapping):
                bid = _positive_float(quote_info.get("bid"))
                ask = _positive_float(quote_info.get("ask"))
                if bid is not None:
                    metadata["bid"] = bid
                if ask is not None:
                    metadata["ask"] = ask

    signal = SimpleNamespace(
        symbol=symbol,
        action="BUY",
        quantity=quantity,
        entry_price=entry,
        stop_loss=stop,
        take_profit=target,
        metadata=metadata,
    )
    adjusted_target = minimum_target_for_net_rr(signal, uplift_origin=uplift_origin)
    if adjusted_target is None or adjusted_target <= target + 1e-9:
        return kwargs

    risk_points = entry - stop
    old_rr = (base_target - entry) / risk_points
    new_rr = (adjusted_target - entry) / risk_points
    adjusted_provenance = dict(provenance)
    adjusted_provenance["net_rr_target_adjusted"] = True
    adjusted_provenance.setdefault("original_take_profit", float(base_target))
    adjusted_provenance["cost_adjusted_take_profit"] = float(adjusted_target)
    adjusted_provenance["net_rr_target_adjustment_r"] = float(new_rr - old_rr)

    adjusted = dict(kwargs)
    adjusted["take_profit"] = float(adjusted_target)
    adjusted["trade_provenance"] = adjusted_provenance

    logger = getattr(manager, "_logger", None)
    log = getattr(logger, "info", None)
    if callable(log):
        log(
            "NET_RR_TARGET_ADJUSTED symbol=%s entry=%.2f stop=%.2f old_tp=%.2f new_tp=%.2f old_gross_rr=%.3f new_gross_rr=%.3f",
            symbol,
            entry,
            stop,
            base_target,
            adjusted_target,
            old_rr,
            new_rr,
            extra={
                "event": "NET_RR_TARGET_ADJUSTED",
                "symbol": symbol,
                "entry": entry,
                "stop_loss": stop,
                "original_take_profit": base_target,
                "adjusted_take_profit": adjusted_target,
                "old_gross_rr": old_rr,
                "new_gross_rr": new_rr,
            },
        )
    return adjusted


def _maybe_reprice_open_entry(
    manager: Any,
    order: Any,
    payload: Mapping[str, Any],
) -> bool:
    """Reprice only a fully unfilled BUY after its original gates re-pass."""
    enabled = str(
        os.getenv("ENTRY_OPEN_REPRICE_ENABLED", "true") or "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return False
    live_checker = getattr(manager, "is_live_mode", None)
    if not callable(live_checker):
        return False
    try:
        if not bool(live_checker()):
            return False
    except Exception:
        return False
    status_obj = getattr(order, "status", None)
    status = (
        str(payload.get("status") or getattr(status_obj, "name", status_obj) or "")
        .strip()
        .upper()
        .replace("_", " ")
    )
    intent = str(getattr(order, "intent", "") or "").strip().upper()
    side = str(getattr(order, "side", "") or "").strip().upper()
    symbol = str(getattr(order, "symbol", "") or "").strip().upper()
    order_type_obj = getattr(order, "order_type", None)
    order_type = (
        str(getattr(order_type_obj, "name", order_type_obj) or "").strip().upper()
    )
    filled = max(
        _positive_int(payload.get("filled_quantity")),
        _positive_int(getattr(order, "filled_quantity", 0)),
    )
    if (
        status != "OPEN"
        or intent != "ENTRY"
        or side != "BUY"
        or not symbol.endswith(("CE", "PE"))
        or order_type != "LIMIT"
        or filled > 0
    ):
        return False

    current_price = _positive_float(getattr(order, "price", None))
    order_id = str(getattr(order, "order_id", "") or "").strip()
    if current_price is None or not order_id:
        return False
    provenance_raw = getattr(order, "trade_provenance", None)
    provenance = provenance_raw if isinstance(provenance_raw, dict) else {}
    if provenance is not provenance_raw:
        setattr(order, "trade_provenance", provenance)
    anchor_mode = str(provenance.get("bracket_anchor_mode") or "").strip().lower()
    guard = provenance.get("entry_reprice_guard")
    if (
        anchor_mode != "distance"
        or not isinstance(guard, Mapping)
        or provenance.get("entry_open_reprice_restored")
        or provenance.get("entry_open_reprice_inflight")
        or provenance.get("entry_open_reprice_uncertain")
    ):
        return False
    strategy = (
        str(
            guard.get("strategy_name")
            or provenance.get("strategy_name")
            or provenance.get("strategy")
            or getattr(order, "strategy_name", "")
            or ""
        )
        .strip()
        .upper()
    )
    if strategy.replace("_", "") == "VWAPPRO":
        # An order callback has no fresh strategy qualification. A new higher
        # limit must not silently move the original reclaim thesis/target.
        # Keep the original order's normal timeout/reconciliation unchanged.
        return False
    count = _positive_int(provenance.get("entry_open_reprice_count"))
    try:
        max_modifications = max(
            0, int(os.getenv("ENTRY_OPEN_REPRICE_MAX_MODIFICATIONS", "2") or 2)
        )
    except ValueError:
        max_modifications = 2
    if count >= max_modifications:
        return False

    now = time.monotonic()
    try:
        min_interval = max(
            0.0,
            float(os.getenv("ENTRY_OPEN_REPRICE_MIN_INTERVAL_SECONDS", "0.35") or 0.35),
        )
    except ValueError:
        min_interval = 0.35
    last_at = _positive_float(provenance.get("entry_open_reprice_last_monotonic"))
    if last_at is not None and now - last_at < min_interval:
        return False

    quote_getter = getattr(manager, "_get_latest_quote_safe", None)
    diagnostics = getattr(manager, "_extract_quote_diagnostics", None)
    if not callable(quote_getter):
        return False
    try:
        raw_quote = quote_getter(symbol) or {}
    except Exception:
        return False
    if (
        not isinstance(raw_quote, Mapping)
        or str(raw_quote.get("source") or "").lower()
        not in {"ws", "ws_full", "websocket", "websocket_full", "stream"}
        or raw_quote.get("tradable_quote") is not True
        or raw_quote.get("depth_available") is not True
        or raw_quote.get("source_timestamp_valid") is not True
    ):
        return False
    quote = diagnostics(raw_quote) if callable(diagnostics) else raw_quote
    if not isinstance(quote, Mapping):
        return False
    bid = _positive_float(quote.get("bid"))
    ask = _positive_float(quote.get("ask"))
    age_ms = quote.get("age_ms")
    try:
        age = float(age_ms) if age_ms is not None else None
    except (TypeError, ValueError):
        age = None
    try:
        max_age_ms = min(
            float(os.getenv("ENTRY_OPEN_REPRICE_MAX_QUOTE_AGE_MS", "1000") or 1000),
            float(guard["max_quote_age_ms"]),
        )
        max_spread_pct = float(guard["max_spread_pct"])
        min_depth_qty = int(guard["min_depth_qty"])
        signal_age_limit = float(guard["max_signal_age_seconds"])
        drift_limit = float(guard["max_entry_drift_pct"])
        signal_price = float(guard["entry_price"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    if (
        not all(
            math.isfinite(value) and value >= 0.0
            for value in (
                max_age_ms,
                max_spread_pct,
                signal_age_limit,
                drift_limit,
                signal_price,
            )
        )
        or signal_price <= 0.0
        or min_depth_qty < 0
    ):
        return False
    if signal_age_limit > 0.0:
        decision_ts = _positive_float(provenance.get("decision_ts"))
        if decision_ts is None:
            return False
        signal_age = time.time() - decision_ts
        if not 0.0 <= signal_age <= signal_age_limit:
            return False
    required_qty = _positive_int(getattr(order, "quantity", 0))
    if (
        bid is None
        or ask is None
        or ask <= bid
        or age is None
        or not math.isfinite(age)
        or age < 0.0
        or age > max_age_ms
        or ask <= current_price
        or (ask - bid) / ((ask + bid) / 2.0) * 100.0 > max_spread_pct
        or _positive_int(quote.get("ask_qty")) < required_qty
        or _positive_int(quote.get("bid_qty")) <= 0
        or _positive_int(quote.get("depth_qty")) < min_depth_qty
    ):
        return False

    # Legacy/recovered orders without the original broker-limit identity
    # cannot prove correct stop reanchoring after a modified-order fill.
    anchor_price = _positive_float(provenance.get("entry_order_original_limit_price"))
    if anchor_price is None:
        return False
    try:
        max_deviation_pct = max(
            0.0,
            float(os.getenv("ENTRY_OPEN_REPRICE_MAX_DEVIATION_PCT", "0.75") or 0.75),
        )
    except ValueError:
        max_deviation_pct = 0.75
    deviation_pct = (ask - anchor_price) / anchor_price * 100.0
    if deviation_pct > max_deviation_pct:
        return False

    rounder = getattr(manager, "_round_to_tick", None)
    try:
        new_price = (
            float(rounder(ask)) if callable(rounder) else round(ask / 0.05) * 0.05
        )
    except Exception:
        return False
    new_price = round(new_price, 2)
    try:
        min_ticks = max(1, int(os.getenv("ENTRY_OPEN_REPRICE_MIN_TICKS", "1") or 1))
    except ValueError:
        min_ticks = 1
    if new_price - current_price < 0.05 * min_ticks - 1e-9:
        return False

    # A repriced limit is a new economic decision, not permission to chase
    # a quote merely because it is within the price-deviation budget.
    # For distance-anchored brackets, evaluate the planned stop and target
    # after preserving their initial distances around the new fill price.
    stop_price = _positive_float(getattr(order, "stop_loss", None))
    target_price = _positive_float(getattr(order, "take_profit", None))
    quantity = _positive_int(getattr(order, "quantity", 0))
    if (
        stop_price is None
        or target_price is None
        or quantity <= 0
        or not (stop_price < anchor_price < target_price)
    ):
        return False
    delta = new_price - anchor_price
    # The quote was already verified above. Reserve the unpaid crossing
    # exactly as the initial entry and affordability gates do.
    cost_half_spread = cost_half_spread_for_buy_entry(
        entry_price=new_price,
        ask_price=ask,
        observed_half_spread=(ask - bid) / 2.0,
    )
    economics = evaluate_net_reward_risk(
        entry_price=new_price,
        stop_price=stop_price + delta,
        target_price=target_price + delta,
        quantity=quantity,
        half_spread=cost_half_spread,
    )
    if not economics.allowed:
        logger = getattr(manager, "_logger", None)
        log = getattr(logger, "info", None)
        if callable(log):
            log(
                "ENTRY_OPEN_REPRICE_NET_RR_BLOCKED order_id=%s symbol=%s "
                "net_rr=%.3f minimum=%.3f",
                order_id,
                symbol,
                economics.net_rr,
                economics.minimum,
            )
        return False

    # Re-read canonical remaining risk before changing an accepted broker
    # order. The earlier preflight cannot authorize higher stop-limit loss.
    risk_owner = getattr(manager, "_risk_manager", None)
    lot_size = _positive_int(getattr(order, "resolved_lot_size", 0))
    try:
        balance = float(getattr(risk_owner, "account_balance", 0.0) or 0.0)
        budget = _risk_budget_snapshot(
            manager,
            lot_size,
            available_balance=balance,
            refresh_risk=True,
        )[2]
        risk_at_limit = estimate_protective_stop_limit_loss(
            entry_price=new_price,
            stop_price=stop_price + delta,
            quantity=quantity,
            half_spread=cost_half_spread,
        )
        if (
            budget is None
            or not math.isfinite(float(budget))
            or float(budget) <= 0.0
            or risk_at_limit > float(budget) + 1e-9
        ):
            return False
    except (TypeError, ValueError, OverflowError):
        return False

    # Reuse the original entry contract rather than invent a second sizing
    # authority. Reserved broker margin may make this conservative; never
    # increase the pending limit when the full quantity is not affordable.
    try:
        plan = _core.TradePlan(
            symbol=symbol,
            side="BUY",
            quantity=quantity,
            entry_price=signal_price,
            stop_loss=stop_price + delta,
            take_profit=target_price + delta,
            strategy_name=str(guard.get("strategy_name") or "runner"),
            signal_id=getattr(order, "signal_id", None),
            client_order_id=getattr(order, "client_order_id", None),
            trade_lifecycle_id=getattr(order, "trade_lifecycle_id", None),
            basket_version=getattr(order, "basket_version", None),
            instrument_token=getattr(order, "instrument_token", None),
            contract_expiry=getattr(order, "contract_expiry", None),
            product=str(getattr(order, "product", "") or "MIS"),
            requested_lots=_positive_int(getattr(order, "requested_lots", 0)),
            resolved_lot_size=lot_size,
            max_quote_age_ms=int(max_age_ms),
            max_spread_pct=max_spread_pct,
            min_depth_qty=min_depth_qty,
            max_signal_age_seconds=signal_age_limit,
            max_entry_drift_pct=drift_limit,
            trade_provenance=dict(provenance),
        )
        if manager.current_entry_blocker() is not None:
            return False
        validation = manager._validate_trade_plan(plan)
        if not validation.allowed:
            return False
        validated_quote = validation.details.get("quote")
        if (
            not isinstance(validated_quote, Mapping)
            or validated_quote.get("ask") != ask
        ):
            return False
        effective_plan, rejection = manager._apply_entry_margin_gate(plan, new_price)
        if (
            rejection is not None
            or effective_plan is None
            or effective_plan.quantity != quantity
        ):
            return False
    except Exception:
        return False

    modifier = getattr(manager, "modify_order", None)
    if not callable(modifier):
        return False
    # Poll and WS callbacks share the same order. Reserve one modification
    # attempt before touching the broker, without holding the lock during I/O.
    with manager._lock:
        if (
            age + (time.monotonic() - now) * 1000.0 > max_age_ms
            or manager._orders.get(order_id) is not order
            or getattr(order, "trade_provenance", None) is not provenance
            or _positive_int(getattr(order, "filled_quantity", 0)) > 0
            or getattr(order, "price", None) != current_price
            or order.status in _core.OrderManager.FINAL_STATUSES
            or _positive_int(provenance.get("entry_open_reprice_count")) != count
            or provenance.get("entry_open_reprice_inflight")
            or provenance.get("entry_open_reprice_uncertain")
        ):
            return False
        provenance["entry_open_reprice_count"] = count + 1
        provenance["entry_open_reprice_last_monotonic"] = now
        provenance["entry_open_reprice_inflight"] = True
    try:
        modified = bool(modifier(order_id, price=new_price))
    except Exception:
        modified = False
    with manager._lock:
        provenance.pop("entry_open_reprice_inflight", None)
        if modified:
            order.price = new_price
            provenance["entry_open_reprice_anchor_price"] = float(anchor_price)
            provenance["entry_open_reprice_last_price"] = new_price
        else:
            # A failed/unknown acknowledgement cannot authorize another chase.
            provenance["entry_open_reprice_uncertain"] = True
    manager.save_orders()
    manager._persist_order_snapshot(order)
    if not modified:
        return False
    logger = getattr(manager, "_logger", None)
    log = getattr(logger, "info", None)
    if callable(log):
        log(
            "ENTRY_OPEN_REPRICED order_id=%s symbol=%s old_price=%.2f "
            "new_price=%.2f count=%s/%s",
            order_id,
            symbol,
            current_price,
            new_price,
            count + 1,
            max_modifications,
            extra={
                "event": "ENTRY_OPEN_REPRICED",
                "order_id": order_id,
                "symbol": symbol,
                "old_price": current_price,
                "new_price": new_price,
                "count": count + 1,
                "max_modifications": max_modifications,
                "anchor_price": anchor_price,
                "deviation_pct": deviation_pct,
            },
        )
    return True


def _enrich_trade_plan_exit_provenance(
    plan: Any,
    *,
    finalize_tp1: bool = True,
    final_entry_price: float | None = None,
) -> Any:
    """Persist bracket provenance; defer auto-TP1 until final sizing if needed."""
    provenance = getattr(plan, "trade_provenance", {})
    enriched = dict(provenance) if isinstance(provenance, Mapping) else {}
    enriched.setdefault(
        "bracket_anchor_mode",
        str(getattr(plan, "bracket_anchor_mode", "distance") or "distance"),
    )
    setattr(plan, "trade_provenance", enriched)
    if str(getattr(plan, "intent", "ENTRY") or "ENTRY").upper() not in {
        "ENTRY",
        "SCALE_IN",
        "REVERSAL",
    }:
        return plan

    quantity = _positive_int(getattr(plan, "quantity", 0))
    lot_size = _positive_int(getattr(plan, "resolved_lot_size", 0))
    entry = _positive_float(
        final_entry_price
        if final_entry_price is not None
        else getattr(plan, "entry_price", None)
    )
    stop = _positive_float(getattr(plan, "stop_loss", None))
    target = _positive_float(getattr(plan, "take_profit", None))
    side = str(getattr(plan, "side", "BUY") or "BUY").upper()

    if lot_size > 0:
        enriched["resolved_lot_size"] = lot_size

    risk = None
    reward = None
    if entry is not None and stop is not None and target is not None:
        risk = entry - stop if side == "BUY" else stop - entry
        reward = target - entry if side == "BUY" else entry - target
        if risk > 0.0 and reward > 0.0:
            if final_entry_price is not None:
                enriched["initial_risk_points"] = float(risk)
                enriched["initial_reward_points"] = float(reward)
                enriched["initial_reward_risk"] = float(reward / risk)
            else:
                enriched.setdefault("initial_risk_points", float(risk))
                enriched.setdefault("initial_reward_points", float(reward))
                enriched.setdefault("initial_reward_risk", float(reward / risk))
        else:
            risk = reward = None

    tp1_enabled = str(
        os.getenv("ENABLE_TP1_SCALE_OUT", "true") or "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    total_lots = quantity // lot_size if lot_size > 0 else 0
    auto_tp1 = enriched.get("tp1_source") == "auto_cost_gated" or (
        not enriched.get("tp1_source") and "tp1_incremental_cost" in enriched
    )
    if auto_tp1:
        for key in (
            "tp1_price",
            "tp1_qty",
            "tp1_source",
            "tp1_incremental_cost",
            "tp1_incremental_edge_multiple",
            "tp1_min_incremental_edge_multiple",
            "tp1_final_entry_price",
        ):
            enriched.pop(key, None)
    existing_tp1_price = _positive_float(enriched.get("tp1_price"))
    existing_tp1_qty = _positive_int(enriched.get("tp1_qty"))
    tp1_status = "skipped"
    tp1_skip_reason = "unknown"

    if existing_tp1_price is not None and existing_tp1_qty > 0:
        if not finalize_tp1:
            tp1_status = "pending_reanchor"
            tp1_skip_reason = "pending_final_entry"
        elif (
            lot_size > 0
            and existing_tp1_qty % lot_size == 0
            and existing_tp1_qty < quantity
            and entry is not None
            and target is not None
            and (
                entry < existing_tp1_price < target
                if side == "BUY"
                else target < existing_tp1_price < entry
            )
        ):
            tp1_status = "armed"
            tp1_skip_reason = ""
        else:
            enriched.pop("tp1_price", None)
            enriched.pop("tp1_qty", None)
            tp1_skip_reason = "explicit_tp1_invalid_final_geometry"
    elif lot_size <= 0:
        tp1_skip_reason = "lot_size_unresolved"
    elif not tp1_enabled:
        tp1_skip_reason = "disabled"
    elif total_lots < 2:
        tp1_skip_reason = "single_lot"
    elif not finalize_tp1:
        tp1_status = "pending_reanchor"
        tp1_skip_reason = "pending_final_entry"
    elif risk is None or reward is None or entry is None or target is None:
        tp1_skip_reason = "invalid_geometry"
    else:
        tp1_r = _positive_float(os.getenv("TP1_R_MULT", "1.0")) or 1.0
        tp1_lots = max(1, total_lots // 2)
        tp1_qty = tp1_lots * lot_size
        tp1_price = entry + risk * tp1_r if side == "BUY" else entry - risk * tp1_r
        strictly_before_final = (
            entry < tp1_price < target if side == "BUY" else target < tp1_price < entry
        )
        if tp1_qty >= quantity:
            tp1_skip_reason = "no_remainder"
        elif not strictly_before_final:
            tp1_skip_reason = "not_before_final_target"
        else:
            two_order_cost = estimate_round_trip_cost(
                entry_price=entry,
                exit_price=target,
                quantity=quantity,
                executed_orders=2,
            )
            three_order_cost = estimate_round_trip_cost(
                entry_price=entry,
                exit_price=target,
                quantity=quantity,
                executed_orders=3,
            )
            incremental_cost = max(0.0, three_order_cost.total - two_order_cost.total)
            tp1_gross_reward = abs(tp1_price - entry) * tp1_qty
            edge_multiple = (
                tp1_gross_reward / incremental_cost
                if incremental_cost > 0.0
                else float("inf")
            )
            try:
                min_incremental_edge = max(
                    0.0,
                    float(os.getenv("TP1_MIN_INCREMENTAL_EDGE_MULTIPLE", "2.0") or 2.0),
                )
            except ValueError:
                min_incremental_edge = 2.0
            enriched["tp1_incremental_cost"] = float(incremental_cost)
            enriched["tp1_incremental_edge_multiple"] = float(edge_multiple)
            enriched["tp1_min_incremental_edge_multiple"] = float(min_incremental_edge)
            enriched["tp1_final_entry_price"] = float(entry)
            if edge_multiple < min_incremental_edge:
                tp1_skip_reason = "incremental_cost_edge_thin"
            else:
                enriched["tp1_price"] = float(tp1_price)
                enriched["tp1_qty"] = int(tp1_qty)
                enriched["tp1_source"] = "auto_cost_gated"
                tp1_status = "armed"
                tp1_skip_reason = ""

    enriched["tp1_status"] = tp1_status
    if tp1_skip_reason:
        enriched["tp1_skip_reason"] = tp1_skip_reason
    else:
        enriched.pop("tp1_skip_reason", None)

    trailing_mult = _positive_float(enriched.get("trailing_atr_mult"))
    if trailing_mult is None:
        trailing_mult = _positive_float(os.getenv("BRACKET_TRAILING_ATR_MULT", "0"))
    if trailing_mult is not None:
        enriched["trailing_atr_mult"] = float(trailing_mult)

    setattr(plan, "trade_provenance", enriched)
    return plan


def _submit_core_with_exit_provenance(manager: Any, plan: Any) -> Any:
    """Carry original entry limits; final TP1 follows canonical sizing."""
    _enrich_trade_plan_exit_provenance(plan, finalize_tp1=False)
    if isinstance(plan, _core.TradePlan):
        plan.trade_provenance["entry_reprice_guard"] = {
            "entry_price": plan.entry_price,
            "strategy_name": plan.strategy_name,
            "max_quote_age_ms": plan.max_quote_age_ms,
            "max_spread_pct": plan.max_spread_pct,
            "min_depth_qty": plan.min_depth_qty,
            "max_signal_age_seconds": plan.max_signal_age_seconds,
            "max_entry_drift_pct": plan.max_entry_drift_pct,
        }
    return _core.OrderManager.submit_trade_plan_result(manager, plan)


def _submit_with_setup_price_guard(manager: Any, plan: Any) -> Any:
    """Prevent repeat VWAP continuation buys chasing a first broker attempt.

    The anchor is durably written BEFORE touching the broker, retained if the
    response is uncertain, and removed only on a proven pre-broker rejection.
    Exit/reduce orders and other independently identified setups are untouched.
    """

    def _submit() -> Any:
        return _recover_submit(_submit_core_with_exit_provenance, manager, plan)

    provenance = getattr(plan, "trade_provenance", None)
    if not isinstance(provenance, Mapping):
        return _submit()
    setup_name = str(provenance.get("setup_name") or "")
    strategy = str(getattr(plan, "strategy_name", "") or "")
    if (
        setup_name != "vwap_continuation"
        or strategy.replace("_", "").upper() != "VWAPPRO"
        or str(getattr(plan, "intent", "ENTRY") or "ENTRY").upper() != "ENTRY"
        or str(getattr(plan, "side", "") or "").upper() != "BUY"
        or not manager.is_live_mode()
    ):
        return _submit()

    contract = provenance.get("setup_contract")
    setup_id = (
        str(contract.get("setup_id") or "") if isinstance(contract, Mapping) else ""
    ) or str(provenance.get("setup_id") or "")
    signal_id = str(getattr(plan, "signal_id", "") or "")
    symbol = str(getattr(plan, "symbol", "") or "").strip().upper()
    if not symbol or not (setup_id or signal_id):
        # No stable identity; the canonical plan validator still owns rejection.
        return _submit()
    try:
        price = float(getattr(plan, "entry_price", 0.0) or 0.0)
    except (TypeError, ValueError):
        return _submit()
    if not math.isfinite(price) or price <= 0:
        return _submit()

    state_owner = getattr(manager, "_positions", None)
    reader = getattr(state_owner, "get_risk_circuit_state", None)
    writer = getattr(state_owner, "persist_risk_circuit_state", None)
    date_reader = getattr(state_owner, "_trading_date_ist", None)
    if not callable(reader) or not callable(writer) or not callable(date_reader):
        return _core.TradePlanSubmitResult(
            accepted=False,
            reason="entry_price_guard_state_unavailable",
            broker_attempted=False,
        )
    now = time.time()
    today = str(date_reader())
    key = "|".join((symbol, strategy.upper(), setup_id or signal_id))
    newly_reserved = False
    with _ENTRY_PRICE_ANCHOR_LOCK:
        try:
            circuit = reader()
            if not isinstance(circuit, Mapping):
                raise ValueError("entry anchor circuit invalid")
            prior = (
                circuit.get("entry_attempt_price_anchors")
                if circuit.get("trading_date") == today
                else None
            )
            anchors = dict(prior) if isinstance(prior, Mapping) else {}
            anchors = {
                str(k): v
                for k, v in anchors.items()
                if isinstance(v, Mapping)
                and isinstance(v.get("at"), (int, float))
                and 0 <= now - float(v["at"]) <= 900
            }
            record = anchors.get(key)
            if record is not None:
                first = float(record["price"])
                if first <= 0 or not math.isfinite(first):
                    raise ValueError("invalid persisted entry anchor")
                drift = (price - first) / first * 100.0
                if drift > 2.0:
                    logger = getattr(manager, "_logger", None)
                    warn = getattr(logger, "warning", None)
                    if callable(warn):
                        warn(
                            (
                                "ENTRY_SAME_SETUP_PRICE_CHASE_BLOCKED symbol=%s "
                                "drift_pct=%.2f"
                            ),
                            symbol,
                            drift,
                            extra={
                                "event": "ENTRY_SAME_SETUP_PRICE_CHASE_BLOCKED",
                                "symbol": symbol,
                                "signal_id": signal_id,
                                "setup_id": setup_id,
                                "first_price": first,
                                "candidate_price": price,
                                "drift_pct": drift,
                                "limit_pct": 2.0,
                            },
                        )
                    return _core.TradePlanSubmitResult(
                        accepted=False,
                        reason="same_setup_adverse_reprice",
                        details={
                            "symbol": symbol,
                            "setup_id": setup_id,
                            "first_price": first,
                            "candidate_price": price,
                            "drift_pct": round(drift, 4),
                            "limit_pct": 2.0,
                        },
                        broker_attempted=False,
                    )
            else:
                if len(anchors) >= 128:
                    oldest = min(anchors, key=lambda k: float(anchors[k]["at"]))
                    anchors.pop(oldest)
                anchors[key] = {"price": price, "at": now}
                writer(entry_attempt_price_anchors=anchors)
                newly_reserved = True
        except (OSError, ValueError, TypeError, RuntimeError):
            return _core.TradePlanSubmitResult(
                accepted=False,
                reason="entry_price_guard_persistence_unavailable",
                broker_attempted=False,
            )

    result = _submit()
    if newly_reserved and not bool(getattr(result, "broker_attempted", False)):
        with _ENTRY_PRICE_ANCHOR_LOCK:
            try:
                circuit = reader()
                current = circuit.get("entry_attempt_price_anchors")
                if isinstance(current, Mapping):
                    retained = dict(current)
                    if retained.get(key) == {"price": price, "at": now}:
                        retained.pop(key, None)
                        writer(entry_attempt_price_anchors=retained)
            except (OSError, ValueError, TypeError, RuntimeError):
                # Fail closed: retaining an unnecessary anchor is safer than
                # forgetting a possibly broker-attempted buy across a restart.
                logger = getattr(manager, "_logger", None)
                warn = getattr(logger, "warning", None)
                if callable(warn):
                    warn("ENTRY_PRICE_ANCHOR_CLEANUP_UNCONFIRMED symbol=%s", symbol)
    return result


def _depth_top_quantity(quote: Any, side: str) -> int:
    """Return positive top-level executable quantity from Zerodha FULL depth."""
    if not isinstance(quote, Mapping):
        return 0
    depth = quote.get("depth")
    if not isinstance(depth, Mapping):
        return 0
    levels = depth.get(side)
    if not isinstance(levels, (list, tuple)) or not levels:
        return 0
    top = levels[0]
    if not isinstance(top, Mapping):
        return 0
    for key in ("quantity", "qty"):
        value = top.get(key)
        try:
            parsed = int(float(value or 0))
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return 0


def _cached_quote(provider: Any, symbol: str) -> Mapping[str, Any] | None:
    """Read cached quote evidence without triggering broker/HTTP pulls."""
    getter = getattr(provider, "get_latest_tick", None)
    if callable(getter):
        try:
            quote = getter(symbol)
        except Exception:
            quote = None
        if isinstance(quote, Mapping) and quote:
            return quote

    getter = getattr(provider, "get_quote", None)
    if callable(getter):
        try:
            quote = getter(symbol, allow_pull=False)
        except TypeError:
            quote = None
        except Exception:
            quote = None
        if isinstance(quote, Mapping) and quote:
            return quote

    getter = getattr(provider, "get_tick", None)
    if callable(getter):
        try:
            quote = getter(symbol)
        except Exception:
            quote = None
        if isinstance(quote, Mapping) and quote:
            return quote
    return None


class RuntimeOrderManager(_core.OrderManager):
    """Production order manager with native recovery and entry gating."""

    _entry_submission_active_tag: str | None = None
    _entry_submission_owner_thread: int | None = None

    def _extract_quote_diagnostics(self, quote: Mapping[str, Any]) -> dict[str, Any]:
        """Extend core diagnostics with existing Zerodha FULL depth fields."""
        diagnostics = dict(_core.OrderManager._extract_quote_diagnostics(self, quote))
        if not isinstance(quote, Mapping):
            return diagnostics

        current_bid = float(diagnostics.get("bid") or 0.0)
        current_ask = float(diagnostics.get("ask") or 0.0)
        if current_bid <= 0.0 or current_ask <= 0.0:
            bid, ask, spread_pct, _source = resolve_quote_bid_ask_spread(dict(quote))
            if bid is not None and ask is not None and bid > 0.0 and ask > bid:
                diagnostics["bid"] = float(bid)
                diagnostics["ask"] = float(ask)
                diagnostics["spread"] = float(ask - bid)
                if spread_pct is not None:
                    diagnostics["spread_pct"] = float(spread_pct)

        try:
            bid_qty = int(diagnostics.get("bid_qty") or 0)
        except (TypeError, ValueError):
            bid_qty = 0
        try:
            ask_qty = int(diagnostics.get("ask_qty") or 0)
        except (TypeError, ValueError):
            ask_qty = 0
        if bid_qty <= 0:
            bid_qty = _depth_top_quantity(quote, "buy")
            diagnostics["bid_qty"] = bid_qty
        if ask_qty <= 0:
            ask_qty = _depth_top_quantity(quote, "sell")
            diagnostics["ask_qty"] = ask_qty
        diagnostics["depth_qty"] = max(0, bid_qty) + max(0, ask_qty)
        return diagnostics

    def _get_latest_quote_safe(self, symbol: str) -> dict[str, Any] | None:
        """Prefer executable cached evidence, then freshness; never pull implicitly."""
        best = None
        best_age = None
        best_rank = 0
        best_fresh = False
        # A stale full book cannot defeat a current executable top-of-book.
        fresh_limit_ms = float(_core.app_settings.ORDER_MAX_QUOTE_AGE_MS)
        normalized_symbol = _core.normalize_symbol(symbol)
        seen_providers: set[int] = set()

        for attr in (
            "_market_data_manager",
            "market_data_manager",
            "_market_data",
            "_data_hub",
            "data_hub",
        ):
            provider = getattr(self, attr, None)
            if provider is None or id(provider) in seen_providers:
                continue
            seen_providers.add(id(provider))
            candidate = _cached_quote(provider, symbol)
            if not isinstance(candidate, Mapping) or not candidate:
                continue
            candidate_symbol = str(candidate.get("symbol") or "").strip()
            if (
                candidate_symbol
                and _core.normalize_symbol(candidate_symbol) != normalized_symbol
            ):
                continue
            try:
                diagnostics = self._extract_quote_diagnostics(candidate)
                candidate_ltp = float(diagnostics.get("ltp") or 0.0)
                age = diagnostics.get("age_ms")
                candidate_age = float(age) if age is not None else None
                bid = float(diagnostics.get("bid") or 0.0)
                ask = float(diagnostics.get("ask") or 0.0)
                bid_qty = int(diagnostics.get("bid_qty") or 0)
                ask_qty = int(diagnostics.get("ask_qty") or 0)
            except (AttributeError, TypeError, ValueError, OverflowError):
                continue
            if (
                candidate_ltp <= 0.0
                or candidate_age is None
                or not math.isfinite(candidate_age)
                or candidate_age < 0.0
            ):
                continue
            candidate_rank = 0
            if 0.0 < bid < ask:
                candidate_rank = 2 if bid_qty > 0 and ask_qty > 0 else 1
            candidate_fresh = candidate_age <= fresh_limit_ms
            if (
                best is None
                or (candidate_fresh and not best_fresh)
                or (
                    candidate_fresh == best_fresh
                    and (
                        candidate_rank > best_rank
                        or (
                            candidate_rank == best_rank
                            and (best_age is None or candidate_age < best_age)
                        )
                    )
                )
            ):
                best = candidate
                best_age = candidate_age
                best_rank = candidate_rank
                best_fresh = candidate_fresh

        return dict(best) if isinstance(best, Mapping) else None

    def emergency_stop(self, reason: str = "telegram_emergency") -> dict[str, Any]:
        """Pause entries, cancel pending orders and flatten open exposure."""
        return _operator_control.emergency_stop(self, reason=reason)

    def engage_kill_switch(self, reason: str = "telegram_emergency") -> dict[str, Any]:
        """Compatibility alias for the canonical emergency-stop control."""
        return self.emergency_stop(reason=reason)

    def kill_switch(self, reason: str = "telegram_emergency") -> dict[str, Any]:
        """Compatibility alias for the canonical emergency-stop control."""
        return self.emergency_stop(reason=reason)

    def cancel_pending_orders(self) -> dict[str, Any]:
        """Cancel currently open or pending broker orders."""
        return _operator_control.cancel_pending_orders(self)

    def cancel_all_open_orders(self) -> dict[str, Any]:
        """Compatibility alias for canonical pending-order cancellation."""
        return self.cancel_pending_orders()

    def cancel_non_protective_orders(self) -> dict[str, Any]:
        """Compatibility alias for canonical pending-order cancellation."""
        return self.cancel_pending_orders()

    def flatten_all(
        self,
        reason: str = "telegram_flatten",
        *,
        cancel_first: bool = True,
    ) -> dict[str, Any]:
        """Cancel pending orders and flatten every non-zero exposure."""
        return _operator_control.flatten_all(
            self,
            reason=reason,
            cancel_first=cancel_first,
        )

    def flatten_positions(
        self,
        reason: str = "telegram_flatten",
        *,
        cancel_first: bool = True,
    ) -> dict[str, Any]:
        """Compatibility alias for the canonical flatten operation."""
        return self.flatten_all(reason=reason, cancel_first=cancel_first)

    def close_all_positions(
        self,
        reason: str = "telegram_flatten",
        *,
        cancel_first: bool = True,
    ) -> dict[str, Any]:
        """Compatibility alias for the canonical flatten operation."""
        return self.flatten_all(reason=reason, cancel_first=cancel_first)

    def set_trade_plan_rebuilder(
        self,
        callback: Callable[..., Any] | None,
    ) -> None:
        self._trade_plan_rebuilder = callback

    def set_unresolved_exit_provider(self, provider: Any | None) -> None:
        configure_provider(self, provider)
        # The provider is the canonical runtime bracket owner. Reconciliation
        # already reads ``order_manager._bracket_manager``; keep both references
        # aligned so a broker-flat snapshot can clear a completed exit lifecycle.
        self._bracket_manager = provider

    def _release_resolved_entry_reconciliation_blocker(
        self, blocker: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        """Release only a terminal-unfilled entry blocker proven broker-flat.

        The entry-recovery latch is intentionally fail-closed while broker truth is
        uncertain. Once the same broker order is authoritatively terminal-unfilled
        and the canonical bracket authority proves zero broker exposure for the same
        symbol, keeping the manager-global latch would block unrelated future entries
        indefinitely. Broker I/O occurs outside the OrderManager lock; the lock is
        used only for the final identity-checked state transition so a newer blocker
        cannot be cleared by an older reconciliation result.
        """
        if str(blocker.get("block_reason") or "").strip().lower() != (
            "entry_reconciliation_pending"
        ):
            return blocker
        details = blocker.get("details")
        if not isinstance(details, Mapping):
            return blocker
        order_id = str(details.get("order_id") or "").strip()
        symbol = str(details.get("symbol") or "").strip()
        if not order_id or not symbol:
            return blocker

        authority = getattr(self, "_bracket_manager", None)
        order_status = getattr(authority, "_broker_entry_order_status", None)
        broker_quantity = getattr(authority, "_broker_position_quantity", None)
        if not callable(order_status) or not callable(broker_quantity):
            return blocker

        try:
            status_payload, status_known = order_status(order_id)
        except Exception:
            return blocker
        if not status_known or not isinstance(status_payload, Mapping):
            return blocker
        status = str(status_payload.get("status") or "").strip().upper()
        if status not in {"CANCELLED", "CANCELED", "REJECTED", "EXPIRED"}:
            return blocker

        try:
            quantity = broker_quantity(symbol)
        except Exception:
            return blocker
        if quantity is None:
            return blocker
        try:
            if int(quantity) != 0:
                return blocker
        except (TypeError, ValueError):
            return blocker

        def _clear_if_current() -> Mapping[str, Any] | None:
            current = getattr(self, "_entry_lifecycle_blocker", None)
            if current is not blocker:
                return current if isinstance(current, Mapping) else None
            self._entry_lifecycle_blocker = None
            if getattr(self, "_last_order_decision", None) is blocker:
                self._last_order_decision = {}
            return None

        lock = getattr(self, "_lock", None)
        if lock is None:
            remaining = _clear_if_current()
        else:
            try:
                with lock:
                    remaining = _clear_if_current()
            except Exception:
                return blocker

        if remaining is None:
            logger = getattr(self, "_logger", None)
            log = getattr(logger, "info", None)
            if callable(log):
                log(
                    "ENTRY_RECONCILIATION_RESOLVED_FLAT "
                    "order_id=%s symbol=%s status=%s",
                    order_id,
                    symbol,
                    status,
                    extra={
                        "event": "ENTRY_RECONCILIATION_RESOLVED_FLAT",
                        "order_id": order_id,
                        "symbol": symbol,
                        "order_status": status,
                    },
                )
        return remaining

    def _recover_delayed_entry_from_orders(self, orders: object) -> str | None:
        """Apply fresh Kite evidence to the exact saved intent, never re-submit it."""
        ledger = self._entry_submission_ledger
        with self._lock:
            pending = ledger.get("pending")
            if (
                self._entry_submission_ledger_corrupt
                or not isinstance(pending, Mapping)
                or pending.get("client_order_id") == self._entry_submission_active_tag
            ):
                return None
        now = time.time()
        evidence = pending_entry_order_evidence(pending, orders, now=now)
        if evidence is None or not isinstance(orders, (list, tuple)):
            return None
        row, filled = evidence
        oid = str(row["order_id"])
        symbol = str(pending["symbol"])
        product = str(pending["product"])
        bracket_manager = self._bracket_manager
        local = self._positions.get_position(symbol)
        managed_bracket = bool(
            bracket_manager is not None and bracket_manager.is_symbol_managed(symbol)
        )
        if (
            not managed_bracket
            and not bool(getattr(local, "quantity", 0))
            and not self._positions.get_pending_orders(symbol)
            and pending_entry_is_settled(
                self._broker, pending, list(orders), row, filled, now=now
            )
        ):
            with self._lock:
                if ledger.get("pending") is pending:
                    try:
                        ledger.delete("pending")
                    except OSError:
                        self._logger.critical("ENTRY_SUBMISSION_HOLD_CLEAR_FAILED")
                    else:
                        blocker = getattr(self, "_entry_lifecycle_blocker", None)
                        if isinstance(blocker, Mapping):
                            detail = blocker.get("details")
                            if (
                                isinstance(detail, Mapping)
                                and detail.get("order_id") == oid
                            ):
                                self._entry_lifecycle_blocker = None
                        self._logger.info("DELAYED_ENTRY_SETTLED order_id=%s", oid)
            return None
        if not filled or bracket_manager is None:
            return None

        average = _positive_float(row.get("average_price"))
        try:
            broker_quantity: int = decode_position_snapshot(
                self._broker.get_positions()
            ).quantity_for(symbol, product=product)
        except Exception:  # broker state unverified
            return None
        side = str(pending["side"])
        if average is None or broker_quantity != (filled if side == "BUY" else -filled):
            return None

        with self._lock:
            if ledger.get("pending") is not pending:
                return None
            if managed_bracket and bracket_manager.get_bracket(oid) is None:
                # Never attach a second bracket over the existing orphan/stop.
                return None
            if (
                getattr(local, "quantity", 0)
                and getattr(local, "order_id", None) != oid
            ):
                return None
            order = self._orders.get(oid)
            if order is None:
                template = pending.get("order_template")
                if not isinstance(template, Mapping):
                    return None  # older write-ahead holds lack original stop geometry
                if any(
                    other is not row
                    and _core.normalize_symbol(
                        str(other.get("symbol") or other.get("tradingsymbol") or "")
                    )
                    == symbol
                    and other.get("status")
                    not in {"COMPLETE", "CANCELLED", "REJECTED", "EXPIRED"}
                    for other in orders
                ):
                    return None
                try:
                    order = self._order_from_dict(
                        {
                            **template,
                            "order_id": oid,
                            "filled_quantity": 0,
                            "applied_filled_quantity": 0,
                            "status": _core.OrderStatus.PENDING.value,
                        }
                    )
                except ValueError:
                    return None
                if (
                    order.symbol != symbol
                    or order.product != product
                    or order.side != side
                    or order.quantity != pending["quantity"]
                    or order.intent != "ENTRY"
                    or not order.stop_loss
                    or not order.take_profit
                ):
                    return None
                if row.get("order_type") != order.order_type.value.upper() or (
                    order.order_type == _core.OrderType.LIMIT
                    and (
                        (_positive_float(row.get("price")) or 0.0) <= 0
                        or abs(float(row["price"]) - order.price) > 0.011
                    )
                ):
                    return None
                order.trade_provenance["entry_open_reprice_restored"] = True
                order.exchange_order_id = row.get("exchange_order_id")
                self._positions.add_pending_order(
                    order_id=oid,
                    symbol=symbol,
                    side=side,
                    qty=order.quantity,
                    price=order.price,
                    order_type=order.order_type,
                    intent=order.intent,
                    bracket_id=order.bracket_id,
                    signal_id=order.signal_id,
                )
                self._register_order(order)
                self._logger.info("DELAYED_ENTRY_REATTACHED order_id=%s", oid)
            if (
                order.symbol != symbol
                or order.product != product
                or order.side != side
                or order.quantity != pending["quantity"]
                or order.intent != "ENTRY"
            ):
                return None

        update = dict(row)
        if row.get("status") == "OPEN" and 0 < filled < order.quantity:
            update["status"] = _core.OrderStatus.PARTIALLY_FILLED.name
        self._apply_broker_order_update(update)
        self.save_orders()  # persist managed remainder-cancel/protection state
        return oid

    def _pending_entry_submission_blocker(
        self,
        *,
        reconcile: bool,
    ) -> Mapping[str, Any] | None:
        ledger = getattr(self, "_entry_submission_ledger", None)
        if getattr(self, "_entry_submission_ledger_corrupt", False):
            return {"block_reason": "uncertain_entry_ledger_unreadable"}
        if ledger is None or not ledger.snapshot():
            return None
        with self._lock:
            if not ledger.snapshot():
                return None
            pending = ledger.get("pending")
            if not isinstance(pending, Mapping):
                return {"block_reason": "uncertain_entry_ledger_unreadable"}
            now = time.time()
            last_read = getattr(self, "_entry_submission_last_evidence_at", 0.0)
            probe = reconcile and now - last_read >= 30
            probe = probe and (
                pending.get("client_order_id") != self._entry_submission_active_tag
            )
            if probe:
                self._entry_submission_last_evidence_at = now
        if probe and pending_entry_is_terminal_unfilled(self, pending, now=now):
            with self._lock:
                if ledger.get("pending") is pending:
                    try:
                        ledger.delete("pending")
                    except OSError:
                        self._logger.critical("ENTRY_SUBMISSION_HOLD_CLEAR_FAILED")
                    else:
                        return None
        return {"block_reason": "uncertain_entry_reconciliation_required"}

    def read_entry_diagnostics(self) -> dict[str, Any]:
        """Report local gate evidence without broker I/O, refresh, or latch reset."""
        latch = RuntimeOrderManager._pending_entry_submission_blocker(
            self, reconcile=False
        ) or _current_entry_blocker(self)
        reason = None
        if isinstance(latch, Mapping):
            reason = latch.get("block_reason") or "entry_reconciliation_pending"
        provider = getattr(self, "_unresolved_exit_provider", None)
        checker = getattr(provider, "current_entry_blocker", None)
        if not reason and callable(checker):
            try:
                blocker = checker()
                if isinstance(blocker, Mapping):
                    reason = blocker.get("block_reason") or blocker.get("reason")
                elif blocker:
                    reason = str(blocker)
            except Exception:
                reason = "entry_precheck_unverified"
        return {
            "precheck": reason,
            "precheck_available": callable(checker) or bool(reason),
            # is_kill_switch_active() can auto-reset; this reports the stored latch.
            "kill_switch_latched": self._kill_switch_engaged_at is not None,
        }

    def current_entry_blocker(self) -> Mapping[str, Any] | None:
        pending = self._pending_entry_submission_blocker(reconcile=True)
        if pending is not None:
            return pending
        blocker = _current_entry_blocker(self)
        if not isinstance(blocker, Mapping):
            return None
        return self._release_resolved_entry_reconciliation_blocker(blocker)

    def _blocked(
        self,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        return block_result(
            self,
            _core,
            _core.OrderManager.place_order,
            method_name,
            args,
            kwargs,
        )

    def _apply_entry_margin_gate(
        self, plan: _core.TradePlan, price: float
    ) -> tuple[_core.TradePlan | None, _core.TradePlanSubmitResult | None]:
        effective, rejection = super()._apply_entry_margin_gate(plan, price)
        if effective is None or rejection is not None:
            return effective, rejection
        if effective.intent not in {"ENTRY", "SCALE_IN", "REVERSAL"}:
            return effective, rejection
        plan = _enrich_trade_plan_exit_provenance(effective, final_entry_price=price)
        provenance = getattr(plan, "trade_provenance", {}) or {}
        tp1_armed = provenance.get("tp1_status") == "armed"
        logger = getattr(self, "_logger", None)
        log_info = getattr(logger, "info", None)
        if callable(log_info):
            log_info(
                "TP1_PLAN_%s symbol=%s qty=%s lot_size=%s tp1_price=%s tp1_qty=%s reason=%s",
                "ARMED" if tp1_armed else "SKIPPED",
                getattr(plan, "symbol", ""),
                getattr(plan, "quantity", 0),
                getattr(plan, "resolved_lot_size", 0),
                provenance.get("tp1_price"),
                provenance.get("tp1_qty"),
                provenance.get("tp1_skip_reason"),
                extra={
                    "event": "TP1_PLAN_ARMED" if tp1_armed else "TP1_PLAN_SKIPPED",
                    "symbol": getattr(plan, "symbol", ""),
                    "quantity": getattr(plan, "quantity", 0),
                    "resolved_lot_size": getattr(plan, "resolved_lot_size", 0),
                    "tp1_price": provenance.get("tp1_price"),
                    "tp1_qty": provenance.get("tp1_qty"),
                    "reason": provenance.get("tp1_skip_reason"),
                },
            )
        return plan, None

    def submit_trade_plan_result(self, plan: Any) -> Any:
        _enrich_trade_plan_exit_provenance(plan, finalize_tp1=False)
        blocked = self._blocked("submit_trade_plan_result", (plan,), {})
        if blocked is not NO_BLOCK:
            return blocked
        return _submit_with_setup_price_guard(self, plan)

    def submit_trade_plan(self, *args: Any, **kwargs: Any) -> Any:
        blocked = self._blocked("submit_trade_plan", args, kwargs)
        if blocked is not NO_BLOCK:
            return blocked
        return super().submit_trade_plan(*args, **kwargs)

    def place_managed_order_result(self, *args: Any, **kwargs: Any) -> Any:
        blocked = self._blocked("place_managed_order_result", args, kwargs)
        if blocked is not NO_BLOCK:
            return blocked
        previous = getattr(self, "_managed_strategy_name", None)
        self._managed_strategy_name = str(kwargs.get("strategy_name") or "runner")
        try:
            return super().place_managed_order_result(*args, **kwargs)
        finally:
            if previous is None:
                self.__dict__.pop("_managed_strategy_name", None)
            else:
                self._managed_strategy_name = previous

    def place_managed_order(self, *args: Any, **kwargs: Any) -> Any:
        blocked = self._blocked("place_managed_order", args, kwargs)
        if blocked is not NO_BLOCK:
            return blocked
        return super().place_managed_order(*args, **kwargs)

    def place_order(self, *args: Any, **kwargs: Any) -> Any:
        values = _bind_place_order(args, kwargs)
        if values is None:
            effective_args = args
            effective_kwargs = _normalise_protective_intent_kwargs(kwargs)
        else:
            effective_args = ()
            effective_kwargs = _normalise_protective_intent_kwargs(values)
        if effective_kwargs != (values if values is not None else dict(kwargs)):
            logger = getattr(self, "_logger", None)
            log = getattr(logger, "info", None)
            if callable(log):
                with suppress(Exception):
                    log(
                        "PROTECTIVE_ORDER_INTENT_NORMALISED symbol=%s tag=%s intent=%s",
                        effective_kwargs.get("symbol"),
                        effective_kwargs.get("tag"),
                        effective_kwargs.get("intent"),
                        extra={
                            "event": "PROTECTIVE_ORDER_INTENT_NORMALISED",
                            "symbol": effective_kwargs.get("symbol"),
                            "tag": effective_kwargs.get("tag"),
                            "intent": effective_kwargs.get("intent"),
                        },
                    )
        return _place_order_with_prebroker_reservation_cleanup(
            self,
            self._place_order_native,
            *effective_args,
            **effective_kwargs,
        )

    def _place_order_native(self, *args: Any, **kwargs: Any) -> Any:
        effective_kwargs = dict(kwargs)
        managed_strategy = getattr(self, "_managed_strategy_name", None)
        current_strategy = (
            str(effective_kwargs.get("strategy_name") or "").strip().lower()
        )
        if managed_strategy and current_strategy in {"", "manual"}:
            effective_kwargs["strategy_name"] = managed_strategy
        blocked = self._blocked("place_order", args, effective_kwargs)
        if blocked is not NO_BLOCK:
            return blocked
        effective_kwargs = _cost_adjust_entry_target(self, effective_kwargs)
        cleaned_kwargs, identity = _strip_exit_identity_kwargs(effective_kwargs)
        if identity:
            self._last_exit_identity_kwargs = dict(identity)
        # Keep setup freshness exact and call-scoped. Core still receives the
        # unchanged order kwargs; the structural stop guard can recover the
        # strategy setup only while this specific signal is under risk review.
        original_submission = getattr(self, "_entry_submission_active_tag", None)
        try:
            with order_setup_context(cleaned_kwargs.get("signal_id")):
                result = super().place_order(*args, **cleaned_kwargs)
        finally:
            if (
                original_submission is None
                and self._entry_submission_owner_thread == threading.get_ident()
            ):
                with self._lock:
                    self._entry_submission_active_tag = None
                    self._entry_submission_owner_thread = None
        # A non-empty native placement result is positive broker evidence that the
        # order endpoint accepted a real runtime request.  This is telemetry only:
        # it never arms trading and never substitutes for readiness/risk gates.
        if result:
            self.order_endpoint_verified = True
            self.broker_order_endpoint_verified = True
        return result

    def _sync_filled_exit_bracket(
        self,
        order: Any,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Ask the canonical bracket owner to converge a confirmed reducing fill."""

        if order is None:
            return
        status = getattr(order, "status", None)
        status_name = str(getattr(status, "name", status) or "").strip().upper()
        intent = str(getattr(order, "intent", "") or "").strip().upper()
        if status_name != "FILLED" or intent not in {"EXIT", "REDUCE"}:
            return
        bracket_manager = getattr(self, "_bracket_manager", None)
        reconcile = getattr(bracket_manager, "reconcile_filled_exit_order", None)
        if not callable(reconcile):
            return
        try:
            reconcile(order, dict(payload or {}))
        except Exception as exc:  # noqa: BLE001 - fill is already broker truth
            logger = getattr(self, "_logger", None)
            log = getattr(logger, "error", None)
            if callable(log):
                log(
                    "EXIT_BRACKET_TERMINAL_RECONCILE_FAILED order_id=%s symbol=%s error=%s",
                    getattr(order, "order_id", ""),
                    getattr(order, "symbol", ""),
                    exc,
                    extra={
                        "event": "EXIT_BRACKET_TERMINAL_RECONCILE_FAILED",
                        "order_id": getattr(order, "order_id", ""),
                        "symbol": getattr(order, "symbol", ""),
                        "error_type": type(exc).__name__,
                    },
                )

    def _apply_broker_order_update(self, order_update: dict[str, Any]) -> Any:
        updated = super()._apply_broker_order_update(order_update)
        if updated is not None:
            effective_update = dict(order_update)
            if self._parse_status(order_update.get("status")) != updated.status:
                effective_update["status"] = updated.status.name
            try:
                _finalize_partial_entry(self, updated, effective_update)
            except Exception as exc:
                logger = getattr(self, "_logger", None)
                log = getattr(logger, "error", None)
                if callable(log):
                    log(
                        "ENTRY_PARTIAL_FILL_RECONCILE_FAILED order_id=%s error=%s",
                        getattr(updated, "order_id", ""),
                        exc,
                        extra={
                            "event": "ENTRY_PARTIAL_FILL_RECONCILE_FAILED",
                            "order_id": getattr(updated, "order_id", ""),
                            "error_type": type(exc).__name__,
                        },
                    )
            _maybe_reprice_open_entry(self, updated, effective_update)
            self._sync_filled_exit_bracket(updated, effective_update)
        return updated

    def _update_from_response(
        self,
        order: Any,
        payload: dict[str, Any],
    ) -> Any:
        if self._is_stale_broker_order_update(order, payload):
            return order
        updated = super()._update_from_response(order, payload)
        effective_update = dict(payload)
        if self._parse_status(payload.get("status")) != updated.status:
            effective_update["status"] = updated.status.name
        try:
            _finalize_partial_entry(self, updated, effective_update)
        except Exception as exc:
            logger = getattr(self, "_logger", None)
            log = getattr(logger, "error", None)
            if callable(log):
                log(
                    "ENTRY_PARTIAL_FILL_RECONCILE_FAILED order_id=%s error=%s",
                    getattr(order, "order_id", ""),
                    exc,
                    extra={
                        "event": "ENTRY_PARTIAL_FILL_RECONCILE_FAILED",
                        "order_id": getattr(order, "order_id", ""),
                        "error_type": type(exc).__name__,
                    },
                )
        if updated is not None:
            _maybe_reprice_open_entry(self, updated, effective_update)
        self._sync_filled_exit_bracket(updated, effective_update)
        return updated


__all__ = [
    "RuntimeOrderManager",
    "_normalise_protective_intent_kwargs",
    "_place_order_with_prebroker_reservation_cleanup",
    "_cost_adjust_entry_target",
    "_maybe_reprice_open_entry",
    "_enrich_trade_plan_exit_provenance",
    "_strip_exit_identity_kwargs",
    "_submit_core_with_exit_provenance",
]
