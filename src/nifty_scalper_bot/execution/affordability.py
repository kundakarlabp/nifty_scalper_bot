"""Purpose: Evaluate whether one chosen NIFTY option lot is affordable.

Responsibilities:
- evaluate_minimum_lot_affordability combines cash, lot, margin and stop risk;
  materialized plans reserve the protected BUY limit, not just the ask;
  verified absolute stops remain fixed when the protected entry changes.
- MinimumLotAffordability reports determinate/blocked state and reasons,
  distinguishing the configured margin factor from the effective cash factor.
- Reuse shared cost and margin estimators, not duplicate heuristics.

Boundaries: Does not select strikes, approve signals or place orders.
Safety: Final risk, margin and broker preflight still govern submission.
"""

from __future__ import annotations

import math
from contextlib import suppress
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from nifty_scalper_bot.execution.margin_engine import estimate_fallback_cash_required
from nifty_scalper_bot.risk.cost_model import (
    cost_half_spread_for_buy_entry,
    estimate_protective_stop_limit_loss,
    estimate_round_trip_cost,
)


@dataclass(frozen=True, slots=True)
class MinimumLotAffordability:
    symbol: str
    affordable: bool
    determinate: bool
    reason: str
    available: float | None
    required: float | None
    executable_capacity: float | None
    entry_price: float | None
    lot_size: int | None
    margin_factor: float
    margin_buffer: float
    balance_source: str
    per_trade_risk_budget: float | None = None
    remaining_daily_risk_budget: float | None = None
    effective_one_lot_risk_budget: float | None = None
    max_stop_distance_one_lot: float | None = None
    minimum_viable_risk_distance: float | None = None
    one_lot_minimum_risk: float | None = None
    cash_affordable: bool | None = None
    risk_floor_affordable: bool | None = None
    plan_stop_distance: float | None = None
    plan_cost_inclusive_risk: float | None = None
    plan_risk_affordable: bool | None = None
    plan_stop_limit_cost_inclusive_risk: float | None = None
    capacity_blocker: str | None = None
    max_daily_loss: float | None = None
    current_day_loss: float | None = None
    completed_trade_costs_today: float | None = None
    day_loss_source: str | None = None
    cash_shortfall: float | None = None
    plan_risk_shortfall: float | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        # Keep margin_factor for compatibility (configured factor). Expose
        # the applied factor using the very same cash estimator as readiness.
        payload["effective_margin_factor"] = estimate_fallback_cash_required(
            symbol=self.symbol,
            side="BUY",
            price=1.0,
            quantity=1,
            margin_factor=self.margin_factor,
        )
        return payload


def _field(source: Mapping[str, Any] | object | None, *names: str) -> Any:
    if source is None:
        return None
    for name in names:
        if isinstance(source, Mapping):
            value = source.get(name)
        else:
            value = getattr(source, name, None)
        if value not in (None, ""):
            return value
    return None


def _finite_float(value: Any, *, minimum: float | None = None) -> float | None:
    with suppress(TypeError, ValueError):
        parsed = float(value)
        if math.isfinite(parsed) and (minimum is None or parsed >= minimum):
            return parsed
    return None


def _available_balance(
    data_hub: Any | None, fallback_balance: Any | None
) -> tuple[float | None, str]:
    getter = getattr(data_hub, "get_available_balance", None)
    if callable(getter):
        try:
            try:
                raw = getter(force=False)
            except TypeError:
                raw = getter()
        except Exception:
            raw = None
        parsed = _finite_float(raw, minimum=0.0)
        if parsed is not None:
            return parsed, "data_hub"
    parsed_fallback = _finite_float(fallback_balance, minimum=0.0)
    if parsed_fallback is not None:
        return parsed_fallback, "broker_balance_snapshot"
    return None, "unavailable"


def _risk_budget_snapshot(
    order_manager: Any | None,
    lot_size: int,
    *,
    available_balance: float | None = None,
    refresh_risk: bool = False,
    risk_snapshot: Any | None = None,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    str | None,
]:
    """Return risk-budget telemetry without making a readiness decision.

    MarginEngine and RiskManager own final position sizing and stop-risk
    enforcement.  Readiness exposes the same configured budgets only for
    diagnostics so a transaction-cost model cannot become a second sizing
    authority before the actual strategy stop is materialized.
    """
    manager = getattr(order_manager, "_risk_manager", None)
    if manager is None or lot_size <= 0:
        return None, None, None, None, None, None, None, None

    balance = _finite_float(available_balance, minimum=0.0)
    if balance is None or balance <= 0.0:
        balance = _finite_float(getattr(manager, "account_balance", None), minimum=0.0)
    settings = getattr(manager, "settings", None)
    risk_pct = _finite_float(getattr(settings, "per_trade_risk_pct", None), minimum=0.0)
    per_trade = (
        balance * risk_pct / 100.0
        if balance is not None and balance > 0.0 and risk_pct is not None
        else None
    )

    remaining = None
    max_day_loss = None
    current_day_loss = None
    completed_trade_costs = _finite_float(
        getattr(manager, "_completed_trade_costs_today", None), minimum=0.0
    )
    day_loss_source = "risk_switches"

    # The final order gate refreshes realised P&L before checking daily risk.
    # Refresh only for a materialised stop/entry, not periodic cash readiness.
    # Otherwise a recent losing trade can leave selection with yesterday's
    # (or pre-fill) allowance while the final gate correctly rejects it.
    authoritative = risk_snapshot
    reader = getattr(manager, "snapshot", None)
    if refresh_risk and authoritative is None and callable(reader):
        try:
            authoritative = reader()
        except Exception:
            authoritative = None
        if authoritative is None:
            authoritative = object()  # fail closed; no stale switch fallback
    if refresh_risk and authoritative is not None:
        max_day_loss = _finite_float(
            getattr(authoritative, "max_day_loss", None), minimum=0.0
        )
        current_day_loss = _finite_float(
            getattr(authoritative, "day_loss", None), minimum=0.0
        )
        if max_day_loss is None or current_day_loss is None:
            day_loss_source = "risk_snapshot_unavailable"
        else:
            day_loss_source = "risk_snapshot"
            if max_day_loss > 0.0:
                remaining = max(max_day_loss - current_day_loss, 0.0)
    switches = getattr(manager, "_switches", None)
    if day_loss_source == "risk_switches" and switches is not None:
        max_day_loss = _finite_float(
            getattr(switches, "max_day_loss", None), minimum=0.0
        )
        if max_day_loss is not None and max_day_loss > 0.0:
            reader = getattr(switches, "day_loss", None)
            if callable(reader):
                try:
                    current = max(float(reader() or 0.0), 0.0)
                    current_day_loss = current
                    remaining = max(max_day_loss - current, 0.0)
                except Exception:
                    remaining = 0.0
            else:
                remaining = 0.0

    budgets = [value for value in (per_trade, remaining) if value is not None]
    effective = (
        None
        if day_loss_source == "risk_snapshot_unavailable"
        else min(budgets) if budgets else None
    )
    max_stop_distance = (
        effective / float(lot_size) if effective is not None and lot_size > 0 else None
    )
    return (
        per_trade,
        remaining,
        effective,
        max_stop_distance,
        max_day_loss,
        current_day_loss,
        completed_trade_costs,
        day_loss_source,
    )


def evaluate_minimum_lot_affordability(
    *,
    symbol: str,
    quote: Mapping[str, Any] | object | None,
    order_manager: Any | None,
    data_hub: Any | None = None,
    fallback_balance: Any | None = None,
    plan_entry_price: Any | None = None,
    plan_stop_loss: Any | None = None,
    plan_stop_is_absolute: bool = False,
    risk_snapshot: Any | None = None,
) -> MinimumLotAffordability:
    """Evaluate whether one supplied BUY option lot is cash executable.

    Readiness mirrors the MarginEngine long-option cash-capacity path: the BUY
    premium debit is ask × lot size for readiness; materialized plans reserve
    the protected BUY limit × lot size. The configured margin buffer retains
    one explicit cash reserve. The margin-factor setting remains observable for
    legacy non-option fallback paths but is not stacked onto a fully paid option
    BUY. Risk-budget fields remain diagnostic unless the caller supplies the
    materialized entry and stop, except where even a one-tick stop on one
    option lot exceeds the known daily budget. In particular,
    ``candidate_min_risk_distance`` is a transaction-cost/net-R:R modelling
    quantity, not an actual strategy stop, so it must never veto a contract.
    A verified absolute stop is reserved at its unchanged price; a distance
    stop retains its original risk distance. The final materialized stop is
    still enforced by MarginEngine and RiskManager before broker submission.
    """

    normalized_symbol = str(symbol or "").strip()
    raw_factor = _finite_float(
        getattr(order_manager, "_margin_factor", None), minimum=0.0
    )
    margin_factor = max(raw_factor or 1.0, 1.0)
    raw_buffer = _finite_float(
        getattr(order_manager, "_margin_buffer", None), minimum=0.0
    )
    # MarginEngine compares available * buffer against required. Values above
    # 1 would create synthetic buying power, so readiness clamps conservatively.
    margin_buffer = min(raw_buffer if raw_buffer and raw_buffer > 0 else 1.0, 1.0)

    ask = _finite_float(_field(quote, "ask", "best_ask"), minimum=0.0)
    if ask is None or ask <= 0:
        return MinimumLotAffordability(
            normalized_symbol,
            False,
            False,
            "executable_quote_unavailable",
            None,
            None,
            None,
            None,
            None,
            margin_factor,
            margin_buffer,
            "unresolved",
        )

    resolver = getattr(order_manager, "resolve_lot_size", None)
    lot_size = 0
    if callable(resolver):
        with suppress(Exception):
            lot_size = int(resolver(normalized_symbol) or 0)
    if lot_size <= 0:
        return MinimumLotAffordability(
            normalized_symbol,
            False,
            False,
            "lot_size_unresolved",
            None,
            None,
            None,
            ask,
            None,
            margin_factor,
            margin_buffer,
            "unresolved",
        )

    available, balance_source = _available_balance(data_hub, fallback_balance)
    if available is None:
        return MinimumLotAffordability(
            normalized_symbol,
            False,
            False,
            "available_balance_unavailable",
            None,
            None,
            None,
            ask,
            lot_size,
            margin_factor,
            margin_buffer,
            balance_source,
        )

    plan_requested = plan_entry_price is not None or plan_stop_loss is not None
    # Match OrderManager._protected_limit_price for NIFTY option BUY orders.
    # Readiness remains ask-based until a strategy plan exists.
    protected_entry = round(round((ask + 0.05) / 0.05) * 0.05, 2)
    required = estimate_fallback_cash_required(
        symbol=normalized_symbol,
        side="BUY",
        price=protected_entry if plan_requested else ask,
        quantity=lot_size,
        margin_factor=margin_factor,
    )
    executable_capacity = available * margin_buffer
    cash_affordable = bool(required > 0 and executable_capacity >= required)
    (
        per_trade_risk_budget,
        remaining_daily_risk_budget,
        effective_one_lot_risk_budget,
        max_stop_distance_one_lot,
        max_daily_loss,
        current_day_loss,
        completed_trade_costs_today,
        day_loss_source,
    ) = _risk_budget_snapshot(
        order_manager,
        lot_size,
        available_balance=available,
        refresh_risk=plan_requested,
        risk_snapshot=risk_snapshot,
    )

    # Keep the historical floor fields for observability/API compatibility, but
    # do not let them decide readiness.  This floor answers a different question:
    # how wide a stop would need to be if gross target R were held fixed after
    # transaction costs.  It is not the strategy's actual stop-risk exposure.
    minimum_viable_risk_distance = _finite_float(
        _field(
            quote,
            "candidate_min_risk_distance",
            "minimum_viable_risk_distance",
        ),
        minimum=0.0,
    )
    one_lot_minimum_risk = (
        minimum_viable_risk_distance * float(lot_size)
        if minimum_viable_risk_distance is not None
        else None
    )
    # Unlike the transaction-cost R:R model above, this is an impossibility
    # proof: no valid NFO option stop can be smaller than one price tick.
    # Final live admission still checks the actual stop plus estimated costs.
    tick_size = _finite_float(_field(quote, "tick_size"), minimum=0.0) or 0.05
    one_tick_stop_unaffordable = bool(
        normalized_symbol.upper().startswith("NFO:")
        and effective_one_lot_risk_budget is not None
        and effective_one_lot_risk_budget + 1e-9 < tick_size * lot_size
    )
    risk_floor_affordable: bool | None = None
    if one_lot_minimum_risk is not None and effective_one_lot_risk_budget is not None:
        risk_floor_affordable = bool(
            one_lot_minimum_risk <= effective_one_lot_risk_budget + 1e-9
        )

    plan_entry = _finite_float(plan_entry_price, minimum=0.0)
    plan_stop = _finite_float(plan_stop_loss, minimum=0.0)
    plan_stop_distance: float | None = None
    plan_cost_inclusive_risk: float | None = None
    plan_risk_affordable: bool | None = None
    plan_stop_limit_cost_inclusive_risk: float | None = None
    protected_stop: float | None = None
    if plan_entry is not None and plan_stop is not None and plan_entry > plan_stop:
        if plan_stop_is_absolute:
            if 0.0 < plan_stop < protected_entry:
                protected_stop = plan_stop
                plan_stop_distance = protected_entry - protected_stop
        else:
            plan_stop_distance = plan_entry - plan_stop
            protected_stop = max(0.0, protected_entry - plan_stop_distance)
    # Match the bracket anchor mode used by final order submission. Never
    # translate an absolute technical invalidation to manufacture affordability.
    if protected_stop is not None and plan_stop_distance is not None:
        bid = _finite_float(_field(quote, "bid", "best_bid"), minimum=0.0)
        observed_half_spread = (
            max(0.0, (ask - bid) / 2.0) if bid is not None and ask >= bid else 0.0
        )
        # The protected entry is already at the executable ask. The canonical
        # final gate therefore reserves only the future SELL crossing.
        cost_model_half_spread = cost_half_spread_for_buy_entry(
            entry_price=protected_entry,
            ask_price=ask,
            observed_half_spread=observed_half_spread,
        )
        stop_cost = estimate_round_trip_cost(
            entry_price=protected_entry,
            exit_price=protected_stop,
            quantity=lot_size,
            half_spread=cost_model_half_spread,
        ).total
        plan_cost_inclusive_risk = plan_stop_distance * lot_size + stop_cost
        if protected_stop > 0.0:
            plan_stop_limit_cost_inclusive_risk = estimate_protective_stop_limit_loss(
                entry_price=protected_entry,
                stop_price=protected_stop,
                quantity=lot_size,
                half_spread=cost_model_half_spread,
            )
        if (
            effective_one_lot_risk_budget is not None
            and plan_stop_limit_cost_inclusive_risk is not None
        ):
            plan_risk_affordable = bool(
                max(plan_cost_inclusive_risk, plan_stop_limit_cost_inclusive_risk)
                <= effective_one_lot_risk_budget + 1e-9
            )

    if not cash_affordable:
        affordable = False
        reason = "minimum_lot_unaffordable"
        capacity_blocker = "cash"
    elif plan_requested and plan_stop_distance is None:
        affordable = False
        reason = "materialized_stop_invalid"
        capacity_blocker = "risk"
    elif plan_requested and plan_risk_affordable is not True:
        affordable = False
        reason = (
            "minimum_lot_risk_unaffordable"
            if plan_risk_affordable is False
            else "risk_budget_unavailable"
        )
        capacity_blocker = "risk"
    elif one_tick_stop_unaffordable:
        affordable = False
        reason = "minimum_lot_one_tick_risk_unaffordable"
        capacity_blocker = "risk"
    else:
        affordable = True
        reason = "affordable"
        capacity_blocker = None

    # Quantify why a genuine one-lot option is infeasible, without changing
    # the stop, contract-selection policy, risk ceiling or broker admission.
    # A missing authoritative budget remains unknown, never a zero shortfall.
    cash_shortfall = max(0.0, required - executable_capacity)
    plan_risk_shortfall = (
        max(
            0.0,
            max(plan_cost_inclusive_risk, plan_stop_limit_cost_inclusive_risk)
            - effective_one_lot_risk_budget,
        )
        if plan_cost_inclusive_risk is not None
        and plan_stop_limit_cost_inclusive_risk is not None
        and effective_one_lot_risk_budget is not None
        else None
    )

    return MinimumLotAffordability(
        normalized_symbol,
        affordable,
        True,
        reason,
        available,
        required,
        executable_capacity,
        protected_entry if plan_requested else ask,
        lot_size,
        margin_factor,
        margin_buffer,
        balance_source,
        per_trade_risk_budget=per_trade_risk_budget,
        remaining_daily_risk_budget=remaining_daily_risk_budget,
        effective_one_lot_risk_budget=effective_one_lot_risk_budget,
        max_stop_distance_one_lot=max_stop_distance_one_lot,
        minimum_viable_risk_distance=minimum_viable_risk_distance,
        one_lot_minimum_risk=one_lot_minimum_risk,
        cash_affordable=cash_affordable,
        risk_floor_affordable=risk_floor_affordable,
        plan_stop_distance=plan_stop_distance,
        plan_cost_inclusive_risk=plan_cost_inclusive_risk,
        plan_risk_affordable=plan_risk_affordable,
        plan_stop_limit_cost_inclusive_risk=plan_stop_limit_cost_inclusive_risk,
        capacity_blocker=capacity_blocker,
        max_daily_loss=max_daily_loss,
        current_day_loss=current_day_loss,
        completed_trade_costs_today=completed_trade_costs_today,
        day_loss_source=day_loss_source,
        cash_shortfall=cash_shortfall,
        plan_risk_shortfall=plan_risk_shortfall,
    )


__all__ = [
    "MinimumLotAffordability",
    "evaluate_minimum_lot_affordability",
]
