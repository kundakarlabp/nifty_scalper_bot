"""Round-trip transaction cost model for NSE option buy trades (Zerodha).

Rates current as of June 2026 (post Budget 2026-27, effective 1 Apr 2026):
- Brokerage: flat Rs 20 per executed order (buy + sell = Rs 40 round trip)
- STT: 0.15% of premium, sell side only
- NSE exchange transaction charge: 0.03553% of premium, both sides
- SEBI charges: Rs 10 per crore (0.0001%), both sides
- GST: 18% on (brokerage + exchange txn charge + SEBI charges)
- Stamp duty: 0.003% of premium, buy side only

Responsibility: Own transaction-fee, executable-entry spread accounting and
protective stop-limit loss estimates.
Safety: A stop-limit reserve assumes execution at the limit; it is not a
maximum-loss guarantee.

All rates are env-overridable so future Budget changes need no code edit:
COST_BROKERAGE_PER_ORDER, COST_STT_SELL_PCT, COST_EXCH_TXN_PCT,
COST_SEBI_PCT, COST_GST_PCT, COST_STAMP_BUY_PCT, MIN_EDGE_MULTIPLE.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from nifty_scalper_bot.config.env_utils import parse_float_env
from nifty_scalper_bot.utils.pricing import canonical_stop_limit_prices


@dataclass(slots=True)
class CostBreakdown:
    """Args: cost components in rupees. Returns: breakdown object. Raises: none."""

    brokerage: float
    stt: float
    exchange_txn: float
    sebi: float
    gst: float
    stamp_duty: float
    half_spread_slippage: float
    total: float
    cost_per_unit: float  # total cost expressed in option-premium points per unit


@dataclass(slots=True, frozen=True)
class NetRewardRiskBreakdown:
    """Cost-adjusted reward/risk across both target and stop outcomes."""

    allowed: bool
    net_rr: float
    minimum: float
    gross_reward: float
    gross_risk: float
    net_reward: float
    net_risk: float
    target_cost: CostBreakdown
    stop_cost: CostBreakdown


def _rate(name: str, default: float) -> float:
    return parse_float_env(os.getenv(name), default)


def minimum_net_reward_risk() -> float:
    """Return the single finite, non-negative net-R:R threshold."""

    raw = os.getenv(
        "MIN_NET_REWARD_RISK",
        os.getenv("RISK_MIN_RISK_REWARD_RATIO", "1.5"),
    )
    try:
        parsed = float(raw or 1.5)
    except (TypeError, ValueError):
        return 1.5
    return max(0.0, parsed) if math.isfinite(parsed) else 1.5


def cost_half_spread_for_buy_entry(
    *, entry_price: float, ask_price: float | None, observed_half_spread: float
) -> float:
    """Convert observed half-spread to the round-trip model's per-side input.

    At an executable BUY ask or higher, the entry crossing is already in the
    premium. Reserve only the future exit crossing. Without that evidence,
    retain the full two-sided spread reserve.
    """
    spread = max(0.0, float(observed_half_spread))
    if (
        ask_price is not None
        and math.isfinite(ask_price)
        and ask_price > 0.0
        and entry_price + 1e-9 >= ask_price
    ):
        return spread / 2.0
    return spread


def estimate_order_cost(*, turnover: float, side: str) -> float:
    """Return canonical fees for one executed option order."""

    value = max(0.0, float(turnover))
    normalized_side = str(side).strip().upper()
    brokerage = _rate("COST_BROKERAGE_PER_ORDER", 20.0)
    exchange_txn = value * _rate("COST_EXCH_TXN_PCT", 0.0003553)
    sebi = value * _rate("COST_SEBI_PCT", 0.000001)
    gst = (brokerage + exchange_txn + sebi) * _rate("COST_GST_PCT", 0.18)
    stt = (
        value * _rate("COST_STT_SELL_PCT", 0.0015) if normalized_side == "SELL" else 0.0
    )
    stamp = (
        value * _rate("COST_STAMP_BUY_PCT", 0.00003)
        if normalized_side == "BUY"
        else 0.0
    )
    return brokerage + stt + exchange_txn + sebi + gst + stamp


def estimate_round_trip_cost(
    *,
    entry_price: float,
    exit_price: float,
    quantity: int,
    half_spread: float = 0.0,
    executed_orders: int = 2,
) -> CostBreakdown:
    """Args: entry/exit premium per unit, total quantity, half-spread per unit.
    Returns: full round-trip cost breakdown in rupees. Raises: none.

    quantity is total units (lots * lot_size). half_spread models the
    bid/ask cost paid once on each side when crossing the spread.
    """
    qty = max(1, int(quantity))
    buy_value = max(0.0, float(entry_price)) * qty
    sell_value = max(0.0, float(exit_price)) * qty

    brokerage = max(2, int(executed_orders)) * _rate("COST_BROKERAGE_PER_ORDER", 20.0)
    stt = sell_value * _rate("COST_STT_SELL_PCT", 0.0015)
    exchange_txn = (buy_value + sell_value) * _rate("COST_EXCH_TXN_PCT", 0.0003553)
    sebi = (buy_value + sell_value) * _rate("COST_SEBI_PCT", 0.000001)
    gst = (brokerage + exchange_txn + sebi) * _rate("COST_GST_PCT", 0.18)
    stamp_duty = buy_value * _rate("COST_STAMP_BUY_PCT", 0.00003)
    slippage = 2.0 * max(0.0, float(half_spread)) * qty

    total = brokerage + stt + exchange_txn + sebi + gst + stamp_duty + slippage
    return CostBreakdown(
        brokerage=brokerage,
        stt=stt,
        exchange_txn=exchange_txn,
        sebi=sebi,
        gst=gst,
        stamp_duty=stamp_duty,
        half_spread_slippage=slippage,
        total=total,
        cost_per_unit=total / qty,
    )


def estimate_protective_stop_limit_loss(
    *,
    entry_price: float,
    stop_price: float,
    quantity: int,
    half_spread: float = 0.0,
) -> float:
    """Reserve loss at the configured SELL stop limit, not just its trigger.

    This is conditional on execution at the limit; gaps and a missed fill
    may lose more. The estimate never changes the protective order itself.
    """
    _, limit = canonical_stop_limit_prices(stop_price, "SELL")
    exit_price = min(float(stop_price), limit)
    return float(
        (float(entry_price) - exit_price) * quantity
        + estimate_round_trip_cost(
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            half_spread=half_spread,
        ).total
    )


def passes_cost_edge_gate(
    *,
    entry_price: float,
    target_price: float,
    quantity: int,
    half_spread: float = 0.0,
) -> tuple[bool, float, CostBreakdown]:
    """Args: entry, target premium, quantity, half-spread per unit.
    Returns: (allowed, edge_multiple, breakdown). Raises: none.

    Allowed when expected gross profit at target covers the round-trip
    cost by at least MIN_EDGE_MULTIPLE (default 2.0). Costs are estimated
    conservatively at the target exit (highest premium => highest charges).
    """
    qty = max(1, int(quantity))
    breakdown = estimate_round_trip_cost(
        entry_price=entry_price,
        exit_price=target_price,
        quantity=qty,
        half_spread=half_spread,
    )
    gross_profit = max(0.0, (float(target_price) - float(entry_price))) * qty
    min_multiple = _rate("MIN_EDGE_MULTIPLE", 2.0)
    edge_multiple = (gross_profit / breakdown.total) if breakdown.total > 0 else 0.0
    return edge_multiple >= min_multiple, edge_multiple, breakdown


def evaluate_net_reward_risk(
    *,
    entry_price: float,
    stop_price: float,
    target_price: float,
    quantity: int,
    half_spread: float = 0.0,
) -> NetRewardRiskBreakdown:
    """Evaluate long-option target reward against stop risk after both costs."""

    entry = float(entry_price)
    stop = float(stop_price)
    target = float(target_price)
    qty = max(1, int(quantity))
    target_cost = estimate_round_trip_cost(
        entry_price=entry,
        exit_price=target,
        quantity=qty,
        half_spread=half_spread,
    )
    stop_cost = estimate_round_trip_cost(
        entry_price=entry,
        exit_price=stop,
        quantity=qty,
        half_spread=half_spread,
    )
    gross_reward = max(0.0, target - entry) * qty
    gross_risk = max(0.0, entry - stop) * qty
    net_reward = gross_reward - target_cost.total
    net_risk = gross_risk + stop_cost.total
    net_rr = net_reward / net_risk if net_reward > 0.0 and net_risk > 0.0 else 0.0
    minimum = minimum_net_reward_risk()
    return NetRewardRiskBreakdown(
        allowed=net_rr >= minimum,
        net_rr=net_rr,
        minimum=minimum,
        gross_reward=gross_reward,
        gross_risk=gross_risk,
        net_reward=net_reward,
        net_risk=net_risk,
        target_cost=target_cost,
        stop_cost=stop_cost,
    )
