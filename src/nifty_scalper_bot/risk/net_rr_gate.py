"""Purpose: Evaluate final option-entry reward/risk after transaction costs.

Responsibilities:
- NetRRResult reports net and gross reward/risk with execution friction.
- Final gate distinguishes BUY-option applicability from invalid economics.
- Reject nonfinite prices, costs and protective loss estimates.
- Reuse cost_model for fees instead of separate approximations.
- Bound cumulative target repair from the original distance geometry.

Boundaries: This pure risk check does not submit, resize or reconcile broker orders.
Safety: Infeasible or uncertain net expectancy fails the final entry gate.
"""

from __future__ import annotations

import math
import os
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Mapping

from nifty_scalper_bot.risk.cost_model import (
    cost_half_spread_for_buy_entry,
    estimate_protective_stop_limit_loss,
    estimate_round_trip_cost,
    evaluate_net_reward_risk,
    minimum_net_reward_risk,
)


@dataclass(slots=True, frozen=True)
class NetRRResult:
    allowed: bool
    net_rr: float
    minimum: float
    gross_reward: float
    gross_risk: float
    net_reward: float
    net_risk: float
    target_cost: float
    stop_cost: float
    half_spread: float
    stop_limit_net_risk: float | None = None


def _positive(value: Any) -> float | None:
    with suppress(TypeError, ValueError):
        parsed = float(value)
        if math.isfinite(parsed) and parsed > 0.0:
            return parsed
    return None


def _quantity(signal: Any) -> int:
    for name in ("quantity", "qty", "order_quantity"):
        with suppress(TypeError, ValueError):
            value = int(float(getattr(signal, name, 0) or 0))
            if value > 0:
                return value
    return 0


def _metadata(signal: Any) -> Mapping[str, Any]:
    value = getattr(signal, "metadata", {})
    return value if isinstance(value, Mapping) else {}


def _price(signal: Any, *names: str) -> float | None:
    metadata = _metadata(signal)
    for name in names:
        value = getattr(signal, name, None)
        if value is None:
            value = metadata.get(name)
        parsed = _positive(value)
        if parsed is not None:
            return parsed
    return None


def estimate_half_spread(signal: Any, entry: float) -> float:
    """Return per-unit half-spread using the final gate's quote fallback rules."""

    metadata = _metadata(signal)
    bid = _positive(metadata.get("bid") or metadata.get("best_bid"))
    ask = _positive(metadata.get("ask") or metadata.get("best_ask"))
    if bid is not None and ask is not None and ask >= bid:
        return (ask - bid) / 2.0
    absolute = _positive(
        metadata.get("half_spread") or metadata.get("half_spread_points")
    )
    if absolute is not None:
        return absolute
    spread_pct = _positive(metadata.get("spread_pct"))
    if spread_pct is not None:
        return entry * spread_pct / 200.0
    with suppress(TypeError, ValueError):
        fallback_pct = float(os.getenv("COST_FALLBACK_HALF_SPREAD_PCT", "0.25") or 0.25)
        if math.isfinite(fallback_pct):
            return entry * max(0.0, fallback_pct) / 100.0
    return entry * 0.0025


def _cost_model_half_spread(signal: Any, entry: float, half_spread: float) -> float:
    """Avoid charging an entry crossing already embedded in executable ask."""
    metadata = _metadata(signal)
    ask = _positive(metadata.get("ask") or metadata.get("best_ask"))
    return float(
        cost_half_spread_for_buy_entry(
            entry_price=entry, ask_price=ask, observed_half_spread=half_spread
        )
    )


def _minimum_net_rr() -> float:
    """Compatibility wrapper for the canonical cost-model threshold owner."""

    return minimum_net_reward_risk()


def _max_target_uplift_r() -> float:
    """Return the maximum extra gross-R permitted to repair transaction costs."""
    raw = os.getenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.75")
    try:
        parsed = float(raw or 0.75)
    except (TypeError, ValueError):
        return 0.75
    if not math.isfinite(parsed):
        return 0.75
    return max(0.0, parsed)


def _max_target_uplift_pct() -> float:
    """Return the maximum repair uplift as percent of entry premium."""
    raw = os.getenv("MAX_NET_RR_TARGET_UPLIFT_PCT", "2.5")
    try:
        parsed = float(raw or 2.5)
    except (TypeError, ValueError):
        return 2.5
    if not math.isfinite(parsed):
        return 2.5
    return max(0.0, parsed)


def is_buy_option_entry(signal: Any) -> bool:
    """Identify the long-option economics domain; callers exclude reducing intent."""
    symbol = str(getattr(signal, "symbol", "") or "").strip().upper()
    side = str(
        getattr(signal, "action", "")
        or getattr(signal, "transaction_type", "")
        or getattr(signal, "side", "")
    ).strip().upper()
    return symbol.endswith(("CE", "PE")) and side == "BUY"


def evaluate_final_net_rr(signal: Any) -> NetRRResult | None:
    """Return net RR, or None for non-applicable or invalid economics."""
    if not is_buy_option_entry(signal):
        return None

    entry = _price(
        signal,
        "entry_price",
        "price",
        "limit_price",
        "reference_price",
        "premium_risk_reference_price",
        "current_price",
    )
    stop = _price(signal, "stop_loss", "sl", "stop_price")
    target = _price(signal, "take_profit", "target", "target_price")
    quantity = _quantity(signal)
    if entry is None or stop is None or target is None or quantity <= 0:
        return None
    if not (stop < entry < target):
        return None

    half_spread = estimate_half_spread(signal, entry)
    cost_half_spread = _cost_model_half_spread(signal, entry, half_spread)
    economics = evaluate_net_reward_risk(
        entry_price=entry,
        stop_price=stop,
        target_price=target,
        quantity=quantity,
        half_spread=cost_half_spread,
    )
    stop_limit_risk = estimate_protective_stop_limit_loss(
        entry_price=entry,
        stop_price=stop,
        quantity=quantity,
        half_spread=cost_half_spread,
    )
    if not (
        all(
            math.isfinite(value)
            for value in (
                half_spread,
                economics.net_rr,
                economics.minimum,
                economics.gross_reward,
                economics.gross_risk,
                economics.net_reward,
                economics.net_risk,
                economics.target_cost.total,
                economics.stop_cost.total,
                stop_limit_risk,
            )
        )
        and economics.net_risk > 0.0
        and stop_limit_risk > 0.0
        and economics.target_cost.total >= 0.0
        and economics.stop_cost.total >= 0.0
    ):
        return None
    return NetRRResult(
        allowed=economics.allowed,
        net_rr=economics.net_rr,
        minimum=economics.minimum,
        gross_reward=economics.gross_reward,
        gross_risk=economics.gross_risk,
        net_reward=economics.net_reward,
        net_risk=economics.net_risk,
        target_cost=economics.target_cost.total,
        stop_cost=economics.stop_cost.total,
        half_spread=half_spread,
        stop_limit_net_risk=stop_limit_risk,
    )


def minimum_target_for_net_rr(
    signal: Any,
    *,
    tick_size: float = 0.05,
    uplift_origin: tuple[float, float, float] | None = None,
) -> float | None:
    """Return the smallest bounded BUY-option target satisfying final net RR.

    The final gate remains authoritative. This helper only compensates
    transaction-cost erosion of an already valid distance-based strategy target.
    The repair is bounded independently in risk units and as a percentage of
    entry premium, so tight stops can absorb fixed one-lot costs without allowing
    an unbounded or unrealistic target expansion. For a previously repaired
    distance bracket, uplift_origin is (original entry, stop distance, target).
    Translate that target to the current entry without replenishing either cap.
    If the configured net RR cannot be reached inside both caps, return None.
    """
    current = evaluate_final_net_rr(signal)
    if current is None:
        return None
    target = _price(signal, "take_profit", "target", "target_price")
    entry = _price(
        signal,
        "entry_price",
        "price",
        "limit_price",
        "reference_price",
        "premium_risk_reference_price",
        "current_price",
    )
    stop = _price(signal, "stop_loss", "sl", "stop_price")
    quantity = _quantity(signal)
    if target is None or entry is None or stop is None or quantity <= 0:
        return None
    if current.allowed:
        return float(target)

    risk_points = entry - stop
    if risk_points <= 0.0 or target <= entry:
        return None
    base_target = target
    cap_entry = entry
    cap_risk = risk_points
    if uplift_origin is not None:
        origin_entry, origin_risk, origin_target = uplift_origin
        if not (
            all(math.isfinite(v) for v in uplift_origin)
            and 0.0 < origin_risk < origin_entry < origin_target
        ):
            return None
        base_target = entry + (origin_target - origin_entry)
        if target < base_target - 1e-9:
            return None
        # Repricing or a tightened stop must not replenish the allowance.
        cap_entry = min(entry, origin_entry)
        cap_risk = min(risk_points, origin_risk)
    cap_rr_target = base_target + cap_risk * _max_target_uplift_r()
    cap_pct_target = base_target + cap_entry * _max_target_uplift_pct() / 100.0
    cap_target = min(cap_rr_target, cap_pct_target)
    tick = float(tick_size) if math.isfinite(float(tick_size)) and tick_size > 0 else 0.05
    max_tick_target = math.floor((cap_target + 1e-12) / tick) * tick
    if max_tick_target <= target:
        return None

    half_spread = estimate_half_spread(signal, entry)
    cost_half_spread = _cost_model_half_spread(signal, entry, half_spread)
    stop_cost = estimate_round_trip_cost(
        entry_price=entry,
        exit_price=stop,
        quantity=quantity,
        half_spread=cost_half_spread,
    ).total
    net_risk = (entry - stop) * quantity + stop_cost
    minimum = _minimum_net_rr()
    if net_risk <= 0.0:
        return None

    def _net_rr_at(candidate: float) -> float:
        target_cost = estimate_round_trip_cost(
            entry_price=entry,
            exit_price=candidate,
            quantity=quantity,
            half_spread=cost_half_spread,
        ).total
        net_reward = (candidate - entry) * quantity - target_cost
        return net_reward / net_risk if net_reward > 0.0 else 0.0

    if _net_rr_at(max_tick_target) + 1e-12 < minimum:
        return None

    low = float(target)
    high = float(max_tick_target)
    for _ in range(60):
        midpoint = (low + high) / 2.0
        if _net_rr_at(midpoint) >= minimum:
            high = midpoint
        else:
            low = midpoint

    candidate = math.ceil((high - 1e-12) / tick) * tick
    candidate = round(candidate, 2)
    if candidate > max_tick_target + 1e-9:
        return None
    if _net_rr_at(candidate) + 1e-12 < minimum:
        return None
    return candidate


def minimum_risk_distance_for_net_rr(
    *,
    entry_price: float,
    gross_rr: float,
    quantity: int,
    half_spread: float,
    tick_size: float = 0.05,
    maximum_distance: float | None = None,
) -> float | None:
    """Return the smallest stop distance whose target clears the final net-RR gate.

    Both target and stop outcomes use :func:`estimate_round_trip_cost`, so the
    geometry floor and final entry gate cannot drift onto different economics.
    ``None`` means no viable long-option distance exists inside the supplied cap.
    """

    try:
        entry = float(entry_price)
        rr = float(gross_rr)
        qty = int(quantity)
        spread = max(0.0, float(half_spread))
        tick = float(tick_size)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in (entry, rr, spread, tick)):
        return None
    if entry <= tick or rr <= 0.0 or qty <= 0 or tick <= 0.0:
        return None

    maximum = entry - tick
    if maximum_distance is not None:
        try:
            configured_maximum = float(maximum_distance)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(configured_maximum):
            return None
        maximum = min(maximum, configured_maximum)
    maximum = math.floor((maximum + 1e-12) / tick) * tick
    if maximum < tick:
        return None

    minimum = _minimum_net_rr()

    def _net_rr_at(distance: float) -> float:
        stop = entry - distance
        target = entry + distance * rr
        if stop <= 0.0 or target <= entry:
            return 0.0
        target_cost = estimate_round_trip_cost(
            entry_price=entry,
            exit_price=target,
            quantity=qty,
            half_spread=spread,
        ).total
        stop_cost = estimate_round_trip_cost(
            entry_price=entry,
            exit_price=stop,
            quantity=qty,
            half_spread=spread,
        ).total
        net_reward = distance * rr * qty - target_cost
        net_risk = distance * qty + stop_cost
        return net_reward / net_risk if net_reward > 0.0 and net_risk > 0.0 else 0.0

    if _net_rr_at(maximum) + 1e-12 < minimum:
        return None

    low = 0.0
    high = maximum
    for _ in range(60):
        midpoint = (low + high) / 2.0
        if _net_rr_at(midpoint) >= minimum:
            high = midpoint
        else:
            low = midpoint

    candidate = math.ceil((high - 1e-12) / tick) * tick
    candidate = min(candidate, maximum)
    if _net_rr_at(candidate) + 1e-12 < minimum:
        return None
    return round(candidate, 10)


__all__ = [
    "NetRRResult",
    "estimate_half_spread",
    "evaluate_final_net_rr",
    "is_buy_option_entry",
    "minimum_risk_distance_for_net_rr",
    "minimum_target_for_net_rr",
]
