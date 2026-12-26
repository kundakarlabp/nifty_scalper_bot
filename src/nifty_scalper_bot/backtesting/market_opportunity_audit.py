"""Market-first completed-bar opportunity benchmark and historical trace matching.

Responsibilities: Detect market structures before seeing bot events and
reconcile observed traces and component replay by direction, family and time.
Keep unreplayed families and unrelated temporal component evidence distinct.
Ownership: Offline research benchmark, not a production strategy or gate.
Safety: Never infer missing decisions or option fills. Underlying markouts
are not trade P&L or live admission rules.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from statistics import fmean
from typing import Any

from nifty_scalper_bot.backtesting.breeze_bar_research import ResearchBar

MINUTE = timedelta(minutes=1)
HORIZON = 15
MATCH_WINDOW = timedelta(minutes=5)
FAMILY_STRATEGY = {
    "opening_breakout": "ORBPro",
    "trend_pullback": "VWAPPro",
    "range_reversal": "RangeVWAPReclaim",
    "liquidity_sweep": "SMC",
}


@dataclass(frozen=True, slots=True)
class MarketOpportunity:
    """One causal direction episode, with simultaneous market structures."""

    opportunity_id: str
    decision_at: datetime
    side: str
    families: tuple[str, ...]
    underlying_close: float
    atr: float
    spot_agrees: bool | None
    market_source: str = "futures"


def _continuous(bars: Sequence[ResearchBar]) -> bool:
    return all(bar.available_at - bar.start == MINUTE for bar in bars) and all(
        right.start == left.available_at for left, right in zip(bars, bars[1:])
    )


def discover_market_opportunities(
    futures: Sequence[ResearchBar],
    spot: Sequence[ResearchBar],
    *,
    market_source: str = "futures",
) -> tuple[MarketOpportunity, ...]:
    """Fixed benchmark heuristics; never consult bot decisions or forward returns."""
    if market_source not in {"futures", "spot"}:
        raise ValueError("invalid_market_source")
    if not futures or not _continuous(futures[:1]):
        return ()
    if any(b.start.date() != futures[0].start.date() for b in futures):
        raise ValueError("one_session_required")
    if any(a.start >= b.start for a, b in zip(futures, futures[1:])):
        raise ValueError("nonchronological_futures")
    if any(b.start.date() != futures[0].start.date() for b in spot):
        raise ValueError("one_session_required")
    spot_map = {b.start: b for b in spot}
    if len(spot_map) != len(spot):
        raise ValueError("duplicate_spot_bar")
    opening = futures[:15]
    if len(opening) != 15 or not _continuous(opening):
        return ()
    # Opening VWAP cannot be silently rebuilt from a truncated intraday slice.
    if (futures[0].start.hour, futures[0].start.minute) != (9, 15):
        return ()
    or_high, or_low = max(b.high for b in opening), min(b.low for b in opening)
    cumulative_pv = 0.0
    cumulative_volume = 0
    vwaps: list[float | None] = []
    out: list[MarketOpportunity] = []
    last_seen: dict[str, datetime] = {}
    for i, bar in enumerate(futures):
        # A missing minute invalidates cumulative session VWAP and opening
        # reference for subsequent decisions; never bridge the missing input.
        if not _continuous(futures[i - 1 : i + 1] if i else futures[:1]):
            break
        cumulative_pv += (bar.high + bar.low + bar.close) / 3 * bar.volume
        cumulative_volume += bar.volume
        vwap = (
            cumulative_pv / cumulative_volume
            if cumulative_volume and market_source == "futures"
            else None
        )
        vwaps.append(vwap)
        if i < 15:
            continue
        past = futures[max(0, i - 20) : i]
        previous = past[-1]
        atr = fmean(
            max(b.high - b.low, abs(b.high - a.close), abs(b.low - a.close))
            for a, b in zip(past[-15:], past[-14:])
        )
        if atr <= 0:
            continue
        drift = previous.close - past[0].close
        total_path = sum(abs(b.close - a.close) for a, b in zip(past, past[1:]))
        efficiency = abs(drift) / total_path if total_path else 0.0
        upper = max(b.high for b in past)
        lower = min(b.low for b in past)
        recent_upper = max(b.high for b in past[-10:])
        recent_lower = min(b.low for b in past[-10:])
        old_vwap = vwaps[i - 5]
        for side, sign in (("CE", 1), ("PE", -1)):
            families: list[str] = []
            boundary = or_high if sign == 1 else or_low
            if (
                sign * (previous.close - boundary) <= 0
                and sign * (bar.close - boundary) >= 0.1 * atr
            ):
                families.append("opening_breakout")
            if market_source == "spot" and len(past) == 20 and efficiency >= 0.4:
                level = (
                    max(b.high for b in past[-5:])
                    if sign == 1
                    else min(b.low for b in past[-5:])
                )
                if sign * drift >= 2 * atr and sign * (bar.close - level) >= 0.1 * atr:
                    families.append("directional_continuation")
            if vwap is not None and old_vwap is not None:
                touches = any(
                    (
                        b.low <= vwap + 0.4 * atr
                        if sign == 1
                        else b.high >= vwap - 0.4 * atr
                    )
                    for b in past[-3:]
                )
                if (
                    efficiency >= 0.4
                    and sign * drift >= atr
                    and sign * (vwap - old_vwap) > 0
                    and touches
                    and sign * (bar.close - vwap) > 0
                    and sign * (bar.close - previous.close) >= 0.2 * atr
                    and sign
                    * (bar.close - (previous.high if sign == 1 else previous.low))
                    > 0
                ):
                    families.append("trend_pullback")
            if len(past) == 20 and efficiency <= 0.25 and upper - lower >= 2 * atr:
                edge = lower if sign == 1 else upper
                extreme = bar.low if sign == 1 else bar.high
                if (
                    sign * (extreme - edge) <= 0.4 * atr
                    and sign * (bar.close - edge) >= 0.5 * atr
                    and sign * (bar.close - bar.open) > 0
                ):
                    families.append("range_reversal")
            sweep_edge = recent_lower if sign == 1 else recent_upper
            extreme = bar.low if sign == 1 else bar.high
            if (
                sign * (extreme - sweep_edge) <= -0.1 * atr
                and sign * (bar.close - sweep_edge) >= 0.2 * atr
                and sign * (bar.close - bar.open) >= 0.3 * atr
            ):
                families.append("liquidity_sweep")
            if not families or (
                side in last_seen and bar.available_at - last_seen[side] < MATCH_WINDOW
            ):
                continue
            a, b = spot_map.get(previous.start), spot_map.get(bar.start)
            agrees = (
                sign * (b.close - a.close) > 0
                if a is not None and b is not None and _continuous((a, b))
                else None
            )
            out.append(
                MarketOpportunity(
                    f"{market_source}:{bar.available_at.isoformat()}:{side}",
                    bar.available_at,
                    side,
                    tuple(families),
                    bar.close,
                    atr,
                    agrees,
                    market_source,
                )
            )
            last_seen[side] = bar.available_at
    return tuple(out)


def underlying_markout(
    opportunity: MarketOpportunity, futures: Sequence[ResearchBar]
) -> dict[str, Any]:
    """Separate future-only label; first-barrier ties remain indeterminate."""
    path = [b for b in futures if b.start >= opportunity.decision_at][:HORIZON]
    if (
        len(path) != HORIZON
        or path[0].start != opportunity.decision_at
        or not _continuous(path)
    ):
        return {"status": "missing_forward_path"}
    sign = 1 if opportunity.side == "CE" else -1
    entry = path[0].open
    atr = opportunity.atr
    favorable = [sign * ((b.high if sign == 1 else b.low) - entry) for b in path]
    adverse = [-sign * ((b.low if sign == 1 else b.high) - entry) for b in path]
    barrier = "neither"
    for good, bad in zip(favorable, adverse):
        if good >= 1.5 * atr or bad >= atr:
            barrier = (
                "ambiguous_same_bar"
                if good >= 1.5 * atr and bad >= atr
                else "target_first" if good >= 1.5 * atr else "stop_first"
            )
            break
    return {
        "status": "underlying_only_not_trade_pnl",
        "entry_proxy": entry,
        "mfe_atr": max(0.0, max(favorable)) / atr,
        "mae_atr": max(0.0, max(adverse)) / atr,
        "terminal_atr": sign * (path[-1].close - entry) / atr,
        "first_barrier": barrier,
    }


def _component_stage(rows: Sequence[Mapping[str, Any]]) -> str:
    stages = {row["stage"] for row in rows}
    for stage, status in (
        ("modeled_fill", "modeled_fill"),
        ("blocked", "component_block_observed"),
        ("modeled_entry_intent", "modeled_entry_intent_observed"),
        ("component_signal", "component_signal"),
        ("no_signal", "evaluated_without_signal"),
        ("existing_modeled_position", "existing_modeled_position_observed"),
    ):
        if stage in stages:
            return status
    return "no_component_evaluation_observed"


def reconcile_component_observations(
    opportunity: MarketOpportunity,
    rows: Sequence[Mapping[str, Any]],
    *,
    available_strategies: Sequence[str],
) -> dict[str, Any]:
    """Associate matching families; time proximity is not setup identity."""
    nearby = []
    for row in rows:
        observed_at = datetime.fromisoformat(str(row["decision_at"]))
        if observed_at.tzinfo is None:
            raise ValueError("component_observation_timezone_required")
        if (
            row["side"] == opportunity.side
            and opportunity.decision_at
            <= observed_at
            < opportunity.decision_at + MATCH_WINDOW
        ):
            nearby.append(row)
    family_statuses: dict[str, str] = {}
    expected = {
        FAMILY_STRATEGY[family]
        for family in opportunity.families
        if family in FAMILY_STRATEGY and FAMILY_STRATEGY[family] in available_strategies
    }
    for family in opportunity.families:
        strategy = FAMILY_STRATEGY.get(family)
        family_statuses[family] = (
            _component_stage([row for row in nearby if row["strategy"] == strategy])
            if strategy in expected
            else "component_family_not_replayed"
        )
    compatible = [row for row in nearby if row["strategy"] in expected]
    contextual = [row for row in nearby if row["strategy"] not in expected]
    return {
        "component_status": (
            _component_stage(compatible)
            if expected
            else "component_family_not_replayed"
        ),
        "component_family_statuses": family_statuses,
        "component_observations": compatible,
        "component_context_observations": contextual,
        "component_context_status": _component_stage(contextual),
        "component_match_scope": "family_side_time_not_exact_setup_identity",
    }


def reconcile_market_opportunities(
    opportunities: Sequence[MarketOpportunity],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assign visible traces once; absence or incompatible identity is unknown."""
    traces: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        identity = str(row.get("trace_id") or row.get("signal_id") or "")
        if identity:
            traces.setdefault(identity, []).append(row)
    matches: dict[str, list[Mapping[str, Any]]] = {}
    contextual: dict[str, list[Mapping[str, Any]]] = {}
    unmatched: list[dict[str, Any]] = []
    for identity, events in traces.items():
        stamps = [datetime.fromisoformat(str(e["event_at"])) for e in events]
        if any(stamp.tzinfo is None for stamp in stamps):
            raise ValueError("trace_timezone_required")
        start = min(stamps)
        strategies = {str(e["strategy"]) for e in events if e.get("strategy")}
        sides = {str(e["side"]) for e in events if e.get("side") in ("CE", "PE")}
        # BUY is not an underlying direction. Contract suffix is explicit
        # and can corroborate the option side in execution-only event rows.
        sides.update(
            str(e["symbol"])[-2:]
            for e in events
            if str(e.get("symbol", "")).endswith(("CE", "PE"))
        )
        nearby = [
            o
            for o in opportunities
            if len(sides) == 1
            and o.side in sides
            and "manual" not in {s.lower() for s in strategies}
            and o.decision_at <= start <= o.decision_at + MATCH_WINDOW
        ]
        compatible = [
            o
            for o in nearby
            if len(strategies) == 1
            and strategies.intersection(
                FAMILY_STRATEGY[f] for f in o.families if f in FAMILY_STRATEGY
            )
        ]
        if not compatible and nearby:
            chosen = max(nearby, key=lambda o: o.decision_at)
            contextual.setdefault(chosen.opportunity_id, []).extend(events)
            continue
        if not compatible:
            unmatched.append(
                {
                    "trace_id": identity,
                    "first_observed_at": start.isoformat(),
                    "strategies": sorted(strategies),
                    "sides": sorted(sides),
                    "events": sorted({str(e["event_name"]) for e in events}),
                }
            )
            continue
        chosen = max(compatible, key=lambda o: o.decision_at)
        matches.setdefault(chosen.opportunity_id, []).extend(events)

    output: list[dict[str, Any]] = []
    for o in opportunities:
        events = matches.get(o.opportunity_id, [])
        names = {str(e["event_name"]) for e in events}
        contextual_events = contextual.get(o.opportunity_id, [])
        contextual_names = {str(e["event_name"]) for e in contextual_events}
        if "entry.filled" in names:
            stage = "recorded_fill"
        elif names.intersection({"order.submit_attempt", "order.acknowledged"}):
            stage = "recorded_submission_no_fill_evidence"
        elif "candidate.approved" in names:
            stage = "recorded_approval_no_submission_evidence"
        elif "candidate.blocked" in names:
            stage = "recorded_block"
        else:
            stage = "no_matching_trace_observed"
        output.append(
            {
                **asdict(o),
                "decision_at": o.decision_at.isoformat(),
                "trace_status": stage,
                "reasons": sorted(
                    {str(e["reason_code"]) for e in events if e.get("reason_code")}
                ),
                "recorded_events": sorted(names),
                "temporal_context_events": sorted(contextual_names),
                "temporal_context_reasons": sorted(
                    {
                        str(e["reason_code"])
                        for e in contextual_events
                        if e.get("reason_code")
                    }
                ),
                "temporal_context_trace_ids": sorted(
                    {
                        str(e.get("trace_id") or e.get("signal_id"))
                        for e in contextual_events
                    }
                ),
                "observed_builds": sorted(
                    {
                        str(e["build_sha"])
                        for e in (*events, *contextual_events)
                        if e.get("build_sha")
                    }
                ),
                "trace_ids": sorted(
                    {str(e.get("trace_id") or e.get("signal_id")) for e in events}
                ),
            }
        )
    return {
        "opportunities": output,
        "trace_counts": dict(Counter(row["trace_status"] for row in output)),
        "temporal_context_count": sum(
            bool(r["temporal_context_trace_ids"]) for r in output
        ),
        "unmatched_traces": unmatched,
        "trace_absence_proves_no_signal": False,
    }
