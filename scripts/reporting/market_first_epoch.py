"""Purpose: Independent market benchmarks from original epoch snapshots and WS ticks.

Responsibilities: Discover setups from finalized history and dense receive-time
futures bars; label only freshly observable setups with same-phase full-lot
option quotes, and provide bounded market-to-journal comparison evidence.
Fixed one-step OTM quote pairs preserve the same opportunity clock and scope.
Research sweep-only delayed entries share the original endpoint and contract
phase; withheld quotes and cost/affordability failures remain explicit.
Ownership: Offline research; the existing market benchmark owns detection rules.
Captured lots use the shared exact broker CSV catalog parser.
Safety: Late snapshots never justify earlier entries; no live trading, order
simulation, claimed fills or strategy promotion.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

from scripts.reporting.rejected_setup_forward_markout import (
    observed_markout,
    recorded_catalog_positive_int,
)

from nifty_scalper_bot.backtesting.breeze_bar_research import ResearchBar
from nifty_scalper_bot.backtesting.market_opportunity_audit import (
    FAMILY_STRATEGY,
    discover_market_opportunities,
    underlying_markout,
)
from nifty_scalper_bot.infra.market_research_report import (
    _cost_model,
    _quote_path_dense,
)
from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost
from nifty_scalper_bot.utils.symbols import normalize_symbol

IST = ZoneInfo("Asia/Kolkata")
MAX_DISCOVERY_DELAY = 60
HORIZON_SECONDS = 300
SWEEP_DELAY_SECONDS = (30, 60, 120)
ASSUMED_CASH = 15000.0
FAMILY_NAMES = tuple(FAMILY_STRATEGY)


def completed_history(
    snapshot: Mapping[str, Any], symbol: str, at: float
) -> list[ResearchBar]:
    """Read only valid, same-session minute bars known at snapshot availability."""
    instant = datetime.fromtimestamp(at, IST)
    history = snapshot.get("history")
    if not isinstance(history, Mapping):
        return []
    bars: dict[datetime, ResearchBar] = {}
    conflicts: set[datetime] = set()
    for key, rows in history.items():
        if normalize_symbol(str(key)) != symbol or not isinstance(rows, list):
            continue
        for raw in rows:
            if not isinstance(raw, Mapping):
                continue
            if (
                raw.get("provisional")
                or raw.get("is_provisional")
                or raw.get("is_complete") is False
            ):
                continue
            try:
                stamp = datetime.fromisoformat(str(raw["timestamp"]))
                if stamp.tzinfo is None:
                    continue
                stamp = stamp.astimezone(IST)
                end = stamp + timedelta(minutes=1)
                values = [
                    raw[name] for name in ("open", "high", "low", "close", "volume")
                ]
                if any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in values
                ):
                    continue
                op, hi, lo, cl, vol = values
                if (
                    stamp.date() != instant.date()
                    or not time(9, 15) <= stamp.time() < time(15, 30)
                    or stamp.second
                    or stamp.microsecond
                    or end > instant
                    or min(op, hi, lo, cl) <= 0
                    or hi < max(op, cl)
                    or lo > min(op, cl)
                    or vol < 0
                    or not float(vol).is_integer()
                ):
                    continue
                bar = ResearchBar(stamp, end, op, hi, lo, cl, int(vol), None, 1)
            except (ValueError, TypeError, KeyError, OverflowError):
                continue
            if stamp in bars and bars[stamp] != bar:
                conflicts.add(stamp)
            bars[stamp] = bar
    return [bars[stamp] for stamp in sorted(bars.keys() - conflicts)]


def continuous_opening_minutes(bars: Sequence[ResearchBar]) -> int:
    if not bars or bars[0].start.time() != time(9, 15):
        return 0
    for i, (left, right) in enumerate(zip(bars, bars[1:]), 1):
        if left.available_at != right.start:
            return i
    return len(bars)


def captured_lots(
    snapshot: Mapping[str, Any], tokens: Mapping[str, int]
) -> dict[str, int]:
    """Require unique, exact-token option lot from captured NIFTY catalog."""
    lots: dict[str, int] = {}
    conflicts: set[str] = set()
    for row in snapshot.get("instruments") or []:
        if not isinstance(row, Mapping):
            continue
        symbol = normalize_symbol(f"{row.get('exchange')}:{row.get('tradingsymbol')}")
        lot = recorded_catalog_positive_int(row.get("lot_size"))
        if (
            symbol not in tokens
            or recorded_catalog_positive_int(row.get("instrument_token"))
            != tokens[symbol]
            or str(row.get("name") or "").upper() != "NIFTY"
            or str(row.get("instrument_type") or "").upper() != symbol[-2:]
            or lot is None
            or lot >= 10000
        ):
            continue
        if symbol in lots and lots[symbol] != lot:
            conflicts.add(symbol)
        lots[symbol] = lot
    return {symbol: lot for symbol, lot in lots.items() if symbol not in conflicts}


def captured_otm_neighbors(
    snapshot: Mapping[str, Any], tokens: Mapping[str, int], lots: Mapping[str, int]
) -> dict[str, str]:
    """Predeclare one 50-point OTM neighbor from unique exact catalog identity."""
    identities: dict[str, tuple[date, int, str, int]] = {}
    conflicts: set[str] = set()
    for raw in snapshot.get("instruments") or []:
        if not isinstance(raw, Mapping):
            continue
        symbol = normalize_symbol(f"{raw.get('exchange')}:{raw.get('tradingsymbol')}")
        if symbol not in lots or recorded_catalog_positive_int(
            raw.get("instrument_token")
        ) != tokens.get(symbol):
            continue
        try:
            expiry = date.fromisoformat(str(raw["expiry"]))
            strike = Decimal(str(raw["strike"]))
            if not strike.is_finite() or strike <= 0 or strike % 1:
                continue
            identity = (expiry, int(strike), symbol[-2:], lots[symbol])
        except (ValueError, TypeError, KeyError, InvalidOperation):
            continue
        if symbol in identities and identities[symbol] != identity:
            conflicts.add(symbol)
        identities[symbol] = identity
    by_identity: dict[tuple[date, int, str, int], list[str]] = {}
    for symbol, identity in identities.items():
        if symbol not in conflicts:
            by_identity.setdefault(identity, []).append(symbol)
    result = {}
    for symbol, (expiry, strike, side, lot) in identities.items():
        if symbol in conflicts or side not in ("CE", "PE"):
            continue
        neighbors = by_identity.get(
            (expiry, strike + (50 if side == "CE" else -50), side, lot), []
        )
        if len(neighbors) == 1:
            result[symbol] = neighbors[0]
    return result


def _strike_proxy(
    quotes: Sequence[tuple[float, float, float]], at: float, lot: int
) -> dict[str, Any]:
    """Compare same-clock full-lot quote paths; reserve cash from entry only."""
    markout, status = observed_markout(
        quotes, decision_ts=at, horizon_s=HORIZON_SECONDS
    )
    if markout is None:
        return {"status": status}
    if not _quote_path_dense(
        [tick[0] for tick in quotes], decision_ts=at, horizon_s=HORIZON_SECONDS
    ):
        return {"status": "full_lot_quote_path_gapped"}
    ask = float(markout["entry_ask"])
    paid = ask * 1.005
    reserve = estimate_round_trip_cost(
        entry_price=paid, exit_price=paid, quantity=lot
    ).total
    return {
        "status": "observed_full_lot_markout_not_fill",
        "entry_ask": ask,
        "cash_eligible": paid * lot + reserve <= ASSUMED_CASH,
        "costs": {
            str(bps): _cost_model(
                markout, quantity=lot, adverse_slippage_bps=bps, depth_verified=True
            )["terminal"]["net_rupees"]
            for bps in (25, 50)
        },
    }


def _strike_pair(context: Mapping[str, Any], side: str, at: float) -> dict[str, Any]:
    """One fixed OTM neighbor, not a hindsight-best contract or trading intent."""
    if at + HORIZON_SECONDS > context["end"]:
        return {"status": "horizon_crosses_epoch_end"}
    scopes = context.get("strike_scopes", ())
    scope = next((s for s in reversed(scopes) if s[0] <= at), None)
    if scope is None or side not in scope[3]:
        return {"status": "neighbor_identity_unavailable"}
    if any(at < s[0] <= at + HORIZON_SECONDS and s[2] != scope[2] for s in scopes):
        return {"status": "neighbor_scope_changed"}
    selected, neighbor, *_ = scope[3][side]
    lot = context["market_first_lots"].get(selected)
    if lot is None or lot != context["market_first_lots"].get(neighbor):
        return {"status": "catalog_lot_unverified"}
    original = _strike_proxy(
        context["strike_full_lot_quotes"].get((scope[2], selected), ()),
        at,
        lot,
    )
    alternate = _strike_proxy(
        context["strike_full_lot_quotes"].get((scope[2], neighbor), ()), at, lot
    )
    return {
        "status": "compared_paths",
        "selected_symbol": selected,
        "neighbor_symbol": neighbor,
        "selected": original,
        "neighbor": alternate,
    }


def _strike_pair_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Keep same opportunity paired denominators and explicit cash-only labels."""
    pairs = [row["strike_pair"] for row in rows if "strike_pair" in row]
    observed = [
        p
        for p in pairs
        if p["status"] == "compared_paths"
        and p["selected"]["status"]
        == p["neighbor"]["status"]
        == "observed_full_lot_markout_not_fill"
    ]
    eligible = [
        p
        for p in observed
        if p["selected"]["cash_eligible"] and p["neighbor"]["cash_eligible"]
    ]
    result: dict[str, Any] = {
        "timely": len(pairs),
        "identity_scoped": sum(p["status"] == "compared_paths" for p in pairs),
        "selected_priced": sum(
            p["status"] == "compared_paths"
            and p["selected"]["status"] == "observed_full_lot_markout_not_fill"
            for p in pairs
        ),
        "neighbor_priced": sum(
            p["status"] == "compared_paths"
            and p["neighbor"]["status"] == "observed_full_lot_markout_not_fill"
            for p in pairs
        ),
        "both_priced": len(observed),
        "both_cash_eligible": len(eligible),
        "neighbor_only_cash_eligible": sum(
            not p["selected"]["cash_eligible"] and p["neighbor"]["cash_eligible"]
            for p in observed
        ),
        "neighbor_cheaper": sum(
            p["neighbor"]["entry_ask"] < p["selected"]["entry_ask"] for p in observed
        ),
    }
    for bps in ("25", "50"):
        original = [p["selected"]["costs"][bps] for p in eligible]
        alternate = [p["neighbor"]["costs"][bps] for p in eligible]
        result[f"net_{bps}bps"] = {
            "selected_sum": round(math.fsum(original), 2),
            "neighbor_sum": round(math.fsum(alternate), 2),
            "selected_positive": sum(x > 0 for x in original),
            "neighbor_positive": sum(x > 0 for x in alternate),
            "neighbor_better": sum(b > a for a, b in zip(original, alternate)),
        }
    return result


def source_quote_fresh(tick: Mapping[str, Any], at: float) -> bool:
    """Receipt time does not establish exchange quote freshness."""
    if tick.get("source_timestamp_valid") is not True:
        return False
    try:
        stamp = datetime.fromisoformat(str(tick["timestamp"]))
        return stamp.tzinfo is not None and 0 <= at - stamp.timestamp() <= 3
    except (ValueError, KeyError, OverflowError):
        return False


def observed_futures_minute(
    minute: datetime, ticks: Sequence[tuple[float, float, int] | None]
) -> ResearchBar | None:
    """Build an explicit receive-time bar, never inventing missing minutes."""
    if not ticks or any(tick is None for tick in ticks):
        return None
    valid = [tick for tick in ticks if tick is not None]
    start = minute.timestamp()
    stop = start + 60
    if (
        not time(9, 15) <= minute.time() < time(15, 30)
        or valid[0][0] - start > 5
        or stop - valid[-1][0] > 5
        or not all(start <= tick[0] < stop for tick in valid)
        or any(
            not 0 <= right[0] - left[0] <= 10 for left, right in zip(valid, valid[1:])
        )
    ):
        return None
    volume = sum(tick[2] for tick in valid)
    if volume <= 0:
        return None
    prices = [tick[1] for tick in valid]
    return ResearchBar(
        minute,
        minute + timedelta(minutes=1),
        prices[0],
        max(prices),
        min(prices),
        prices[-1],
        volume,
        None,
        1,
    )


def observed_futures_tick(
    tick: Mapping[str, Any], at: float, token: int | None
) -> tuple[float, float, int] | None:
    """Use only current exact-token WS observations with trusted volume."""
    price, volume = tick.get("ltp"), tick.get("volume_delta")
    if (
        token is None
        or type(tick.get("instrument_token")) is not int
        or tick["instrument_token"] != token
        or str(tick.get("source") or "").lower() not in {"ws", "ws_full"}
        or not source_quote_fresh(tick, at)
        or type(price) not in (int, float)
        or not math.isfinite(price)
        or price <= 0
        or type(volume) not in (int, float)
        or not math.isfinite(volume)
        or volume < 0
        or not float(volume).is_integer()
        or tick.get("volume_delta_untrusted") is not False
        or tick.get("volume_delta_reset") is not False
    ):
        return None
    return at, float(price), int(volume)


def _quote_outcome(
    context: Mapping[str, Any],
    side: str,
    at: float,
    *,
    horizon_seconds: int = HORIZON_SECONDS,
) -> dict[str, Any]:
    if at + horizon_seconds > context["end"]:
        return {"quote_status": "horizon_crosses_epoch_end"}
    selection = next((s for s in reversed(context["selections"]) if s[0] <= at), None)
    if selection is None:
        return {"quote_status": "selection_unavailable"}
    if any(
        at < s[0] <= at + horizon_seconds and s[3] != selection[3]
        for s in context["selections"]
    ):
        return {"quote_status": "selection_rotated"}
    symbol = selection[1 if side == "CE" else 2]
    lot = context["market_first_lots"].get(symbol)
    if lot is None:
        return {"quote_status": "catalog_lot_unverified"}
    quotes = context["market_first_full_lot_quotes"].get((selection[3], symbol), ())
    markout, status = observed_markout(
        quotes, decision_ts=at, horizon_s=horizon_seconds
    )
    if markout is None:
        return {"quote_status": status}
    if not _quote_path_dense(
        [tick[0] for tick in quotes], decision_ts=at, horizon_s=horizon_seconds
    ):
        return {"quote_status": "full_lot_quote_path_gapped"}
    costs = {
        str(bps): _cost_model(
            markout, quantity=lot, adverse_slippage_bps=bps, depth_verified=True
        )["terminal"]
        for bps in (25, 50)
    }
    # Conservative hypothetical one-lot cash budget includes round-trip fees.
    required = float(markout["entry_ask"]) * 1.005 * lot + costs["50"]["fees_rupees"]
    if required > ASSUMED_CASH:
        return {"quote_status": "assumed_cash_exceeded"}
    return {
        "quote_status": "observed_full_lot_markout_not_fill",
        "costs": costs,
        "markout": markout,
        "lot": lot,
        "assumed_cash_rupees": ASSUMED_CASH,
        "required_cash_rupees": round(required, 2),
        "actual_risk_and_balance_verified": False,
    }


def _sweep_delay_quote_outcomes(
    context: Mapping[str, Any], side: str, at: float, early: Mapping[str, Any]
) -> dict[str, Any]:
    """Pair later executable-quote proxies with the original five-minute exit."""
    if early.get("quote_status") != "observed_full_lot_markout_not_fill":
        # No comparably observed baseline; cannot construct timing evidence.
        return {}
    result = {}
    for delay in SWEEP_DELAY_SECONDS:
        late = _quote_outcome(
            context, side, at + delay, horizon_seconds=HORIZON_SECONDS - delay
        )
        if late.get("quote_status") == "observed_full_lot_markout_not_fill" and (
            late["lot"] != early["lot"]
            or late["markout"]["terminal_bid"] != early["markout"]["terminal_bid"]
        ):
            late = {"quote_status": "fixed_endpoint_mismatch"}
        result[str(delay)] = late
    return result


def _sweep_delay_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-delay matched cohorts, never combine independently unavailable prices."""
    baseline = [
        row
        for row in rows
        if "liquidity_sweep" in row["families"]
        and row.get("quote_status") == "observed_full_lot_markout_not_fill"
    ]
    delays = {}
    for seconds in SWEEP_DELAY_SECONDS:
        key = str(seconds)
        pairs = []
        reasons: Counter[str] = Counter()
        for row in baseline:
            late = row.get("sweep_delay_quote_outcomes", {}).get(key, {})
            status = late.get("quote_status", "timing_comparison_unavailable")
            if status == "observed_full_lot_markout_not_fill":
                pairs.append((row["costs"], late["costs"]))
            else:
                reasons[status] += 1
        statistics = {}
        for bps in ("25", "50"):
            early = [pair[0][bps]["net_rupees"] for pair in pairs]
            late = [pair[1][bps]["net_rupees"] for pair in pairs]
            statistics[f"net_{bps}bps"] = {
                "early_sum": round(math.fsum(early), 2),
                "late_sum": round(math.fsum(late), 2),
                "early_positive": sum(n > 0 for n in early),
                "late_positive": sum(n > 0 for n in late),
                "late_worse": sum(b < a for a, b in zip(early, late)),
            }
        delays[key] = {
            "paired": len(pairs),
            "unavailable_reasons": dict(reasons),
            **statistics,
        }
    return {"baseline_priced": len(baseline), "delays": delays}


def analyze_market_first(
    context: Mapping[str, Any], candidates: Sequence[Any]
) -> dict[str, Any]:
    """Use captured histories and dense receive-time bars only as they become known."""
    seen: dict[tuple[str, str], tuple[Any, float, str]] = {}
    history: dict[str, dict[datetime, ResearchBar]] = {}
    spots: dict[str, dict[datetime, ResearchBar]] = {}
    max_continuous = 0
    snapshots_evaluated = 0
    ws_minutes_evaluated = 0
    events = [
        (at, "snapshot", future, bars, spot)
        for at, future, bars, spot in context["market_first_snapshots"]
    ]
    for (future, minute), ticks in context.get(
        "market_first_futures_ticks", {}
    ).items():
        bar = observed_futures_minute(minute, ticks)
        if bar is not None and bar.available_at.timestamp() <= context["end"]:
            events.append(
                (bar.available_at.timestamp(), "ws_minute", future, [bar], [])
            )
    active_future: str | None = None
    for at, source, future, incoming, spot in sorted(
        events, key=lambda row: (row[0], row[1])
    ):
        if source == "snapshot":
            active_future = future
        elif future != active_future:
            continue
        known = history.setdefault(future, {})
        known_spot = spots.setdefault(future, {})
        for bar in incoming:
            # Prefer canonical finalized snapshot data, but only from this
            # availability time onwards; never backdate a changed decision.
            if source == "snapshot" or bar.start not in known:
                known[bar.start] = bar
        for bar in spot:
            known_spot[bar.start] = bar
        bars = sorted(known.values(), key=lambda bar: bar.start)
        continuous = continuous_opening_minutes(bars)
        max_continuous = max(max_continuous, continuous)
        if continuous < 16:
            continue
        if source == "snapshot":
            snapshots_evaluated += 1
        else:
            ws_minutes_evaluated += 1
        for opportunity in discover_market_opportunities(
            bars, sorted(known_spot.values(), key=lambda bar: bar.start)
        ):
            seen.setdefault(
                (future, opportunity.opportunity_id), (opportunity, at, source)
            )
    rows = []
    for (future, _), (opportunity, first_seen, discovery_source) in sorted(
        seen.items(), key=lambda item: item[1][0].decision_at
    ):
        decision = opportunity.decision_at.timestamp()
        delay = first_seen - decision
        expected = {
            FAMILY_STRATEGY[family].casefold() for family in opportunity.families
        }
        matches = [
            candidate
            for candidate in candidates
            if candidate.strategy.casefold() in expected
            and candidate.side == opportunity.side
            and decision <= candidate.first_seen_ts < decision + 300
        ]
        row = {
            "decision_at": opportunity.decision_at.isoformat(),
            "first_observed_at": datetime.fromtimestamp(first_seen, IST).isoformat(),
            "discovery_source": discovery_source,
            "capture_delay_seconds": round(delay, 3),
            "families": opportunity.families,
            "side": opportunity.side,
            "spot_agrees": opportunity.spot_agrees,
            "underlying": underlying_markout(
                opportunity, sorted(history[future].values(), key=lambda bar: bar.start)
            ),
            "journal_family_side_time_match": bool(matches),
            "matching_candidate_reasons": sorted(
                {candidate.final_reason for candidate in matches}
            ),
            "quote_status": "snapshot_discovery_delayed",
        }
        if 0 <= delay <= MAX_DISCOVERY_DELAY:
            row.update(_quote_outcome(context, opportunity.side, first_seen))
            row["strike_pair"] = _strike_pair(context, opportunity.side, first_seen)
            if "liquidity_sweep" in opportunity.families:
                row["sweep_delay_quote_outcomes"] = _sweep_delay_quote_outcomes(
                    context, opportunity.side, first_seen, row
                )
        rows.append(row)
    labels = Counter(
        row["underlying"].get("first_barrier", "missing_forward_path") for row in rows
    )
    costs = [row["costs"] for row in rows if row.get("costs")]
    family_counts = {
        family: sum(family in row["families"] for row in rows)
        for family in FAMILY_NAMES
    }
    episodes = [
        {
            "decision_at": row["decision_at"],
            "first_observed_at": row["first_observed_at"],
            "side": row["side"],
            "families": list(row["families"]),
            "discovery_source": row["discovery_source"],
            "underlying_outcome": row["underlying"].get(
                "first_barrier", "missing_forward_path"
            ),
            "journal_matched": row["journal_family_side_time_match"],
            "quote_status": row["quote_status"],
            **(
                {
                    "net_25bps": row["costs"]["25"]["net_rupees"],
                    "net_50bps": row["costs"]["50"]["net_rupees"],
                }
                if row.get("costs")
                else {}
            ),
        }
        for row in rows[:32]
    ]
    return {
        "method": "captured_history_and_dense_ws_receive_time_minutes",
        "comparison_episodes": episodes,
        "comparison_episodes_truncated": len(rows) > len(episodes),
        "ws_minutes_evaluated": ws_minutes_evaluated,
        "ws_discovered": sum(row["discovery_source"] == "ws_minute" for row in rows),
        "quote_horizon_seconds": HORIZON_SECONDS,
        "available_snapshots": len(context["market_first_snapshots"]),
        "verified_future_snapshots": context.get(
            "market_first_verified_future_snapshots"
        ),
        "catalog_rows": context.get("market_first_catalog_rows"),
        "catalog_csv_token_rows": context.get("market_first_catalog_csv_token_rows"),
        "max_snapshot_future_bars": max(
            (len(item[2]) for item in context["market_first_snapshots"]), default=0
        ),
        "fresh_full_lot_ticks": sum(
            len(quotes) for quotes in context["market_first_full_lot_quotes"].values()
        ),
        "evaluated_snapshots": snapshots_evaluated,
        "max_continuous_opening_minutes": max_continuous,
        "detected": len(rows),
        "timely": sum(
            row["capture_delay_seconds"] <= MAX_DISCOVERY_DELAY for row in rows
        ),
        "journal_matched": sum(row["journal_family_side_time_match"] for row in rows),
        "target_first_without_candidate_match": sum(
            row["underlying"].get("first_barrier") == "target_first"
            and not row["journal_family_side_time_match"]
            for row in rows
        ),
        "stop_first_without_candidate_match": sum(
            row["underlying"].get("first_barrier") == "stop_first"
            and not row["journal_family_side_time_match"]
            for row in rows
        ),
        "target_first": labels["target_first"],
        "stop_first": labels["stop_first"],
        "neither": labels["neither"],
        "ambiguous_same_bar": labels["ambiguous_same_bar"],
        "missing_forward_path": labels["missing_forward_path"],
        "full_lot_cost_labelled": len(costs),
        "positive_25bps": sum(item["25"]["net_rupees"] > 0 for item in costs),
        "positive_50bps": sum(item["50"]["net_rupees"] > 0 for item in costs),
        "family_counts": family_counts,
        "quote_status_counts": dict(Counter(row["quote_status"] for row in rows)),
        "sweep_delay_audit": _sweep_delay_summary(rows),
        "strike_pair_audit": {
            "all": _strike_pair_summary(rows),
            **{
                family: _strike_pair_summary(
                    [row for row in rows if family in row["families"]]
                )
                for family in FAMILY_NAMES
            },
        },
        "opportunities": rows,
        "actual_broker_fills_verified": False,
        "promotion_eligible": False,
    }
