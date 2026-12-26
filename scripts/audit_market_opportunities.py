#!/usr/bin/env python3
"""Run independent, read-only market-first audit against a staged Breeze ZIP.

Responsibilities: Read validated archive or spot CSV and optional bot traces;
produce market-first markouts and component-replay diagnostics.
Ownership: Offline research CLI, not the live strategy or execution runtime.
Safety: No broker, network, live promotion or orders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from nifty_scalper_bot.backtesting.breeze_bar_research import (
    ResearchBar,
    aggregate_breeze_session,
)
from nifty_scalper_bot.backtesting.market_opportunity_audit import (
    HORIZON,
    MINUTE,
    MarketOpportunity,
    discover_market_opportunities,
    reconcile_market_opportunities,
    underlying_markout,
)
from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost
from nifty_scalper_bot.utils.errors import ConfigurationError


def read_bars(
    archive: ZipFile, prefix: str, role: str, day: date
) -> tuple[tuple[ResearchBar, ...], dict[str, Any]]:
    content = json.loads(archive.read(f"{prefix}/candles/{role}.json"))
    if content["timestamp_convention"] != "bar_start":
        raise ValueError("unexpected_time_convention")
    instrument = content["instrument"]
    if role == "INDEX":
        if content["symbol"] != "NSE:NIFTY 50":
            raise ValueError("wrong_index")
    elif (
        instrument["instrument_type"] != role
        or instrument["name"] != "NIFTY"
        or not content["symbol"].startswith("NFO:NIFTY")
        or date.fromisoformat(instrument["expiry"]) < day
    ):
        raise ValueError("wrong_contract")
    result = aggregate_breeze_session(
        content["candles"],
        day=day,
        interval_minutes=1,
        session_start=time(9, 15),
        session_end=time(15, 30),
    )
    return result.bars, {"symbol": content["symbol"], **instrument}


def option_markout(
    opportunity: MarketOpportunity,
    bars: tuple[ResearchBar, ...],
    identity: dict[str, Any],
    selected_at: datetime,
) -> dict[str, Any]:
    """Price-only conditional proxy, never a broker-executable estimate."""
    if opportunity.decision_at < selected_at:
        return {"status": "contract_not_yet_selected"}
    path = [b for b in bars if b.start >= opportunity.decision_at][:HORIZON]
    if (
        len(path) != HORIZON
        or path[0].start != opportunity.decision_at
        or any(right.start != left.available_at for left, right in zip(path, path[1:]))
        or any(b.available_at - b.start != MINUTE for b in path)
    ):
        return {"status": "missing_option_path"}
    lot = int(identity["lot_size"])
    if lot <= 0:
        return {"status": "unknown_lot"}
    entry, exit_price = path[0].open, path[-1].close
    scenarios = {}
    for bps in (10, 25, 50):
        buy = entry * (1 + bps / 10_000)
        sell = exit_price * (1 - bps / 10_000)
        fees = estimate_round_trip_cost(
            entry_price=buy, exit_price=sell, quantity=lot
        ).total
        scenarios[str(bps)] = {
            "premium_notional": buy * lot,
            "gross_cash_screen_15000": buy * lot <= 15_000,
            "net_15m_markout_proxy": (sell - buy) * lot - fees,
        }
    return {
        "status": "bar_proxy_only_no_quotes_or_risk_feasibility",
        "symbol": identity["symbol"],
        "lot": lot,
        "scenarios": scenarios,
    }


def _contiguous_opening_minutes(bars: tuple[ResearchBar, ...]) -> int:
    """Count complete opening-session minutes before the first gap."""
    continuous = 0
    for bar in bars:
        if continuous == 0:
            if (bar.start.hour, bar.start.minute) != (9, 15):
                break
        elif bar.start != bars[continuous - 1].available_at:
            break
        if bar.available_at - bar.start != MINUTE:
            break
        continuous += 1
    return continuous


def run(
    archive_path: Path,
    rows: list[dict[str, Any]],
    start: date,
    end: date,
    *,
    component_replay: bool = False,
) -> dict[str, Any]:
    sessions: list[dict[str, Any]] = []
    all_opportunities: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    with ZipFile(archive_path) as archive:
        manifests = sorted(
            n
            for n in archive.namelist()
            if n.startswith("staged/") and n.endswith("/manifest.json")
        )
        for name in manifests:
            manifest = json.loads(archive.read(name))
            day = date.fromisoformat(manifest["trade_day"])
            if not start <= day <= end:
                continue
            prefix = name.rsplit("/", 1)[0]
            try:
                futures, _ = read_bars(archive, prefix, "FUT", day)
                try:
                    spot, _ = read_bars(archive, prefix, "INDEX", day)
                except (ValueError, KeyError, TypeError):
                    spot = ()
                opportunities = discover_market_opportunities(futures, spot)
            except (ValueError, KeyError, TypeError) as exc:
                sessions.append(
                    {"day": str(day), "status": "unavailable", "reason": str(exc)}
                )
                continue
            continuous = _contiguous_opening_minutes(futures)
            events = [e for e in rows if e["trading_date"] == str(day)]
            audit = reconcile_market_opportunities(opportunities, events)
            option_data = {}
            for role in ("CE", "PE"):
                try:
                    option_data[role] = read_bars(archive, prefix, role, day)
                except (KeyError, ValueError, TypeError):
                    pass
            selected_at: datetime | None
            try:
                selected_at = datetime.fromisoformat(
                    manifest["contract_selection_not_before"]
                )
                if selected_at.tzinfo is None:
                    selected_at = None
            except (ValueError, TypeError, KeyError):
                selected_at = None
            observations: list[dict[str, Any]] = []
            component_error = None
            component_strategies: list[str] = []
            component_digest = None
            component_configuration = None
            if component_replay and opportunities:
                from nifty_scalper_bot.backtesting.strategy_research import (
                    run_market_first_component_audit,
                )

                targets = {
                    (o.decision_at + MINUTE * offset, o.side)
                    for o in opportunities
                    for offset in range(5)
                }
                try:
                    with TemporaryDirectory(prefix="market-first-") as directory:
                        staged = Path(directory)
                        (staged / "candles").mkdir()
                        for role in ("FUT", "INDEX", "CE", "PE"):
                            (staged / "candles" / f"{role}.json").write_bytes(
                                archive.read(f"{prefix}/candles/{role}.json")
                            )
                        component = run_market_first_component_audit(staged, targets)
                        observations = component["observations"]
                        component_strategies = component["strategies"]
                        component_digest = component["data_sha256"]
                        component_configuration = component["configuration"]
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    RuntimeError,
                    ConfigurationError,
                ) as exc:
                    component_error = str(exc)
            for o, record in zip(opportunities, audit["opportunities"]):
                if component_replay:
                    selected = [
                        row
                        for row in observations
                        if row["side"] == o.side
                        and o.decision_at
                        <= datetime.fromisoformat(row["decision_at"])
                        < o.decision_at + 5 * MINUTE
                    ]
                    stages = {row["stage"] for row in selected}
                    record["component_observations"] = selected
                    record["component_status"] = (
                        "replay_unavailable"
                        if component_error
                        else (
                            "modeled_fill"
                            if "modeled_fill" in stages
                            else (
                                "component_signal"
                                if "component_signal" in stages
                                else (
                                    "evaluated_without_signal"
                                    if "no_signal" in stages
                                    else "no_component_evaluation_observed"
                                )
                            )
                        )
                    )
                record["day"] = str(day)
                record["underlying_outcome"] = underlying_markout(o, futures)
                option = option_data.get(o.side)
                record["option_outcome"] = (
                    option_markout(o, *option, selected_at)
                    if option is not None and selected_at is not None
                    else {"status": "missing_option_data_or_selection_provenance"}
                )
                all_opportunities.append(record)
            unmatched.extend(audit["unmatched_traces"])
            sessions.append(
                {
                    "day": str(day),
                    "status": (
                        "evaluated"
                        if continuous >= 16
                        else "insufficient_market_history"
                    ),
                    "continuous_market_minutes": continuous,
                    "futures_minutes": len(futures),
                    "spot_minutes": len(spot),
                    "trace_events": len(events),
                    "opportunities": len(opportunities),
                    "component_replay_error": component_error,
                    "component_strategies": component_strategies,
                    "component_data_sha256": component_digest,
                    "component_configuration": component_configuration,
                }
            )
    counts = Counter(o["trace_status"] for o in all_opportunities)
    labels = Counter(
        o["underlying_outcome"].get("first_barrier", "unavailable")
        for o in all_opportunities
    )
    return {
        "evidence": "RESEARCH_CANDIDATE_MARKET_FIRST_NOT_LIVE_PARITY",
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "requested_start": str(start),
        "requested_end": str(end),
        "clock_semantics_independently_verified": False,
        "historical_trace_completeness_verified": False,
        "live_promotion_eligible": False,
        "component_replay_enabled": component_replay,
        "component_counts": dict(
            Counter(
                o.get("component_status", "not_requested") for o in all_opportunities
            )
        ),
        "sessions": sessions,
        "opportunity_count": len(all_opportunities),
        "trace_counts": dict(counts),
        "temporal_context_count": sum(
            bool(o["temporal_context_trace_ids"]) for o in all_opportunities
        ),
        "underlying_barrier_counts": dict(labels),
        "opportunities": all_opportunities,
        "unmatched_traces": unmatched,
    }


def run_spot(
    paths: list[Path], rows: list[dict[str, Any]], start: date, end: date
) -> dict[str, Any]:
    """Validate public spot-only candles; do not infer futures VWAP or options."""
    sessions: dict[date, list[list[Any]]] = defaultdict(list)
    digests = {}
    seen: set[datetime] = set()
    for path in paths:
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                stamp = datetime.fromisoformat(row["Timestamp"])
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
                if not start <= stamp.date() <= end:
                    continue
                if stamp.timestamp() != int(row["Epoch"]) or stamp in seen:
                    raise ValueError("spot_epoch_or_duplicate_conflict")
                seen.add(stamp)
                # Published index volume is not NIFTY futures traded volume.
                sessions[stamp.date()].append(
                    [
                        stamp.isoformat(),
                        row["Open"],
                        row["High"],
                        row["Low"],
                        row["Close"],
                        0,
                        None,
                    ]
                )
    all_opportunities: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for day, candles in sorted(sessions.items()):
        try:
            bars = aggregate_breeze_session(
                candles,
                day=day,
                interval_minutes=1,
                session_start=time(9, 15),
                session_end=time(15, 30),
            ).bars
        except ValueError as exc:
            coverage.append(
                {"day": str(day), "status": "unavailable", "reason": str(exc)}
            )
            continue
        continuous = _contiguous_opening_minutes(bars)
        opportunities = discover_market_opportunities(bars, (), market_source="spot")
        events = [e for e in rows if e["trading_date"] == str(day)]
        audit = reconcile_market_opportunities(opportunities, events)
        unmatched.extend(audit["unmatched_traces"])
        for o, record in zip(opportunities, audit["opportunities"]):
            record["day"] = str(day)
            record["underlying_outcome"] = underlying_markout(o, bars)
            record["option_outcome"] = {"status": "spot_only_no_option_data"}
            all_opportunities.append(record)
        coverage.append(
            {
                "day": str(day),
                "status": (
                    "evaluated" if continuous >= 16 else "insufficient_market_history"
                ),
                "continuous_market_minutes": continuous,
                "spot_minutes": len(bars),
                "opportunities": len(opportunities),
                "trace_events": len(events),
            }
        )
    return {
        "evidence": "RESEARCH_CANDIDATE_PUBLIC_SPOT_ONLY_NOT_EXECUTION",
        "source_file_sha256": digests,
        "requested_start": str(start),
        "requested_end": str(end),
        "historical_trace_completeness_verified": False,
        "live_promotion_eligible": False,
        "sessions": coverage,
        "opportunity_count": len(all_opportunities),
        "trace_counts": dict(Counter(o["trace_status"] for o in all_opportunities)),
        "temporal_context_count": sum(
            bool(o["temporal_context_trace_ids"]) for o in all_opportunities
        ),
        "underlying_barrier_counts": dict(
            Counter(
                o["underlying_outcome"].get("first_barrier", "unavailable")
                for o in all_opportunities
            )
        ),
        "opportunities": all_opportunities,
        "unmatched_traces": unmatched,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--spot-csv", type=Path, nargs="+")
    parser.add_argument("--events-json", type=Path)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--component-replay", action="store_true")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("start after end")
    rows = json.loads(args.events_json.read_text()) if args.events_json else []
    if args.spot_csv:
        if args.component_replay:
            parser.error("spot-only data cannot run option components")
        result = run_spot(args.spot_csv, rows, args.start, args.end)
    else:
        result = run(
            args.archive,
            rows,
            args.start,
            args.end,
            component_replay=args.component_replay,
        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "evidence",
                    "opportunity_count",
                    "trace_counts",
                    "underlying_barrier_counts",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
