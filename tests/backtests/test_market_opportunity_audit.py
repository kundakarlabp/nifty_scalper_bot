from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from nifty_scalper_bot.backtesting.breeze_bar_research import ResearchBar
from nifty_scalper_bot.backtesting.market_opportunity_audit import (
    discover_market_opportunities,
    reconcile_market_opportunities,
    underlying_markout,
)


def _bars() -> list[ResearchBar]:
    start = datetime(2026, 10, 1, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    result = []
    for i in range(45):
        price = 100.0 if i < 20 else 104.0 + (i - 20) * 0.25
        stamp = start + timedelta(minutes=i)
        result.append(
            ResearchBar(
                stamp,
                stamp + timedelta(minutes=1),
                price,
                price + 0.5,
                price - 0.5,
                price,
                100,
                None,
                1,
            )
        )
    return result


def test_market_detection_is_causal_and_independent_of_forward_path() -> None:
    bars = _bars()
    prefix = discover_market_opportunities(bars[:21], bars[:21])
    assert prefix and "opening_breakout" in prefix[0].families
    assert prefix[0].decision_at == bars[20].available_at
    complete = discover_market_opportunities(bars, bars)
    assert complete[: len(prefix)] == prefix
    assert underlying_markout(prefix[0], bars[:21])["status"] == "missing_forward_path"
    assert (
        underlying_markout(prefix[0], bars)["status"] == "underlying_only_not_trade_pnl"
    )


def test_missing_minute_invalidates_session_cumulative_features() -> None:
    bars = _bars()
    assert discover_market_opportunities(bars[:19] + bars[20:], bars) == ()


def test_trace_matching_is_causal_direction_and_family_specific() -> None:
    bars = _bars()
    o = discover_market_opportunities(bars, bars)[0]
    event = {
        "trace_id": "trace-a",
        "event_at": (o.decision_at + timedelta(seconds=10)).isoformat(),
        "event_name": "candidate.blocked",
        "side": "CE",
        "strategy": "ORBPro",
        "symbol": "NFO:NIFTYCE",
        "reason_code": "risk_blocked",
    }
    late = {
        **event,
        "event_name": "entry.filled",
        "event_at": (o.decision_at + timedelta(seconds=15)).isoformat(),
        "side": "BUY",
        "reason_code": None,
    }
    incompatible = {**event, "trace_id": "trace-b", "strategy": "SMC"}
    earlier = {
        **event,
        "trace_id": "trace-c",
        "event_at": (o.decision_at - timedelta(seconds=1)).isoformat(),
    }
    report = reconcile_market_opportunities([o], [event, late, incompatible, earlier])
    assert report["trace_counts"] == {"recorded_fill": 1}
    assert report["opportunities"][0]["trace_ids"] == ["trace-a"]
    assert len(report["unmatched_traces"]) == 1
    assert report["opportunities"][0]["temporal_context_trace_ids"] == ["trace-b"]
    missing = reconcile_market_opportunities([o], [])
    assert missing["trace_counts"] == {"no_matching_trace_observed": 1}
    assert missing["trace_absence_proves_no_signal"] is False


def test_both_barriers_same_minute_are_not_ordered_by_hindsight() -> None:
    bars = _bars()
    o = discover_market_opportunities(bars, bars)[0]
    idx = next(i for i, b in enumerate(bars) if b.start == o.decision_at)
    b = bars[idx]
    bars[idx] = replace(b, high=b.open + 3 * o.atr, low=b.open - 2 * o.atr)
    assert underlying_markout(o, bars)["first_barrier"] == "ambiguous_same_bar"


def test_spot_only_never_infers_futures_vwap_or_execution() -> None:
    bars = _bars()
    observations = discover_market_opportunities(bars, (), market_source="spot")
    assert observations
    assert all(
        o.market_source == "spot" and o.spot_agrees is None for o in observations
    )
    assert all("trend_pullback" not in o.families for o in observations)
    assert all(o.opportunity_id.startswith("spot:") for o in observations)


def test_spot_csv_incomplete_opening_is_not_an_evaluated_session(tmp_path):
    from scripts.audit_market_opportunities import run_spot

    day = datetime(2026, 10, 1, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    path = tmp_path / "spot.csv"
    header = "Epoch,Timestamp,Open,High,Low,Close,Volume\n"
    for offsets, expected in (
        (range(45, 75), 0),
        ([*range(10), *range(11, 40)], 10),
        (range(16), 16),
    ):
        rows = []
        for offset in offsets:
            stamp = day + timedelta(minutes=offset)
            rows.append(
                f"{int(stamp.timestamp())},{stamp.isoformat()},100,101,99,100,0\n"
            )
        path.write_text(header + "".join(rows))
        session = run_spot([path], [], day.date(), day.date())["sessions"][0]
        assert session["continuous_market_minutes"] == expected
        assert session["status"] == (
            "evaluated" if expected >= 16 else "insufficient_market_history"
        )
