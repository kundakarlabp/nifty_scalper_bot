"""Historical basket selection and settings selection must remain causal."""

import io
import json
import logging
import os
import zipfile
from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from scripts.research_orb_multiyear import (
    option_members,
    read_frame,
    select_atm_pair,
    select_candidate,
)


def option_frame(side, times):
    return pd.DataFrame(
        {
            "symbol": [f"{side} 10000"] * len(times),
            "date": ["2017-01-02"] * len(times),
            "time": times,
            "volume": [75] * len(times),
        }
    )


def test_opening_selection_cannot_use_later_contract_liquidity():
    available = {
        (10000, "CE"): option_frame("CE", ["09:16", "10:00"]),
        (10000, "PE"): option_frame("PE", ["10:00"]),
        (10050, "PE"): option_frame("PE", ["09:16"]),
    }
    assert select_atm_pair(10001, "2017-01-25", available, "2017-01-02") is None
    available[(10000, "PE")] = option_frame("PE", ["09:16", "10:00"])
    selected = select_atm_pair(10001, "2017-01-25", available, "2017-01-02")
    assert selected[0] == 10000
    assert select_atm_pair(10001, "2016-12-29", available, "2017-01-02") is None


def test_opening_option_selection_uses_candle_label_metadata_not_ticker():
    """A 09:16 bar-end is eligible; a 09:16 bar-start is too late."""
    old_ce = option_frame("CE", ["09:16", "10:00"])
    old_pe = option_frame("PE", ["09:16", "10:00"])
    # Ticker name must not override the separately declared time convention.
    old_ce["symbol"] = "NIFTY10000CE"
    old_pe["symbol"] = "NIFTY10000PE"
    old_ce.attrs["bar_start_labels"] = False
    old_pe.attrs["bar_start_labels"] = False
    available = {(10000, "CE"): old_ce, (10000, "PE"): old_pe}
    assert select_atm_pair(10001, "2017-01-25", available, "2017-01-02") is not None

    newer_ce = option_frame("CE", ["09:16", "10:00"])
    newer_pe = option_frame("PE", ["09:15", "10:00"])
    newer_ce.attrs["bar_start_labels"] = True
    newer_pe.attrs["bar_start_labels"] = True
    available = {(10000, "CE"): newer_ce, (10000, "PE"): newer_pe}
    assert select_atm_pair(10001, "2018-03-29", available, "2017-01-02") is None
    newer_ce.loc[newer_ce["time"] == "09:16", "time"] = "09:15"
    assert select_atm_pair(10001, "2018-03-29", available, "2017-01-02") is not None


def test_opening_pair_does_not_substitute_preopening_trade():
    ce = option_frame("CE", ["09:14", "10:00"])
    pe = option_frame("PE", ["09:16", "10:00"])
    available = {(10000, "CE"): ce, (10000, "PE"): pe}
    assert select_atm_pair(10001, "2017-01-25", available, "2017-01-02") is None


def test_selection_rejects_tiny_stress_samples_and_missing_scenarios():
    results = [
        {
            "candidate": "stable",
            "slippage_bps_per_side": slip,
            "metrics": {"trade_count": 100, "expectancy": 4 - slip / 10},
            "data_quality": {"unresolved_exit_count": 0},
        }
        for slip in (10, 25, 50)
    ]
    results.extend(
        {
            "candidate": "tiny_peak",
            "slippage_bps_per_side": slip,
            "metrics": {"trade_count": 3, "expectancy": 10000},
            "data_quality": {"unresolved_exit_count": 0},
        }
        for slip in (10, 25, 50)
    )
    assert select_candidate(results) == "stable"
    assert select_candidate(results[:2]) is None
    contaminated = [dict(row) for row in results[:3]]
    contaminated[0] = {
        **contaminated[0],
        "data_quality": {"unresolved_exit_count": 1},
    }
    assert select_candidate(contaminated) is None


def test_multiyear_research_preserves_zero_trade_stage_funnel(monkeypatch):
    """No-trade results must disclose which admission stage lost candidates."""
    import logging

    from scripts import research_orb_multiyear as research

    def fake_session(*args, **kwargs):
        return {
            "trades": [],
            "unresolved_trades": [],
            "worst_case_stress_trades": [],
            "no_vote_reasons": {"underlying_direction_unavailable": 3},
            "entry_funnel": {
                "evaluations": 4,
                "signals_emitted": 1,
                "geometry_valid": 0,
                "next_bar_intents": 0,
                "accepted_fills": 0,
            },
            "orb_replay_regimes": {"RANGE": 2, "TREND": 1},
            "data_quality": {
                "orb_direction_resolution_minutes": {
                    "spot_futures_agree": 2,
                    "fresh_spot_futures_disagreement": 1,
                },
                "orb_replay_coverage": {
                    "matched_market_minutes": 3,
                    "missing_option_minutes": 1,
                },
            },
            "structural_gate_failures": {"futures_vwap_slope_alignment": 1},
        }

    monkeypatch.setattr(research, "run_orb_session_research", fake_session)
    # run_task intentionally configures isolated research mode in its worker.
    for key in (
        "EXECUTION_MODE",
        "STRATEGY_MODE",
        "ORB_ENABLED",
        "BROKER_API_KEY",
        "BROKER_API_SECRET",
    ):
        monkeypatch.setenv(key, "offline_research_test")
    previous_logging_level = logging.root.manager.disable
    try:
        result = research.run_task(
            (
                "/not-used",
                {"name": "raw_reference", "overrides": {}, "minimum_net_rr": None},
                10.0,
                ["2017-01-02", "2017-01-03"],
            )
        )
    finally:
        logging.disable(previous_logging_level)

    assert result["metrics"]["trade_count"] == 0
    assert result["metrics"]["expectancy"] is None
    assert result["research_evidence_status"] == "NO_EXECUTABLE_TRADES"
    assert result["entry_funnel"] == {
        "evaluations": 8,
        "signals_emitted": 2,
        "geometry_valid": 0,
        "next_bar_intents": 0,
        "accepted_fills": 0,
    }
    assert result["no_vote_reasons"]["underlying_direction_unavailable"] == 6
    diagnostics = result["context_diagnostics"]
    assert diagnostics["basis"] == "one_observation_per_matched_market_minute"
    assert diagnostics["matched_market_minutes"] == 6
    assert diagnostics["attributed_direction_minutes"] == 6
    assert diagnostics["attributed_regime_minutes"] == 6
    assert diagnostics["direction_resolution_minutes"] == {
        "spot_futures_agree": 4,
        "fresh_spot_futures_disagreement": 2,
    }
    assert diagnostics["regime_minutes"] == {"RANGE": 4, "TREND": 2}
    assert diagnostics["coverage_minutes"]["missing_option_minutes"] == 2
    assert diagnostics["structural_gate_failures_by_option_evaluation"] == {
        "futures_vwap_slope_alignment": 2
    }


def test_causal_gate_ablation_preserves_identical_data_and_no_trade_abstention(
    monkeypatch, tmp_path
):
    from scripts import research_orb_multiyear as study

    seen = []

    def fake_research(directory, *, causal_gate_profile, **kwargs):
        seen.append((str(directory), causal_gate_profile, kwargs))
        return {
            "entry_funnel": {
                "evaluations": 10,
                "signals_emitted": 0,
                "geometry_valid": 0,
                "next_bar_intents": 0,
                "accepted_fills": 0,
            },
            "metrics": {"trade_count": 0, "net_pnl": 0},
            "data_quality": {"unresolved_exit_count": 0},
            "no_vote_reasons": {"underlying_direction_unavailable": 2},
            "structural_gate_failures": {"balanced_opening_range": 1},
            "orb_admission_economics": {},
            "orb_bounded_target_repair": {},
            "orb_repaired_target_entries": 0,
            "trades": [],
            "unresolved_trades": [],
        }

    monkeypatch.setattr(study, "run_orb_session_research", fake_research)
    previous_env = dict(os.environ)
    previous_logging_level = logging.root.manager.disable
    row = study.run_orb_causal_gate_day((str(tmp_path), "2017-01-02"))
    assert dict(os.environ) == previous_env
    assert logging.root.manager.disable == previous_logging_level
    assert len(row["arms"]) == 6
    assert len(seen) == 7
    assert len({entry[0] for entry in seen}) == 1
    assert seen[-1][1] == "without_three_vetoes"
    assert seen[-1][2]["simulate_bounded_orb_target_repair"] is True
    assert {entry[2]["slippage_bps"] for entry in seen} == {10.0}
    assert {entry[2]["minimum_net_rr"] for entry in seen} == {1.5}
    report = study.summarize_orb_causal_gate_days([row])
    for profile in row["arms"]:
        observed = report["development"][profile]
        assert observed["session_count"] == 1
        assert observed["entry_funnel"]["evaluations"] == 10
        assert observed["entry_funnel"]["signals_emitted"] == 0
        assert observed["metrics"]["trade_count"] == 0
        assert observed["paired_entry_overlap_with_reference"] == 0
        assert observed["counterfactual_only_entries"] == 0
    assert report["final"]["production_reference"]["session_count"] == 0
    assert (
        report["development"]["bounded_repair_counterfactual"]["target_repaired_fills"]
        == 0
    )
    assert (
        report["development"]["bounded_repair_counterfactual"][
            "paired_net_pnl_difference"
        ]
        == 0
    )
    row["bounded_repair_counterfactual"]["unresolved_trades"] = [
        {"unresolved_reason": "history_gap_unresolved"}
    ]
    with pytest.raises(ValueError, match="orb_repair_settlement_ledger_not_conserved"):
        study.summarize_orb_causal_gate_days([row])
    row["bounded_repair_counterfactual"]["entry_funnel"]["accepted_fills"] = 1
    incomplete = study.summarize_orb_causal_gate_days([row])
    assert (
        incomplete["development"]["bounded_repair_counterfactual"][
            "paired_net_pnl_difference"
        ]
        is None
    )
    row["bounded_repair_counterfactual"]["unresolved_trades"] = []
    row["bounded_repair_counterfactual"]["entry_funnel"]["accepted_fills"] = 0

    # A historical signal may be rejected for economics or absent next bar.
    # Every initiated next-bar intent must be accounted for exactly once.
    sample = row["arms"]["without_three_vetoes"]
    sample["entry_funnel"]["next_bar_intents"] = 3
    sample["no_vote_reasons"].update(
        {"cost_net_rr_rejected": 2, "next_minute_unavailable": 1}
    )
    sample["orb_admission_economics"] = {
        "evaluated": 2,
        "rejected": 2,
        "passed": 0,
        "gross_pass_net_fail": 2,
    }
    sample["orb_bounded_target_repair"] = {"viable": 1, "not_viable": 1}
    attributed = study.summarize_orb_causal_gate_days([row])
    economics = attributed["development"]["without_three_vetoes"]["admission_economics"]
    assert economics["conserved"] is True
    assert economics["cost_rejection_pct"] == pytest.approx(66.67)
    assert economics["gross_payoff_passed_but_net_failed"] == 2
    assert economics["bounded_target_repair_viable"] == 1
    assert economics["bounded_target_repair_not_viable"] == 1
    sample["orb_bounded_target_repair"]["not_viable"] = 0
    with pytest.raises(ValueError, match="orb_cost_repair_diagnostic_not_conserved"):
        study.summarize_orb_causal_gate_days([row])
    sample["orb_bounded_target_repair"]["not_viable"] = 1
    sample["no_vote_reasons"].pop("next_minute_unavailable")
    with pytest.raises(ValueError, match="orb_admission_funnel_not_conserved"):
        study.summarize_orb_causal_gate_days([row])

    with pytest.raises(ValueError, match="orb_gate_duplicate_day"):
        study.summarize_orb_causal_gate_days([row, row])


def test_bounded_target_repair_rejects_negative_resolved_holdout_and_abstains():
    from scripts import research_orb_multiyear as study

    def record(pnl, *, trades=1, unresolved=0, paired=None):
        return {
            "metrics": {
                "trade_count": trades,
                "gross_pnl": pnl + 20,
                "fees": 20,
                "net_pnl": pnl,
            },
            "unresolved_exit_count": unresolved,
            "paired_net_pnl_difference": paired,
        }

    def phases(dev, val, final):
        return {
            name: {"bounded_repair_counterfactual": sample}
            for name, sample in zip(
                ("development", "validation", "final"),
                (dev, val, final),
                strict=True,
            )
        }

    negative = study.review_orb_bounded_repair_evidence(
        phases(record(-100, unresolved=1), record(-40), record(-60))
    )
    assert negative["verdict"] == "REJECTED_NEGATIVE_VALIDATION_OR_FINAL_NET_PNL"
    assert negative["promotion_eligible"] is False
    assert negative["outcomes_complete"] is False
    assert negative["resolved_net_pnl"] == -200
    assert negative["resolved_gross_pnl"] == -140
    assert negative["resolved_fees"] == 60
    assert negative["net_pnl_difference_vs_baseline"] is None

    missing = study.review_orb_bounded_repair_evidence(
        phases(record(10), record(20, unresolved=1), record(30))
    )
    assert missing["verdict"] == "INCONCLUSIVE_UNRESOLVED_EXITS"
    assert missing["promotion_eligible"] is False

    no_trades = study.review_orb_bounded_repair_evidence(
        phases(record(0, trades=0), record(0, trades=0), record(0, trades=0))
    )
    assert no_trades["verdict"] == "INSUFFICIENT_OUT_OF_SAMPLE_TRADES"

    favorable = study.review_orb_bounded_repair_evidence(
        phases(
            record(10, paired=5),
            record(20, paired=10),
            record(30, paired=15),
        )
    )
    assert favorable["verdict"] == "RESEARCH_ONLY_NOT_INDEPENDENTLY_VALIDATED"
    assert favorable["net_pnl_difference_vs_baseline"] == 30
    assert favorable["promotion_eligible"] is False


def test_nested_csv_and_txt_copies_are_not_double_counted():
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        archive.writestr("CE 10000.txt", "a")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as archive:
        archive.writestr("TXT.zip", inner.getvalue())
        archive.writestr("CSV.zip", b"invalid duplicate representation")
    assert option_members(outer.getvalue()) == [("CE 10000.txt", b"a")]


def test_bad_option_rows_are_missing_not_repaired_and_spot_zero_volume_is_valid():
    raw = (
        b"CE 10000,2017/01/02,09:16,10,11,9,10,75\n"
        b"CE 10000,2017/01/02,09:17,10,11,9,20,75\n"
        b"CE 10000,2017/01/02,15:30,10,11,9,20,0\n"
    )
    frame = read_frame(io.BytesIO(raw), option=True)
    assert len(frame) == 1
    assert frame.attrs["invalid_rows_removed"] == 1
    assert frame.attrs["zero_volume_rows_removed"] == 1
    spot = read_frame(io.BytesIO(b"NIFTY,2019/01/02,09:16,10,11,9,10,0,0\n"))
    assert len(spot) == 1


def test_isolated_orb_replay_restores_environment_on_failure(monkeypatch, tmp_path):
    import nifty_scalper_bot.backtesting.strategy_research as research

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("ORB_TARGET_RR", "1.8")
    monkeypatch.setattr(research, "load_archive", lambda directory: ({}, {}, "digest"))
    monkeypatch.setattr(research, "get_settings", lambda: SimpleNamespace(elite=None))

    def fail(*args, **kwargs):
        raise ValueError("failed replay")

    monkeypatch.setattr(research, "_scenario", fail)
    with pytest.raises(ValueError, match="failed replay"):
        research.run_orb_session_research(
            tmp_path, overrides={"ORB_TARGET_RR": "2.5"}, slippage_bps=10
        )
    import os

    assert os.environ["ORB_TARGET_RR"] == "1.8"
    with pytest.raises(ValueError, match="not_orb"):
        research.run_orb_session_research(
            tmp_path, overrides={"RISK_MAX_DAILY_LOSS": "0"}, slippage_bps=10
        )


def test_compact_context_preserves_actual_orb_trades(monkeypatch, tmp_path):
    from nifty_scalper_bot.backtesting.strategy_research import (
        _scenario,
        load_archive,
    )
    from nifty_scalper_bot.config.settings import get_settings

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("STRATEGY_MODE", "directional_scalp")
    monkeypatch.setenv("ORB_ENABLED", "true")
    start = datetime.fromisoformat("2017-01-02T09:15:00+05:30")
    directory = tmp_path / "candles"
    directory.mkdir()
    for kind, symbol in (
        ("EQ", "NSE:NIFTY 50"),
        ("FUT", "NFO:NIFTY_F1_CONTEXT"),
        ("CE", "NFO:NIFTY2017012510000CE"),
        ("PE", "NFO:NIFTY2017012510000PE"),
    ):
        rows = []
        for minute in range(45):
            if kind in {"EQ", "FUT"}:
                # A trending opening range stays inside window-scaled ATR
                # bounds; the first post-range bar is a momentum breakout.
                if minute < 15:
                    price = 100 + minute * 0.25
                    opening = price
                    high, low = price + 0.3, price - 0.3
                else:
                    price = 104.4 + (minute - 15) * 0.1
                    opening = 103.6 if minute == 15 else price
                    high, low = max(price, opening) + 0.2, min(price, opening) - 0.2
                volume = 5000 if minute == 15 else 1000
            else:
                price = 100 + max(0, minute - 15) * 0.3
                opening, high, low, volume = price, price + 0.1, price - 0.1, 750
            rows.append(
                [
                    (start + timedelta(minutes=minute)).isoformat(),
                    opening,
                    high,
                    low,
                    price,
                    volume,
                ]
            )
        (directory / f"{kind}.json").write_text(
            json.dumps(
                {
                    "symbol": symbol,
                    "timestamp_convention": "bar_start",
                    "instrument": {
                        "name": "NIFTY",
                        "instrument_type": kind,
                        "expiry": "2017-01-25",
                        "lot_size": 75,
                    },
                    "candles": rows,
                }
            )
        )
    histories, instruments, _ = load_archive(tmp_path)
    baseline = _scenario(
        histories, instruments, get_settings().elite, 0, components={"ORBPro"}
    )["strategies"]["ORBPro"]
    compact = _scenario(
        histories,
        instruments,
        get_settings().elite,
        0,
        components={"ORBPro"},
        compact_orb_context=True,
    )["strategies"]["ORBPro"]
    assert compact["metrics"] == baseline["metrics"]
    assert len(compact["trades"]) == len(baseline["trades"])
    assert baseline["trades"], (
        "ORB full/compact parity fixture produced zero trades: matching two "
        "empty ledgers is not a meaningful execution-parity test"
    )

    economic_fields = (
        "entry_time",
        "entry_price",
        "stop_loss",
        "take_profit",
        "quantity",
        "symbol",
        "exit_time",
        "exit_price",
        "exit_reason",
        "gross_pnl",
        "fees",
        "net_pnl",
    )
    assert [
        {field: trade[field] for field in economic_fields}
        for trade in compact["trades"]
    ] == [
        {field: trade[field] for field in economic_fields}
        for trade in baseline["trades"]
    ]
    compact_reasons = set(compact["trades"][0]["setup_reasons"])
    baseline_reasons = set(baseline["trades"][0]["setup_reasons"])
    assert "underlying_direction_alignment" in compact_reasons
    assert "futures_vwap_slope_alignment" in compact_reasons
    assert baseline_reasons <= compact_reasons

    first = baseline["trades"][0]
    entry_time = datetime.fromisoformat(first["entry_time"])
    history = histories[first["symbol"]]
    missing_time = entry_time + timedelta(minutes=1)
    removed = history.pop(missing_time)
    strict = _scenario(
        histories,
        instruments,
        get_settings().elite,
        0,
        components={"ORBPro"},
        compact_orb_context=True,
        strict_liquidity=True,
    )["strategies"]["ORBPro"]
    assert strict["metrics"]["trade_count"] == 0
    assert strict["data_quality"]["unresolved_exit_count"] == 1
    unresolved_reason = strict["unresolved_trades"][0]["unresolved_reason"]
    assert unresolved_reason == "history_gap_unresolved"
    stress_reasons = strict["worst_case_stress_exit_reasons"]
    assert stress_reasons["unpriced_gap_full_premium_stress"] == 1
    assert strict["worst_case_stress_trades"][0]["exit_price"] == 0.01
    history[missing_time] = removed
    history[entry_time]["volume"] = 0
    strict = _scenario(
        histories,
        instruments,
        get_settings().elite,
        0,
        components={"ORBPro"},
        compact_orb_context=True,
        strict_liquidity=True,
    )["strategies"]["ORBPro"]
    assert strict["no_vote_reasons"]["next_minute_has_no_trades"] == 1
    assert strict["metrics"]["trade_count"] == 0


def test_lifecycle_proxy_ratchets_stop_from_completed_bar_only():
    from nifty_scalper_bot.backtesting.strategy_research import (
        _apply_bar_lifecycle_proxy,
    )

    opened = datetime(2026, 1, 5, 10, 0)
    position = {
        "entry_time": opened,
        "entry_price": 100.0,
        "stop_loss": 95.0,
        "initial_stop_loss": 95.0,
        "take_profit": 112.5,
        "quantity": 75,
        "high_water": 100.0,
        "trail_updates": 0,
    }
    bar = {
        "timestamp": opened + timedelta(minutes=5),
        "open": 104.0,
        "high": 110.0,
        "low": 103.0,
        "close": 109.0,
        "volume": 100.0,
    }
    changed = _apply_bar_lifecycle_proxy(position, bar, prior_atr=2.0)
    assert changed is True
    assert position["stop_loss"] > 100.0
    assert position["stop_loss"] < bar["high"]
    assert position["trail_updates"] == 1


def test_lifecycle_time_stop_matches_12_minute_half_r_progress_rule():
    from nifty_scalper_bot.backtesting.strategy_research import (
        _bar_lifecycle_time_stop_due,
    )

    opened = datetime(2026, 1, 5, 10, 0)
    position = {
        "entry_time": opened,
        "entry_price": 100.0,
        "stop_loss": 95.0,
        "initial_stop_loss": 95.0,
        "take_profit": 112.5,
        "quantity": 75,
        "high_water": 102.0,
        "trail_updates": 0,
    }
    assert (
        _bar_lifecycle_time_stop_due(position, opened + timedelta(minutes=11)) is False
    )
    assert (
        _bar_lifecycle_time_stop_due(position, opened + timedelta(minutes=12)) is True
    )
    position["high_water"] = 102.5
    assert (
        _bar_lifecycle_time_stop_due(position, opened + timedelta(minutes=12)) is False
    )
