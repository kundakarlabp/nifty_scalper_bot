from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

from nifty_scalper_bot.journal.trade_ledger import (
    ensure_trade_ledger_schema,
    materialize_trade_events,
)

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "reporting"
    / "analyze_completed_trades.py"
)
spec = importlib.util.spec_from_file_location("analyze_completed_trades", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_build_analysis_emits_research_cohorts_without_fabricated_facts() -> None:
    report = module.build_analysis([], block_size=20, components=())
    assert report["realized_post_cost_evidence"] == {
        "by_strategy": [],
        "by_setup": [],
        "by_regime": [],
        "by_confirmation_type": [],
        "by_entry_hour_ist": [],
        "by_days_to_expiry": [],
        "by_target_adjustment": [],
        "by_exit_reason": [],
    }
    assert report["parameter_change"]["allowed"] is False


def test_build_analysis_emits_post_cost_attribution_groups() -> None:
    outcome = {
        "cost_source": "broker_virtual_contract_note",
        "effective_costs": {"total": 20.0},
        "strategy_key": "vwap_pro",
        "strategy_role": "trigger",
        "signal_family": "directional_trigger",
        "setup_name": "continuation_pullback",
        "regime": "TREND",
        "approval_path": "single_trigger_context_confirmed",
        "direction_contract": {"passed": True},
        "setup_contract": {"passed": True},
        "confirmation_contract": {"passed": True},
        "confirming_trigger_strategies": ["VWAPPro"],
        "context_confirmation_strategies": ["OrderFlow"],
    }
    row = {
        "trade_id": "t1",
        "closed_at": 1.0,
        "strategy": "VWAPPro",
        "gross_pnl": 100.0,
        "estimated_costs": 20.0,
        "net_pnl": 80.0,
        "ledger_complete": True,
        "state": "CLOSED",
        "exit_reason": "TARGET",
        "outcome": outcome,
    }

    report = module.build_analysis([row], block_size=20, components=("VWAPPro",))

    assert report["attribution"]["ready"] is True
    assert report["attribution"]["groups"] == [
        {
            "regime": "TREND",
            "setup_name": "continuation_pullback",
            "confirmation_type": "single_trigger_context_confirmed",
            "summary": {
                "trade_count": 1,
                "gross_pnl": 100.0,
                "estimated_costs": 20.0,
                "effective_costs": 20.0,
                "broker_cost_trade_count": 1,
                "net_pnl": 80.0,
                "expectancy": 80.0,
                "win_rate": 1.0,
                "average_win": 80.0,
                "average_loss": 0.0,
                "profit_factor": None,
                "max_drawdown": 0.0,
            },
        }
    ]


def test_build_analysis_emits_repeatable_realized_post_cost_evidence() -> None:
    outcome = {
        "cost_source": "broker_virtual_contract_note",
        "effective_costs": {"total": 20.0},
        "setup_name": "breakout_retest",
        "r_multiple": 0.8,
        "mfe_r": 1.2,
        "mae_r": 0.25,
    }
    row = {
        "trade_id": "e1",
        "closed_at": 1.0,
        "strategy": "ORBPro",
        "gross_pnl": 100.0,
        "estimated_costs": 20.0,
        "net_pnl": 80.0,
        "ledger_complete": True,
        "state": "CLOSED",
        "exit_reason": "TARGET",
        "outcome": outcome,
    }

    report = module.build_analysis([row], block_size=20, components=("ORBPro",))

    assert report["realized_post_cost_evidence"]["by_strategy"][0] == {
        "dimension": "strategy",
        "value": "ORBPro",
        "trade_count": 1,
        "net_expectancy": 80.0,
        "net_expectancy_ci_lower": 80.0,
        "net_expectancy_ci_upper": 80.0,
        "mean_r_multiple": 0.8,
        "mean_mfe_r": 1.2,
        "mean_mae_r": 0.25,
        "mean_mfe_capture_ratio": 0.666667,
    }
    assert (
        report["realized_post_cost_evidence"]["by_setup"][0]["value"]
        == "breakout_retest"
    )
    exit_reason = report["realized_post_cost_evidence"]["by_exit_reason"][0]
    assert exit_reason["value"] == "TARGET"


def test_dsr_requires_full_r_multiple_coverage_across_completed_trades() -> None:
    """A selected three-trade sample must not hide a fourth missing outcome."""
    rows = []
    for index, r_multiple in enumerate((0.8, -0.3, 1.4, None), start=1):
        outcome = {
            "cost_source": "broker_virtual_contract_note",
            "effective_costs": {"total": 20.0},
        }
        if r_multiple is not None:
            outcome["r_multiple"] = r_multiple
        rows.append(
            {
                "trade_id": f"dsr-{index}",
                "closed_at": float(index),
                "strategy": "VWAPPro",
                "gross_pnl": float(index * 10),
                "estimated_costs": 20.0,
                "net_pnl": float(index * 10 - 20),
                "ledger_complete": True,
                "state": "CLOSED",
                "exit_reason": "TARGET",
                "outcome": outcome,
            }
        )

    partial = module.build_analysis(
        rows, block_size=20, components=(), selection_trials=2
    )
    assert partial["overall_post_cost"]["trade_count"] == 4
    assert partial["r_multiple_coverage"] == {
        "finite_observations": 3,
        "canonical_completed_trades": 4,
        "coverage_fraction": 0.75,
    }
    assert partial["deflated_sharpe"] == {
        "ready": False,
        "reason": "incomplete_r_multiple_coverage",
        "observations": 3,
        "required_observations": 4,
    }

    rows[-1]["outcome"]["r_multiple"] = -0.5
    complete = module.build_analysis(
        rows, block_size=20, components=(), selection_trials=2
    )
    assert complete["r_multiple_coverage"]["coverage_fraction"] == 1.0
    assert complete["deflated_sharpe"]["ready"] is True
    assert complete["deflated_sharpe"]["observations"] == 4


def test_cli_reports_all_historical_states_without_claiming_open_broker_orders(
    tmp_path, capsys
) -> None:
    database = tmp_path / "journal.db"
    with sqlite3.connect(database) as conn:
        ensure_trade_ledger_schema(conn)
        materialize_trade_events(
            conn,
            [
                {
                    "trade_id": "old-submission",
                    "event_name": "order.acknowledged",
                    "timestamp": 1.0,
                    "build_sha": "a" * 40,
                },
                {
                    "trade_id": "old-fill",
                    "event_name": "entry.filled",
                    "timestamp": 2.0,
                    "build_sha": "a" * 40,
                },
            ],
        )

    assert module.main(["--trades-db", str(database)]) == 0
    result = json.loads(capsys.readouterr().out)
    integrity = result["ledger_integrity"]
    assert integrity["total_ledger_rows"] == 2
    assert integrity["completed_closed_rows"] == 0
    assert integrity["nonclosed_historical_rows"] == 2
    assert integrity["state_counts"] == {"ENTRY_FILLED": 1, "ENTRY_SUBMITTED": 1}
    assert integrity["live_open_positions_inferred"] is False
    assert integrity["broker_reconciled"] is False
    assert result["overall_post_cost"]["trade_count"] == 0


def test_cli_broker_tradebook_audit_requires_explicit_csv(tmp_path, capsys) -> None:
    database = tmp_path / "journal.db"
    with sqlite3.connect(database) as conn:
        ensure_trade_ledger_schema(conn)
    assert module.main(["--trades-db", str(database)]) == 0
    absent = json.loads(capsys.readouterr().out)
    assert absent["broker_tradebook_reconciliation"]["ready"] is False

    csv_path = tmp_path / "broker_trades.csv"
    csv_path.write_text(
        "trade_id,order_id,tradingsymbol,transaction_type,quantity,average_price\n"
        "k1,broker-entry,NIFTYCE,BUY,65,100\n",
        encoding="utf-8",
    )
    assert (
        module.main(
            ["--trades-db", str(database), "--broker-trades-csv", str(csv_path)]
        )
        == 0
    )
    present = json.loads(capsys.readouterr().out)
    evidence = present["broker_tradebook_reconciliation"]
    assert evidence["broker_tradebook_fill_rows"] == 1
    assert evidence["completed_ledger_rows"] == 0
    assert evidence["unreferenced_broker_order_count"] == 1
    assert evidence["final_net_pnl_broker_reconciled"] is False


def test_range_vwap_completed_analysis_filters_other_strategies() -> None:
    def row(trade_id: str, strategy: str, amount: float) -> dict:
        return {
            "trade_id": trade_id,
            "closed_at": 100.0 if trade_id == "range" else 200.0,
            "strategy": strategy,
            "gross_pnl": amount + 20.0,
            "estimated_costs": 20.0,
            "net_pnl": amount,
            "ledger_complete": True,
            "state": "CLOSED",
            "exit_reason": "TARGET",
            "entry_price": 100.0,
            "exit_price": 110.0,
            "quantity": 65,
            "outcome": {
                "cost_source": "broker_virtual_contract_note",
                "effective_costs": {"total": 20.0},
            },
        }

    rows = [
        row("range", "RangeVWAPReclaim", 630.0),
        row("orb", "ORBPro", -80.0),
    ]
    selected = module.build_analysis(
        rows,
        block_size=20,
        components=(),
        strategy="range_vwap_reclaim",
    )
    assert selected["dataset"]["strategy_filter"] == "range_vwap_reclaim"
    assert selected["dataset"]["canonical_completed_trades"] == 1
    assert selected["overall_post_cost"]["net_pnl"] == 630.0
    stress = module.range_vwap_slippage_stress(rows)
    assert stress["ready"] is True
    assert stress["option_profitability_proven"] is False
    assert [row["extra_slippage_bps_each_side"] for row in stress["scenarios"]] == [
        10,
        25,
        50,
    ]
    assert stress["scenarios"][0]["net_pnl"] == 616.35
    assert stress["scenarios"][2]["net_pnl"] < stress["scenarios"][0]["net_pnl"]


def test_range_stress_abstains_on_missing_or_estimated_evidence() -> None:
    assert module.range_vwap_slippage_stress([])["ready"] is False
    row = {
        "trade_id": "r1",
        "closed_at": 1.0,
        "strategy": "RangeVWAPReclaim",
        "gross_pnl": 60.0,
        "estimated_costs": 20.0,
        "net_pnl": 40.0,
        "state": "CLOSED",
        "ledger_complete": True,
        "outcome": {
            "cost_source": "broker_virtual_contract_note",
            "effective_costs": {"total": 20.0},
        },
    }
    assert (
        module.range_vwap_slippage_stress([row])["reason"]
        == "premium_or_quantity_missing"
    )
    row.update(entry_price=100.0, exit_price=102.0, quantity=65)
    row["outcome"] = {"cost_source": "estimated_model"}
    assert (
        module.range_vwap_slippage_stress([row], allow_estimated_costs=True)["reason"]
        == "premium_or_broker_cost_unverified"
    )


def test_strategy_cli_with_no_range_trades_does_not_infer_returns(
    tmp_path, capsys
) -> None:
    database = tmp_path / "empty.db"
    with sqlite3.connect(database) as conn:
        ensure_trade_ledger_schema(conn)
    assert (
        module.main(
            [
                "--trades-db",
                str(database),
                "--strategy",
                "range_vwap_reclaim",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["overall_post_cost"]["trade_count"] == 0
    assert report["range_vwap_slippage_stress"]["ready"] is False
    assert report["range_vwap_slippage_stress"]["scenarios"] == []
    calibration = report["range_vwap_execution_calibration"]
    assert calibration["ready_for_research_calibration"] is False
    assert calibration["paired_measured_quote_fill_trades"] == 0
    transition = report["range_vwap_transition_economics"]
    assert transition["completed_range_trades"] == 0
    assert transition["cohorts"] == []
    assert not transition["live_filter_or_parameter_promotion_allowed"]
    assert report["parameter_change"]["allowed"] is False


def test_range_calibration_requires_paired_quotes_and_sessions() -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    start = datetime(2026, 11, 1, 13, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    rows = []
    for i in range(30):
        closed_at = start + timedelta(days=i // 3)
        rows.append(
            {
                "trade_id": f"range-{i}",
                "closed_at": closed_at.timestamp(),
                "strategy": "RangeVWAPReclaim",
                "state": "CLOSED",
                "ledger_complete": True,
                "gross_pnl": 45.0,
                "estimated_costs": 20.0,
                "net_pnl": 25.0,
                "execution_quality": {
                    "entry_slippage_bps": 10.0 + i % 3,
                    "exit_slippage_bps": 20.0 + i % 3,
                    "entry_quote_ask": 101.0,
                    "exit_quote_bid": 103.0,
                    "exit_quote_age_ms": 90.0,
                    "exit_quote_evidence_source": "cached_bid_observation",
                },
                "outcome": {
                    "cost_source": "broker_virtual_contract_note",
                    "effective_costs": {"total": 20.0},
                },
            }
        )

    calibrated = module.range_vwap_execution_calibration(rows)
    assert calibrated["ready_for_research_calibration"] is True
    assert calibrated["completed_range_trades"] == 30
    assert calibrated["independent_trading_sessions"] == 10
    assert calibrated["paired_coverage_fraction"] == 1.0
    assert calibrated["entry_adverse_slippage_median_bps"] == 11.0
    assert calibrated["exit_adverse_slippage_median_bps"] == 21.0
    assert calibrated["live_parameter_change_allowed"] is False

    # Missing a contemporaneous exit quote cannot count as paired evidence.
    rows[0]["execution_quality"]["exit_quote_evidence_source"] = "unavailable"
    incomplete = module.range_vwap_execution_calibration(rows)
    assert incomplete["paired_measured_quote_fill_trades"] == 29
    assert incomplete["ready_for_research_calibration"] is False


def test_range_transition_economics_requires_causal_broker_costed_evidence() -> None:
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    start = datetime(2026, 10, 1, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    rows = []
    for i in range(20):
        rows.append(
            {
                "trade_id": f"risk-{i}",
                "closed_at": (start + timedelta(days=i)).timestamp(),
                "strategy": "RangeVWAPReclaim",
                "gross_pnl": 40.0,
                "estimated_costs": 20.0,
                "net_pnl": 20.0,
                "state": "CLOSED",
                "ledger_complete": True,
                "outcome": {
                    "cost_source": "broker_virtual_contract_note",
                    "effective_costs": {"total": 20.0},
                    "range_structure": {
                        "prior_5m_to_14m_true_range_ratio": 1.25,
                        "prior_5m_directional_efficiency": 0.3,
                        "directional_efficiency": 0.2,
                    },
                    "option_cost_risk": {
                        "target_net_reward_after_costs": 150.0,
                        "worst_stop_loss_including_costs": 600.0,
                    },
                },
            }
        )
    report = module.range_vwap_transition_economics(rows)
    assert report["completed_range_trades"] == 20
    assert report["trades_with_causal_volatility_and_economic_provenance"] == 20
    cohort = report["cohorts"][0]
    assert cohort["preentry_volatility_cohort"] == "recent_true_range_expansion"
    assert cohort["recent_directional_pressure_rising_fraction"] == 1.0
    assert cohort["modeled_target_net_reward_mean"] == 150.0
    assert cohort["realized_net_expectancy"] == 20.0
    assert cohort["independent_sessions"] == 20
    assert cohort["research_sample_sufficient"] is True
    assert not report["live_filter_or_parameter_promotion_allowed"]

    rows[0]["outcome"]["range_structure"].pop("prior_5m_to_14m_true_range_ratio")
    incomplete = module.range_vwap_transition_economics(rows)
    assert incomplete["completed_range_trades"] == 20
    assert incomplete["trades_with_causal_volatility_and_economic_provenance"] == 19
    assert incomplete["cohorts"][0]["research_sample_sufficient"] is False


def test_cli_entry_timing_matches_filled_order_not_first_attempt(tmp_path, capsys):
    database = tmp_path / "journal.db"
    with sqlite3.connect(database) as conn:
        ensure_trade_ledger_schema(conn)
        conn.execute(
            "CREATE TABLE trade_events (id INTEGER PRIMARY KEY, timestamp REAL, "
            "event_type TEXT, event_name TEXT, symbol TEXT, side TEXT, order_id TEXT, "
            "trade_id TEXT, signal_id TEXT, trace_id TEXT, strategy TEXT, "
            "reason_code TEXT, build_sha TEXT, meta_json TEXT)"
        )

        def event(name, ts, order, trade="same-trade", decision=None, symbol="NIFTYCE"):
            conn.execute(
                "INSERT INTO trade_events (timestamp,event_name,symbol,order_id,"
                "trade_id,meta_json) VALUES (?,?,?,?,?,?)",
                (ts, name, symbol, order, trade, json.dumps({"decision_ts": decision})),
            )

        # The earlier attempt has no recorded fill. Do not use its timestamps.
        event("order.acknowledged", 100.5, "old")
        event("bracket.registered", 100.7, "old", decision=100)
        event("order.acknowledged", 200.5, "filled")
        event("bracket.registered", 200.7, "filled", decision=200)
        event("entry.filled", 201.5, "filled")
        event("entry.filled", 201.8, "filled")  # duplicate/partial observation
        event("candidate.approved", 202, None)  # post-fill, not decision time
        # Different order's ack or decision must never rescue an incomplete fill.
        event("entry.filled", 206, "missing", trade="other")
        event("order.acknowledged", 205, "wrong", trade="other")
        event("bracket.registered", 205.5, "wrong", trade="other", decision=205)
        # Bad decision order and conflicting registration evidence stay unknown.
        event("order.acknowledged", 300.5, "future", trade="future")
        event("bracket.registered", 300.7, "future", trade="future", decision=302)
        event("entry.filled", 301.5, "future", trade="future")
        event("order.acknowledged", 400.5, "conflict", trade="conflict")
        event("bracket.registered", 400.7, "conflict", trade="conflict", decision=400)
        event("bracket.registered", 400.8, "conflict", trade="conflict", decision=399)
        event("entry.filled", 401.5, "conflict", trade="conflict")
        event("entry.filled", 500, None, trade="no-order")
        # An order ID cannot join inconsistent trade or symbol identities.
        event("order.acknowledged", 600.5, "identity", trade="identity")
        event("bracket.registered", 600.7, "identity", trade="identity", decision=600)
        event("entry.filled", 601.5, "identity", trade="identity", symbol="NIFTYPE")
        # Acknowledgement after the observed fill is not causal coverage.
        event("bracket.registered", 700.5, "late", trade="late", decision=700)
        event("entry.filled", 701, "late", trade="late")
        event("order.acknowledged", 702, "late", trade="late")
    assert module.main(["--trades-db", str(database)]) == 0
    timing = json.loads(capsys.readouterr().out)["exact_order_entry_timing"]
    assert timing["observed_filled_orders"] == 6
    assert timing["missing_identity_fill_rows"] == 1
    assert timing["matched_orders"] == 1
    assert timing["median_decision_to_observed_fill_seconds"] == 1.5
    assert timing["median_ack_to_observed_fill_seconds"] == 1.0
    assert timing["unmatched_reasons"] == {
        "incomplete_causal_attempt": 3,
        "conflicting_decisions": 1,
        "conflicting_order_identity": 1,
    }
    assert timing["signal_birth_inferred"] is False
