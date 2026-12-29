"""Regression for Trend and Range VWAP, full-depth books and session reporting."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

from scripts.reporting.rejected_setup_forward_markout import load_archive_quotes

from nifty_scalper_bot.infra.market_research_report import (
    _cost_model,
    _parity_summary,
    _sampled_markouts,
    _session_decision_rows,
    build_session_research_report,
    research_report_log_lines,
)
from nifty_scalper_bot.storage.replay_archive import ReplayArchive

CONTRACT = "NFO:NIFTY26N0323700CE"
OTHER = "NFO:NIFTY26N0323700PE"
DECISION = datetime(2026, 11, 3, 6, 0, tzinfo=timezone.utc)


def _session(tmp_path):
    archive = ReplayArchive(tmp_path / "replay_archive")
    initial = DECISION - timedelta(seconds=2)
    archive.record("snapshot", {"basket": {"selected_ce": CONTRACT}}, initial)
    for sec in (-1, 1, 20, 40, 59, 90, 120, 150, 179, 210, 240, 270, 299):
        quote = {
            "symbol": CONTRACT,
            "source": "ws_full",
            "depth_available": True,
            "tradable_quote": True,
            "bid": 99.0 + sec / 10.0,
            "ask": 100.0 + sec / 10.0,
        }
        archive.record("tick", quote, DECISION + timedelta(seconds=sec))
    # Never let a REST quote contaminate the exchange-side markout.
    archive.record(
        "tick",
        {
            "symbol": CONTRACT,
            "source": "rest",
            "depth_available": True,
            "tradable_quote": True,
            "bid": 999,
            "ask": 1000,
        },
        DECISION + timedelta(seconds=300),
    )
    archive.close()
    return tmp_path / "replay_archive" / "2026-11-03.jsonl", archive.run_id


def _journal() -> str:
    fields = {
        "v": 1,
        "decision_at": DECISION.isoformat(),
        "evaluation_minute": DECISION.isoformat(),
        "strategy": "SMC",
        "symbol": CONTRACT,
        "reason": "underlying_no_liquidity_sweep",
    }
    parity = {
        "v": 1,
        "checked_at": DECISION.isoformat(),
        "indicator_minute": DECISION.isoformat(),
        "symbol": CONTRACT,
        "status": "same_minute_volume_match",
    }
    return (
        f"RESEARCH_STRATEGY_REJECTION {json.dumps(fields)}\n"
        f"OPTION_COMPLETED_VOLUME_PARITY {json.dumps(parity)}"
    )


def test_full_depth_ws_source_is_retained_but_rest_is_excluded(tmp_path) -> None:
    path, _run = _session(tmp_path)
    quotes, fingerprint, count = load_archive_quotes(path)
    assert len(fingerprint) == 64
    assert count == 13
    assert set(quotes) == {CONTRACT}
    assert max(row[1] for row in quotes[CONTRACT]) < 999


def test_report_uses_exact_contract_and_five_forward_horizons(tmp_path) -> None:
    path, _run = _session(tmp_path)
    destination = tmp_path / "research" / "markouts.json"
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=_journal(),
        replay_path=path,
        trade_db=tmp_path / "not_present.db",
        output_path=destination,
    )
    assert report["status"] == "analysed"
    assert report["tradable_ws_quote_ticks"] == 13
    assert report["volume_parity"]["positive_volume_matches"] == 1
    assert [o["horizon_seconds"] for o in report["sampled_observations"]] == [
        60,
        180,
        300,
        600,
        900,
    ]
    assert all(o["markout"] for o in report["sampled_observations"][:3])
    assert all(o["markout"] is None for o in report["sampled_observations"][3:])
    assert all(
        o["cost_adjusted"] is None for o in report["sampled_observations"]
    )  # Sparse archived books must not support an MAE or net-P&L claim.
    assert all(
        o["independent_structural_setup"] is False
        for o in report["sampled_observations"]
    )
    assert report["eligible_for_entry_filter_change"] is False
    persisted = json.loads(destination.read_text())
    assert persisted["replay_sha256"] == report["replay_sha256"]
    lines = research_report_log_lines(report)
    assert lines[0].startswith("RESEARCH_SESSION_EVIDENCE ")
    assert any(line.startswith("RESEARCH_MARKOUT_STRATUM ") for line in lines)
    assert "canonical_trade_db_missing" == report["structural_data_blocker"]


def test_integrity_failure_never_claims_markouts(tmp_path) -> None:
    path, run_id = _session(tmp_path)
    sidecar = path.parent / f"{run_id}.integrity.json"
    evidence = json.loads(sidecar.read_text())
    evidence["dropped"] = 1
    sidecar.write_text(json.dumps(evidence))
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=_journal(),
        replay_path=path,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "unavailable.json",
    )
    assert report["status"] == "unavailable"
    assert report["blocker"] == "replay_capture_incomplete"
    assert report["sampled_observations"] == []
    assert report["eligible_for_entry_filter_change"] is False


def test_zero_parity_samples_never_qualify_as_verified() -> None:
    rows = [
        {
            "symbol": CONTRACT,
            "indicator_minute": DECISION.isoformat(),
            "status": "zero_volume_match_unverified",
        },
        {
            "symbol": OTHER,
            "indicator_minute": DECISION.isoformat(),
            "status": "same_minute_volume_mismatch",
        },
    ]
    summary = _parity_summary(rows)
    assert summary["observations"] == 2
    assert summary["positive_volume_matches"] == 0
    assert summary["verified_fraction_of_observed"] == 0


def test_parity_summary_preserves_lagged_common_minute_evidence() -> None:
    rows = [
        {
            "symbol": CONTRACT,
            "indicator_minute": DECISION.isoformat(),
            "status": "same_minute_volume_match",
            "latest_sources_aligned": False,
        },
        {
            "symbol": OTHER,
            "indicator_minute": DECISION.isoformat(),
            "status": "same_minute_volume_match",
            "latest_sources_aligned": True,
        },
    ]
    summary = _parity_summary(rows)
    assert summary["positive_volume_matches"] == 2
    assert summary["latest_source_unaligned_observations"] == 1
    assert summary["latest_aligned_positive_matches"] == 1


def test_sampled_regime_denials_separate_causal_shadow_candidates() -> None:
    records = []
    for index, (candidate, age) in enumerate(
        (("TREND", 60), (None, 60), ("TREND", 240), ("TREND", -60))
    ):
        instant = DECISION + timedelta(minutes=index)
        records.append(
            {
                "strategy": "VWAPPro",
                "symbol": CONTRACT,
                "decision_at": instant.isoformat(),
                "evaluation_minute": instant.isoformat(),
                "reason": "strategy_regime_ineligible",
                "context": {
                    "regime": "volatile",
                    "regime_raw": "volatile",
                    "regime_gate_allowed": True,
                    "regime_shadow_transition_v2": candidate,
                    "regime_shadow_bar_timestamp": instant.timestamp() - age,
                },
            }
        )
    observations, strata = _sampled_markouts(records, {})
    first_horizon = [row for row in observations if row["horizon_seconds"] == 60]
    assert [row["regime_shadow_candidate"] for row in first_horizon] == [
        "TREND",
        "NONE",
        "UNAVAILABLE",
        "UNAVAILABLE",
    ]
    groups = {
        row["regime_shadow_candidate"]: row["sampled_minutes"]
        for row in strata
        if row["horizon_seconds"] == 60
    }
    assert groups == {"TREND": 1, "NONE": 1, "UNAVAILABLE": 2}


def test_range_rejections_without_quotes_remain_unscored() -> None:
    row = {
        "strategy": "RangeVWAPReclaim",
        "symbol": CONTRACT,
        "evaluation_minute": DECISION.isoformat(),
        "decision_at": DECISION.isoformat(),
        "reason": "reclaim_volume_weak",
    }
    samples, _ = _sampled_markouts([row, row], {})
    assert len(samples) == 5
    assert all(sample.get("cost_adjusted") is None for sample in samples)


def test_dense_replay_path_yields_five_cost_adjusted_horizons() -> None:
    import math

    at = DECISION.timestamp()
    quotes = {CONTRACT: [(at - 1.0, 100.0, 100.1)]}
    quotes[CONTRACT].extend(
        (at + second, 100.0 + 0.005 * second, 100.1 + 0.005 * second)
        for second in range(1, 901)
    )
    samples, strata = _sampled_markouts(
        [
            {
                "strategy": "SMC",
                "symbol": CONTRACT,
                "evaluation_minute": DECISION.isoformat(),
                "decision_at": DECISION.isoformat(),
                "reason": "underlying_no_liquidity_sweep",
                "context": {"selected_ce": CONTRACT, "vwap": 99.5},
            }
        ],
        quotes,
    )
    assert len(samples) == 5
    assert all(x["cost_adjusted"] is not None for x in samples)
    assert all(x["cost_adjusted"]["terminal"]["fees_rupees"] > 0 for x in samples)
    assert all(x["cost_adjusted"]["actual_stop_executed"] is None for x in samples)
    assert all(
        math.isfinite(x["cost_adjusted"]["terminal"]["net_rupees"]) for x in samples
    )
    assert all(g["cost_adjusted_labelled"] == 1 for g in strata)


def test_traded_contract_mismatch_blocks_counterfactual_markouts() -> None:
    at = DECISION.timestamp()
    rows = [(at - 1.0, 100.0, 100.1)]
    rows.extend((at + sec, 101.0, 101.1) for sec in range(1, 61))
    outcomes, _ = _sampled_markouts(
        [
            {
                "strategy": "VWAPPro",
                "symbol": CONTRACT,
                "evaluation_minute": DECISION.isoformat(),
                "decision_at": DECISION.isoformat(),
                "reason": "distance_outside_band",
                "context": {"selected_ce": OTHER},
            }
        ],
        {CONTRACT: rows},
    )
    assert all(row["markout"] is None for row in outcomes)
    assert all(
        row["label_status"] == "contract_not_selected_at_decision" for row in outcomes
    )


def test_trend_markout_matches_causal_lot_depth_and_phase(tmp_path) -> None:
    tape, _ = _range_excursion_session(tmp_path, catalog_lot=50)
    sample = {
        "v": 1,
        "strategy": "VWAPPro",
        "symbol": CONTRACT,
        "reason": "futures_slope_not_aligned",
        "decision_at": DECISION.isoformat(),
        "evaluation_minute": DECISION.isoformat(),
        "vwap_rebreak_evidence": {"status": "observed", "completed_rvol": 1.25},
        "context": {
            "selected_ce": CONTRACT,
            "is_selected_option": True,
            "tradable_quote": True,
            "quote_depth_valid": True,
            "bid": 99.99,
            "ask": 100.49,
        },
    }
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=f"RESEARCH_STRATEGY_REJECTION {json.dumps(sample)}",
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "trend.json",
    )
    assert report["status"] == "analysed"
    for row in report["sampled_observations"]:
        assert row["vwap_rebreak_evidence"] == sample["vwap_rebreak_evidence"]
        cost = row["cost_adjusted"]
        assert cost["quantity_units_assumed"] == 50
        assert cost["depth_quantity_verified"] is True
        assert cost["adverse_slippage_bps_per_side"] == 25
        assert cost["actual_stop_executed"] is None
    assert len(report["sampled_observations"]) == 5
    assert report["eligible_for_entry_filter_change"] is False


def test_trend_rejects_thin_latest_book_and_stops_at_first_break() -> None:
    at = DECISION.timestamp()
    ticks = [(at + i, 100.0, 100.1) for i in range(-2, 301)]
    path = [(*tick, 50, 50, "A") for tick in ticks]

    def labels(books, **changes):
        record = {
            "strategy": "VWAPPro",
            "symbol": CONTRACT,
            "decision_at": DECISION.isoformat(),
            "evaluation_minute": DECISION.isoformat(),
            "context": {
                "selected_ce": CONTRACT,
                "is_selected_option": True,
                "tradable_quote": True,
                "quote_depth_valid": True,
                "bid": 100.0,
                "ask": 100.1,
                **changes,
            },
        }
        samples, _ = _sampled_markouts(
            [record],
            {CONTRACT: ticks},
            books={CONTRACT: books},
            scope_lots={("A", CONTRACT): 50},
        )
        return [item["cost_adjusted"] is not None for item in samples]

    assert not any(labels(path, lot_size=65))
    assert not any(labels(path, ask=100.2))
    assert not any(labels(path, quote_depth_valid=False))
    assert not any(labels([]))
    path[100] = (*ticks[100], 50, 50, "B")
    assert labels(path) == [True, False, False, False, False]
    path[100] = (*ticks[100], 49, 50, "A")
    assert labels(path) == [True, False, False, False, False]
    path[2] = (*ticks[2], 50, 49, "A")
    assert not any(labels(path))


def test_spread_not_double_charged_for_ask_to_bid_quote_profit() -> None:
    modeled = _cost_model(
        {
            "entry_ask": 100.0,
            "terminal_bid": 102.0,
            "mae_markout_pct": -1.0,
            "mfe_markout_pct": 3.0,
        },
        quantity=65,
        adverse_slippage_bps=0,
    )
    assert modeled["terminal"]["gross_rupees"] == 130.0
    assert modeled["terminal"]["net_rupees"] < 130.0
    assert modeled["observed_mae"]["net_rupees"] < 0
    assert modeled["actual_stop_executed"] is None


def test_session_storage_default_budget_and_override(tmp_path, monkeypatch):
    from nifty_scalper_bot.infra.market_research_report import capture_storage_status

    for setting, expected in ((None, 1536), ("invalid", 1536), ("1024", 1024)):
        if setting is None:
            monkeypatch.delenv("REPLAY_CAPTURE_MAX_SESSION_MB", raising=False)
        else:
            monkeypatch.setenv("REPLAY_CAPTURE_MAX_SESSION_MB", setting)
        quality = capture_storage_status(DECISION.date(), directory=tmp_path)
        assert quality["requested_capacity_bytes"] == expected * 1024**2


def test_session_storage_flags_upstream_loss_and_reports_queue_lag(tmp_path):
    from nifty_scalper_bot.infra.market_research_report import capture_storage_status

    counters = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
    folder = tmp_path / "replay_archive"
    archive = ReplayArchive(folder, upstream_provider=lambda: dict(counters))
    archive.record("snapshot", {"basket": {}}, DECISION)
    archive.record("tick", {"symbol": CONTRACT, "ltp": 100}, DECISION)
    counters["coalesced"] = 1
    archive.close()
    quality = capture_storage_status(DECISION.date(), directory=folder)
    assert quality["upstream_lost_or_coalesced"] == 1
    assert quality["upstream_loss_by_source"] == {
        "dropped": 0,
        "coalesced": 1,
        "legacy_queue_dropped": 0,
    }
    assert quality["upstream_coalesced_by_priority"] == {}
    assert quality["upstream_coalesced_unattributed"] == 1
    assert quality["observed_loss_free"] is False
    assert "upstream_drop_or_coalescing" in quality["warnings"]
    assert quality["max_writer_queue_pending"] >= 1
    assert quality["max_writer_lag_ms"] >= 0


def test_session_storage_attributes_observed_coalescing_by_role(tmp_path):
    from nifty_scalper_bot.infra.market_research_report import capture_storage_status

    counters = {
        "dropped": 0,
        "coalesced": 0,
        "legacy_queue_dropped": 0,
        "coalesced_priority:selected_option": 0,
        "coalesced_priority:context_or_far": 0,
    }
    folder = tmp_path / "replay_archive"
    archive = ReplayArchive(folder, upstream_provider=lambda: dict(counters))
    archive.record("snapshot", {"basket": {}}, DECISION)
    archive.record("tick", {"symbol": CONTRACT, "ltp": 100}, DECISION)
    counters["coalesced"] = 3
    counters["coalesced_priority:selected_option"] = 1
    counters["coalesced_priority:context_or_far"] = 2
    archive.close()

    quality = capture_storage_status(DECISION.date(), directory=folder)
    assert quality["upstream_coalesced_by_priority"] == {
        "selected_option": 1,
        "context_or_far": 2,
    }
    assert quality["upstream_coalesced_unattributed"] == 0
    assert quality["observed_loss_free"] is False


def test_postmarket_emits_a_persisted_fidelity_failure_without_fabricating_quotes(
    tmp_path, monkeypatch
):
    from nifty_scalper_bot.config import paths
    from nifty_scalper_bot.infra.market_research_report import (
        run_postmarket_research,
    )

    monkeypatch.setattr(paths, "get_data_dir", lambda: tmp_path)
    path, _ = _session(tmp_path)
    assert path.is_file()
    result = run_postmarket_research(DECISION.date(), _journal())
    assert result["status"] == "analysed"
    # A bare-basket unit fixture is not a full production snapshot; the
    # strict quality audit must preserve its blocker independently of markouts.
    assert result["capture_fidelity"]["status"] == "unavailable"
    report_path = tmp_path / "research" / "fidelity" / "2026-11-03.json"
    assert json.loads(report_path.read_text())["archive_integrity_verified"] is False
    text = "\n".join(research_report_log_lines(result))
    assert "REPLAY_SESSION_FIDELITY " in text


def test_postmarket_changed_archive_hash_invalidates_counterfactuals(
    tmp_path, monkeypatch
) -> None:
    from nifty_scalper_bot.backtesting import replay_fidelity
    from nifty_scalper_bot.config import paths
    from nifty_scalper_bot.infra.market_research_report import (
        run_postmarket_research,
    )

    monkeypatch.setattr(paths, "get_data_dir", lambda: tmp_path)
    path, _ = _session(tmp_path)
    assert path.is_file()
    monkeypatch.setattr(
        replay_fidelity,
        "audit_session",
        lambda *_args, **_kwargs: {"capture_sha256": "0" * 64},
    )
    report = run_postmarket_research(DECISION.date(), _journal())
    assert report["status"] == "unavailable"
    assert report["blocker"] == "replay_archive_changed_between_passes"
    assert report["sampled_observations"] == []
    assert report["structural_outcomes"] == []
    assert report["eligible_for_entry_filter_change"] is False
    assert report["capture_fidelity"]["archive_integrity_verified"] is False
    persisted = json.loads(
        (tmp_path / "research" / "markouts" / "2026-11-03.json").read_text()
    )
    assert persisted["status"] == "unavailable"


def test_markouts_reject_tape_changed_during_excursion_pass(tmp_path, monkeypatch):
    from scripts.reporting import rejected_setup_forward_markout as markout

    path, _ = _session(tmp_path)
    original = markout.load_excursion_quote_paths

    def mutate_after_read(tape):
        result = original(tape)
        with tape.open("ab") as handle:
            handle.write(b"\n")
        return result

    monkeypatch.setattr(markout, "load_excursion_quote_paths", mutate_after_read)
    report = build_session_research_report(
        session_date=DECISION.date(),
        journal=_journal(),
        replay_path=path,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "changed.json",
    )
    assert report["status"] == "unavailable"
    assert report["blocker"] == "replay_archive_changed_between_passes"
    assert report["sampled_observations"] == []
    assert report["range_excursion_horizons"] == []
    assert report["eligible_for_entry_filter_change"] is False


def test_session_decisions_are_scoped_by_ist_midnight_not_utc() -> None:
    midnight_ist = datetime(2026, 11, 2, 18, 30, tzinfo=timezone.utc)
    end_ist = midnight_ist + timedelta(days=1)
    rows = [
        {"timestamp": (midnight_ist - timedelta(seconds=1)).timestamp()},
        {"timestamp": midnight_ist.timestamp()},
        {"timestamp": DECISION.timestamp()},
        {"timestamp": (end_ist - timedelta(seconds=1)).timestamp()},
        {"timestamp": end_ist.timestamp()},
        {"timestamp": None},
        {"timestamp": float("nan")},
    ]
    scoped = _session_decision_rows(rows, date(2026, 11, 3))
    assert scoped == rows[1:4]


def test_postmarket_excludes_other_day_trade_decisions_before_markouts(
    tmp_path, monkeypatch
) -> None:
    from nifty_scalper_bot.backtesting import setup_opportunity_analysis
    from nifty_scalper_bot.journal import trade_ledger

    replay_path, _run_id = _session(tmp_path)
    trade_db = tmp_path / "trades.db"
    trade_db.touch()
    decisions = [
        {"timestamp": (DECISION - timedelta(days=1)).timestamp()},
        {"timestamp": DECISION.timestamp()},
        {"timestamp": (DECISION + timedelta(days=1)).timestamp()},
    ]
    seen = []

    monkeypatch.setattr(
        trade_ledger, "load_candidate_decision_rows", lambda _path: decisions
    )

    def capture(rows):
        seen.extend(rows)
        return ()

    monkeypatch.setattr(
        setup_opportunity_analysis, "canonicalize_setup_opportunities", capture
    )
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=_journal(),
        replay_path=replay_path,
        trade_db=trade_db,
        output_path=tmp_path / "scope.json",
    )
    assert report["status"] == "analysed"
    assert seen == [decisions[1]]
    assert report["structural_decision_rows_scoped"] == 1
    assert report["structural_decision_rows_excluded_non_session"] == 2
    session_log = research_report_log_lines(report)[0]
    assert '"structural_decision_rows_scoped":1' in session_log
    assert '"structural_decision_rows_excluded_non_session":2' in session_log


def _range_excursion_session(
    tmp_path, *, bid_quantity: int = 65, catalog_lot: int | None = None
):
    future = "NFO:NIFTY26NOVFUT"
    archive = ReplayArchive(tmp_path / "replay_archive")
    archive.record(
        "snapshot",
        {
            "basket": {
                "selected_ce": CONTRACT,
                "selected_pe": OTHER,
                "futures_symbol": future,
                "token_by_symbol": {CONTRACT: 111, OTHER: 112, future: 113},
            },
            "instruments": [
                {
                    "exchange": "NFO",
                    "tradingsymbol": CONTRACT.split(":", 1)[1],
                    "instrument_token": 111,
                    "name": "NIFTY",
                    "instrument_type": "CE",
                    "lot_size": catalog_lot,
                }
            ],
        },
        DECISION - timedelta(seconds=2),
    )
    for second in [-1, *range(1, 901, 5)]:
        instant = DECISION + timedelta(seconds=second)
        archive.record(
            "tick",
            {
                "symbol": future,
                "instrument_token": 113,
                "source": "ws_full",
                "ltp": 25000.0 + 0.02 * second,
            },
            instant,
        )
        bid = 100.0 + 0.01 * second
        ask = bid + 0.5
        archive.record(
            "tick",
            {
                "symbol": CONTRACT,
                "instrument_token": 111,
                "source": "ws_full",
                "tradable_quote": True,
                "depth_available": True,
                "bid": bid,
                "ask": ask,
                "depth": {
                    "buy": [{"price": bid, "quantity": bid_quantity}],
                    "sell": [{"price": ask, "quantity": 75}],
                },
            },
            instant,
        )
    archive.close()
    first_bar = (DECISION - timedelta(minutes=1)).isoformat()
    identity = f"{future}:CE:{first_bar}"
    observation = {
        "v": 1,
        "decision_at": DECISION.isoformat(),
        "excursion_id": identity,
        "futures_symbol": future,
        "excursion_first_bar": first_bar,
        "side": "CE",
        "symbol": CONTRACT,
        "regime": "RANGE",
        "structural_qualified": False,
        "structural_reason": "session_rolling_center_disagree",
        "session_vwap": 25012.0,
        "rolling_center": 25030.0,
        "center_gap_atr": 1.5,
        "volatility_ratio": 1.2,
        "quote": {
            "bid": 99.99,
            "ask": 100.49,
            "lot_size": 65,
            "tradable": True,
        },
    }
    stage = {
        "v": 1,
        "decision_at": (DECISION + timedelta(milliseconds=150)).isoformat(),
        "excursion_id": identity,
        "reason": "session_rolling_center_disagree",
        "symbol": CONTRACT,
        "modeled_stop_risk": None,
        "modeled_net_rr": None,
    }
    journal = (
        f"RANGE_VWAP_EXCURSION_OBSERVED {json.dumps(observation)}\n"
        f"RANGE_VWAP_EXCURSION_DECISION {json.dumps(stage)}"
    )
    tape = tmp_path / "replay_archive" / "2026-11-03.jsonl"
    return tape, journal


def test_excursion_report_uses_full_lot_exact_token_books_and_futures(tmp_path) -> None:
    tape, journal = _range_excursion_session(tmp_path)
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "range_report.json",
    )
    assert report["status"] == "analysed"
    assert len(report["range_excursion_opportunities"]) == 1
    assert (
        report["cost_model_provenance"]["range_vwap_adverse_slippage_bps_per_side"]
        == 25.0
    )
    assert all(
        r["adverse_slippage_bps_per_side"] == 25.0
        for r in report["range_excursion_horizons"]
    )
    assert [r["horizon_seconds"] for r in report["range_excursion_horizons"]] == [
        300,
        600,
        900,
    ]
    assert all(
        row["observed_book_and_futures_complete"]
        for row in report["range_excursion_horizons"]
    )
    assert all(
        row["option_cost_adjusted"]["terminal"]["fees_rupees"] > 0
        for row in report["range_excursion_horizons"]
    )
    assert (
        report["range_excursion_horizons"][0]["futures_markout"][
            "signed_terminal_points"
        ]
        > 0
    )
    center = next(
        row
        for row in report["range_admission_comparisons"]
        if row["policy"] == "ignore_center_disagreement_only"
        and row["horizon_seconds"] == 300
    )
    assert center["unique_first_seen_excursions"] == 1
    assert center["full_lot_bid_futures_labelled"] == 1
    assert center["same_decision_cash_risk_unverified"] == 1
    assert center["verified_risk_and_observed_horizon"] == 0
    assert center["modeled_net_rupees_mean"] is None
    assert center["comparison_not_causal_or_promotable"] is True
    assert report["eligible_for_entry_filter_change"] is False
    assert json.loads((tmp_path / "range_report.json").read_text())[
        "range_excursion_opportunities"
    ]


def test_local_range_shadow_report_never_invents_risk(tmp_path) -> None:
    tape, journal = _range_excursion_session(tmp_path)
    observed, decision = journal.splitlines()
    prefix, payload = observed.split(" ", 1)
    row = json.loads(payload)
    row.update(
        regime="TREND",
        regime_raw="trend",
        regime_gate_allowed=True,
        local_range_candidate=True,
        local_range_session_vwap_setup=True,
        structural_qualified=True,
        structural_reason="qualified",
    )
    prefix_decision, payload_decision = decision.split(" ", 1)
    event = json.loads(payload_decision)
    event.update(
        reason="strategy_regime_ineligible",
        decision_at=row["decision_at"],
    )
    journal = f"{prefix} {json.dumps(row)}\n" f"{prefix_decision} {json.dumps(event)}"
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "local_range.json",
    )
    cohort = [
        row
        for row in report["range_admission_comparisons"]
        if row["policy"] == "shadow_local_range_in_trend"
    ]
    assert len(cohort) == 3
    assert all(row["unique_first_seen_excursions"] == 1 for row in cohort)
    assert all(row["verified_risk_and_observed_horizon"] == 0 for row in cohort)
    assert all(row["modeled_net_rupees_mean"] is None for row in cohort)
    assert all(row["observed_full_lot_net_rupees_mean"] is None for row in cohort)
    assert any(
        '"kind":"range_admission"' in line
        and '"policy":"shadow_local_range_in_trend"' in line
        for line in research_report_log_lines(report)
    )
    assert report["eligible_for_entry_filter_change"] is False


def test_local_regime_clock_reference_is_prior_only_and_deduplicated(tmp_path) -> None:
    from nifty_scalper_bot.infra.market_research_report import _local_regime_minutes

    day = DECISION.date()
    stamp = DECISION - timedelta(minutes=1)
    sample = {
        "v": 1,
        "decision_at": DECISION.isoformat(),
        "bar_timestamp": stamp.isoformat(),
        "futures_symbol": "NFO:NIFTY26NOVFUT",
        "source": "contiguous_session_futures_1m",
        "futures_atr_bps": 4.0,
        "local_range_state": "RANGE",
        "local_reclaim_side": "CE",
        "regime": "trend",
        "regime_raw": "trend",
        "regime_gate_allowed": True,
        "session_vwap_setup_qualified": False,
    }
    for offset in (-5, -4, -3, -2, -1, 0, 1):
        prior_date = day + timedelta(days=offset)
        reference = dict(
            sample,
            bar_timestamp=(stamp + timedelta(days=offset)).isoformat(),
            futures_atr_bps=2.0 if offset < 0 else 100.0,
        )
        (tmp_path / f"{prior_date}.json").write_text(
            json.dumps(
                {"date_ist": str(prior_date), "local_regime_minutes": [reference]}
            )
        )
    rows, summary = _local_regime_minutes(
        [sample, dict(sample, futures_atr_bps=99.0)],
        session_date=day,
        report_directory=tmp_path,
    )
    assert len(rows) == 1
    assert rows[0]["clock_matched_prior_sessions"] == 5
    assert rows[0]["atr_vs_clock_matched_median"] == 2.0
    assert summary["confirmed_local_range_in_trend_minutes"] == 1
    assert summary["local_reclaim_without_session_setup_minutes"] == 1
    denied = dict(
        sample,
        regime="unknown",
        regime_raw="unknown",
        regime_gate_allowed=False,
        shadow_transition_candidate="RANGE",
    )
    _, summary = _local_regime_minutes(
        [denied], session_date=day, report_directory=tmp_path
    )
    assert summary["canonical_denied_observed_minutes"] == 1
    assert summary["blocked_local_range_minutes"] == 1
    assert summary["blocked_local_range_reclaim_minutes"] == 1
    assert summary["blocked_local_range_without_reclaim_minutes"] == 0
    assert summary["blocked_local_range_session_setup_minutes"] == 0
    assert summary["unknown_with_confirmed_local_range_minutes"] == 1
    assert summary["shadow_transition_counts"] == {"RANGE": 1}
    assert summary["aligned_shadow_unknown_candidate_pairs"] == {}
    assert summary["shadow_alignment_unavailable_minutes"] == 1
    aligned = dict(
        denied,
        shadow_transition_candidate_v2="RANGE",
        shadow_broader_trend_side="CE",
        shadow_spot_bar_timestamp=stamp.timestamp(),
    )
    variant_stamp = stamp + timedelta(minutes=1)
    variant = dict(
        aligned,
        decision_at=(DECISION + timedelta(minutes=1)).isoformat(),
        bar_timestamp=variant_stamp.isoformat(),
        shadow_spot_bar_timestamp=variant_stamp.timestamp(),
        shadow_transition_candidate=None,
        shadow_transition_candidate_v2="TREND",
        local_range_state="BREAKOUT",
    )
    misaligned = dict(
        variant,
        decision_at=(DECISION + timedelta(minutes=2)).isoformat(),
        bar_timestamp=(stamp + timedelta(minutes=2)).isoformat(),
    )
    _, compared = _local_regime_minutes(
        [aligned, aligned, variant, misaligned],
        session_date=day,
        report_directory=tmp_path,
    )
    assert compared["aligned_shadow_unknown_candidate_pairs"] == {
        "RANGE->RANGE": 1,
        "NONE->TREND": 1,
    }
    assert compared["aligned_spot_broader_futures_local_counts"] == {
        "CE:RANGE": 1,
        "CE:BREAKOUT": 1,
    }
    assert compared["shadow_alignment_unavailable_minutes"] == 1
    assert summary["clock_matched_calibration_status"] == (
        "reference_available_research_only"
    )
    no_reclaim = dict(
        denied,
        local_reclaim_side=None,
        bar_timestamp=(stamp + timedelta(minutes=1)).isoformat(),
        decision_at=(DECISION + timedelta(minutes=1)).isoformat(),
    )
    _, summary = _local_regime_minutes(
        [denied, denied, no_reclaim], session_date=day, report_directory=tmp_path
    )
    assert summary["blocked_local_range_minutes"] == 2
    assert summary["blocked_local_range_reclaim_minutes"] == 1
    assert summary["blocked_local_range_without_reclaim_minutes"] == 1


def test_excursion_reports_missing_full_lot_depth_without_invented_exit(
    tmp_path,
) -> None:
    tape, journal = _range_excursion_session(tmp_path, bid_quantity=64)
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "missing_depth_report.json",
    )
    assert report["status"] == "analysed"
    assert all(
        row["futures_markout"] is not None
        and row["option_full_lot_markout"] is None
        and row["option_cost_adjusted"] is None
        for row in report["range_excursion_horizons"]
    )
    assert all(
        row["verified_risk_and_observed_horizon"] == 0
        for row in report["range_admission_comparisons"]
    )


def test_sampled_markouts_keep_regime_and_gate_evidence_separate() -> None:
    samples = []
    for offset, context in enumerate(
        (
            {"regime": "trend", "regime_raw": "TREND", "regime_gate_allowed": True},
            {"regime": "trend", "regime_raw": "unknown", "regime_gate_allowed": False},
            {},
        )
    ):
        instant = DECISION + timedelta(minutes=offset)
        samples.append(
            {
                "strategy": "SMC",
                "symbol": CONTRACT,
                "decision_at": instant.isoformat(),
                "evaluation_minute": instant.isoformat(),
                "reason": "strategy_regime_ineligible",
                "context": context,
            }
        )
    _, strata = _sampled_markouts(samples, {})
    assert {
        (row["regime"], row["regime_raw"], row["regime_gate_state"])
        for row in strata
        if row["horizon_seconds"] == 300
    } == {
        ("TREND", "TREND", "allowed"),
        ("TREND", "UNKNOWN", "blocked"),
        ("UNRECORDED", "UNRECORDED", "unrecorded"),
    }
    assert all(row["sampled_minutes"] == 1 for row in strata)
    assert all(row["eligible_for_filter_change"] is False for row in strata)


def test_unknown_local_reclaim_requires_separate_session_confirmation(tmp_path) -> None:
    tape, journal = _range_excursion_session(tmp_path)
    observed, decision = journal.splitlines()
    prefix, payload = observed.split(" ", 1)
    row = json.loads(payload)
    row.update(
        regime="UNKNOWN",
        regime_raw="unknown",
        regime_gate_allowed=False,
        shadow_transition_candidate="RANGE",
        local_range_state="RANGE",
        local_reclaim_side="CE",
        structural_qualified=False,
    )
    decision_prefix, decision_payload = decision.split(" ", 1)
    event = json.loads(decision_payload)
    event.update(
        reason="canonical_regime_gate_block",
        decision_at=row["decision_at"],
    )
    for qualified in (False, True):
        row["structural_qualified"] = qualified
        journal = (
            f"{prefix} {json.dumps(row)}\n" f"{decision_prefix} {json.dumps(event)}"
        )
        report = build_session_research_report(
            session_date=date(2026, 11, 3),
            journal=journal,
            replay_path=tape,
            trade_db=tmp_path / "missing.db",
            output_path=tmp_path / "unknown_range.json",
        )
        groups = {
            item["policy"]: item
            for item in report["range_admission_comparisons"]
            if item["horizon_seconds"] == 300
        }
        local = groups["shadow_unknown_local_range"]
        assert local["unique_first_seen_excursions"] == 1
        strict = groups["shadow_unknown_session_reclaim"]
        assert strict["unique_first_seen_excursions"] == int(qualified)
        assert strict["verified_risk_and_observed_horizon"] == 0
        assert strict["modeled_net_rupees_mean"] is None
        assert report["eligible_for_entry_filter_change"] is False


def test_rolling_vwap_reclaim_is_separate_and_never_inherits_session_risk(
    tmp_path,
) -> None:
    tape, journal = _range_excursion_session(tmp_path)
    observed, _ = journal.splitlines()
    prefix, payload = observed.split(" ", 1)
    row = json.loads(payload)
    row.update(
        excursion_basis="rolling_vwap",
        excursion_id=(
            f"{row['futures_symbol']}:{row['side']}:LOCAL:{row['excursion_first_bar']}"
        ),
        local_range_state="RANGE",
        local_reclaim_side="CE",
        structural_reason="rolling_vwap_reclaim_shadow_only",
        structural_qualified=False,
    )
    forged_risk = {
        "v": 1,
        "decision_at": row["decision_at"],
        "excursion_id": row["excursion_id"],
        "symbol": CONTRACT,
        "reason": "signal_emitted",
        "modeled_stop_risk": 500,
        "modeled_net_rr": 2.0,
    }
    journal += (
        f"\n{prefix} {json.dumps(row)}\n"
        f"RANGE_VWAP_EXCURSION_DECISION {json.dumps(forged_risk)}"
    )
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "rolling_only.json",
    )
    assert len(report["range_excursion_opportunities"]) == 2
    local = [
        item
        for item in report["range_excursion_horizons"]
        if item["excursion_basis"] == "rolling_vwap"
    ]
    assert len(local) == 3
    assert all(item["observed_book_and_futures_complete"] for item in local)
    assert all(not item["same_decision_risk_773_and_net_rr_verified"] for item in local)
    assert all(not item["baseline_signal_emitted_at_first_decision"] for item in local)
    assert report["eligible_for_entry_filter_change"] is False


def test_missing_lot_recovers_only_from_matching_archived_catalog(tmp_path) -> None:
    for catalog_lot in (None, 65, 75):
        folder = tmp_path / str(catalog_lot)
        tape, journal = _range_excursion_session(folder, catalog_lot=catalog_lot)
        observed, decision = journal.splitlines()
        prefix, payload = observed.split(" ", 1)
        row = json.loads(payload)
        row["quote"]["lot_size"] = None
        journal = f"{prefix} {json.dumps(row)}\n{decision}"
        report = build_session_research_report(
            session_date=date(2026, 11, 3),
            journal=journal,
            replay_path=tape,
            trade_db=folder / "missing.db",
            output_path=folder / "catalog_recovery.json",
        )
        horizons = report["range_excursion_horizons"]
        assert len(horizons) == 3
        assert all(
            horizon["quantity_units_from_observed_contract"] == catalog_lot
            for horizon in horizons
        )
        assert all(
            horizon["observed_book_and_futures_complete"] == (catalog_lot == 65)
            for horizon in horizons
        )
        assert all(
            horizon["quantity_evidence_source"]
            == (
                "prior_same_scope_instrument_catalog"
                if catalog_lot is not None
                else "unverified"
            )
            for horizon in horizons
        )
        assert all(
            not horizon["same_decision_risk_773_and_net_rr_verified"]
            for horizon in horizons
        )


def test_conflicting_observed_and_catalog_lot_is_not_costed(tmp_path) -> None:
    tape, journal = _range_excursion_session(tmp_path, catalog_lot=75)
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tape,
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "catalog_conflict.json",
    )
    assert all(
        row["quantity_evidence_source"] == "decision_catalog_lot_conflict"
        and row["option_cost_adjusted"] is None
        for row in report["range_excursion_horizons"]
    )


def test_stale_sidecar_without_tape_cannot_claim_loss_free_capture(tmp_path):
    from nifty_scalper_bot.infra.market_research_report import capture_storage_status

    archive = ReplayArchive(
        tmp_path,
        upstream_provider=lambda: {
            "dropped": 0,
            "coalesced": 0,
            "legacy_queue_dropped": 0,
        },
    )
    archive.record("snapshot", {"basket": {}}, DECISION)
    archive.close()
    (tmp_path / f"{DECISION.date()}.jsonl").unlink()
    result = capture_storage_status(DECISION.date(), directory=tmp_path)
    assert result["writer_runs"] == 1
    assert result["tape_present"] is False
    assert result["observed_loss_free"] is False
    assert "session_tape_not_recorded" in result["warnings"]


def test_runtime_summary_reports_missing_capture_dates_without_assuming_market_days():
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    report = {
        "mode": "runtime",
        "runtime_replay": {
            "missing_dates": ["2026-11-22", "2026-11-23"],
            "full_requested_period_covered": False,
        },
    }
    header = json.loads(runtime_research_log_lines(report)[0].split(" ", 1)[1])
    assert header["missing_calendar_dates"] == 2
    assert header["full_requested_period_covered"] is False


def test_logged_setup_funnel_preserves_full_identity_and_repeated_votes(tmp_path):
    from nifty_scalper_bot.infra.market_research_report import _logged_setup_funnel

    day = date(2026, 12, 17)
    moment = "[2026-12-17 09:33:28 IST]"
    other_day = "[2026-12-16 09:33:28 IST]"
    identity_a = "vwap:CE:2026-12-17 04:01:00+00:00:2026-12-17:" + CONTRACT
    identity_b = "vwap:CE:2026-12-17 04:02:00+00:00:2026-12-17:" + CONTRACT
    fields = f"strategy=VWAPPro symbol={CONTRACT} side=CE setup_id="
    vote = f"STRATEGY_TRIGGER_VOTE {fields}"
    lifecycle = "SETUP_LIFECYCLE stage="
    journal = "\n".join(
        [
            f"{moment} {lifecycle}TRIGGER_QUALIFIED {fields}{identity_a} reason=None",
            f"{moment} {vote}{identity_a} setup_anchor={identity_a}",
            f"{moment} {vote}{identity_a} quote_update_version=2",
            f"{moment} {vote}{identity_b} quote_update_version=3",
            f"{moment} {lifecycle}TRIGGER_QUALIFIED {fields}{identity_a} reason=None",
            f"{moment} {lifecycle}BROKER_ACCEPTED {fields}{identity_a} reason=None",
            f"{other_day} {vote}different-date quote_update_version=9",
            f"{moment} {vote}None quote_update_version=10",
        ]
    )

    summary = _logged_setup_funnel(journal, day)
    assert summary["unresolved_marker_lines"] == 1
    assert summary["broker_fills_verified"] is False
    assert summary["by_strategy"]["vwappro"] == {
        "observed_unique_setups": 2,
        "unique_trigger_setups": 2,
        "trigger_vote_lines": 3,
        "unique_voted_setups": 2,
        "repeated_vote_lines": 1,
        "unique_logged_stage_counts": {
            "BROKER_ACCEPTED": 1,
            "TRIGGER_QUALIFIED": 1,
        },
    }

    # Log evidence remains useful even when no replay or ledger can be scored.
    report = build_session_research_report(
        session_date=day,
        journal=journal,
        replay_path=tmp_path / "missing.jsonl",
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "report.json",
    )
    assert report["status"] == "unavailable"
    assert report["independent_setup_count"] == 0
    assert report["logged_setup_funnel"] == summary
    archived = json.loads(research_report_log_lines(report)[0].split(" ", 1)[1])
    assert archived["logged_setup_funnel"] == summary
    assert report["eligible_for_entry_filter_change"] is False


def test_original_epoch_audit_exports_bounded_nonpromotable_status():
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    digest = "a" * 64
    status = {
        "mode": "epoch_audit",
        "id": "epoch-audit-20261224",
        "start": "2026-12-24",
        "end": "2026-12-24",
        "state": "completed",
        "requested_work_completed": True,
        "epoch_audit_completed": True,
        "runtime_replay_completed": False,
        "expected_uncompressed_sha256": digest,
        "epoch_audit": {
            "session_date_ist": "2026-12-24",
            "source_uncompressed_sha256": digest,
            "original_epoch_count": 1,
            "original_writer_integrity_verified": True,
            "journal_same_day_decision_rows": 2,
            "journal_assigned_same_epoch_decision_rows": 2,
            "journal_excluded_before_canonicalization": 1,
            "journal_canonicalized_decision_rows": 1,
            "independent_same_epoch_setups": 1,
            "epochs": [
                {
                    "epoch_index": 1,
                    "run_id": "b" * 32,
                    "event_count": 200,
                    "snapshot_count": 2,
                    "writer_integrity_verified": True,
                    "selected_quote_context_available": True,
                    "full_book_token_verified_ticks": 100,
                    "full_book_tick_reasons": {
                        "recorded_full_book_token_verified": 100,
                        "non_full_ws_source": 35,
                    },
                    "archive_sha256": digest,
                    "canonical_decision_rows": 2,
                    "independent_setups": 1,
                    "canonical_inclusion_funnel": {
                        "source_decision_rows": 2,
                        "canonicalized_decision_rows": 1,
                        "excluded_before_canonicalization": 1,
                        "exclusion_reasons": {"missing_owned_setup_id": 1},
                        "independent_setup_count": 1,
                        "repeated_decisions_collapsed": 0,
                    },
                    "market_first": {
                        "quote_horizon_seconds": 300,
                        "verified_future_snapshots": 2,
                        "catalog_rows": 100,
                        "catalog_csv_token_rows": 100,
                        "fresh_full_lot_ticks": 50,
                        "max_snapshot_future_bars": 375,
                        "ws_minutes_evaluated": 30,
                        "ws_discovered": 1,
                        "available_snapshots": 2,
                        "evaluated_snapshots": 2,
                        "max_continuous_opening_minutes": 375,
                        "detected": 2,
                        "timely": 1,
                        "journal_matched": 0,
                        "target_first": 1,
                        "stop_first": 1,
                        "target_first_without_candidate_match": 1,
                        "stop_first_without_candidate_match": 1,
                        "neither": 0,
                        "ambiguous_same_bar": 0,
                        "missing_forward_path": 0,
                        "full_lot_cost_labelled": 1,
                        "positive_25bps": 1,
                        "positive_50bps": 0,
                        "family_counts": {"liquidity_sweep": 2},
                        "quote_status_counts": {
                            "observed_full_lot_markout_not_fill": 1,
                            "snapshot_discovery_delayed": 1,
                        },
                        "comparison_episodes": [
                            {
                                "decision_at": "2026-12-24T11:49:00+05:30",
                                "first_observed_at": "2026-12-24T11:49:01+05:30",
                                "side": "PE",
                                "families": ["liquidity_sweep"],
                                "discovery_source": "snapshot",
                                "underlying_outcome": "target_first",
                                "journal_matched": False,
                                "quote_status": "observed_full_lot_markout_not_fill",
                                "net_25bps": 100.0,
                                "net_50bps": -5.0,
                                "symbol": "PRIVATE",
                            },
                            {
                                "decision_at": "2026-12-24T12:00:00+05:30",
                                "first_observed_at": "2026-12-24T12:05:00+05:30",
                                "side": "CE",
                                "families": ["liquidity_sweep"],
                                "discovery_source": "snapshot",
                                "underlying_outcome": "stop_first",
                                "journal_matched": False,
                                "quote_status": "snapshot_discovery_delayed",
                                "net_25bps": 999.0,
                            },
                        ],
                        "opportunities": [{"symbol": "PRIVATE"}],
                    },
                    "symbol": "PRIVATE",
                    "raw_quote": {"ask": 123},
                }
            ],
            "grouped_outcomes": [
                {
                    "strategy": "smc",
                    "horizon_seconds": 900,
                    "strict_full_depth_valid": 1,
                    "raw_quote": "PRIVATE",
                }
            ],
            "outcomes": [{"symbol": "PRIVATE"}],
        },
    }
    lines = runtime_research_log_lines(status)
    assert len(lines) == 2
    assert lines[0].startswith("RESEARCH_RUNTIME_STATUS ")
    assert lines[1].startswith("RESEARCH_RUNTIME_SESSION ")
    header, epoch = [json.loads(line.split(" ", 1)[1]) for line in lines]
    assert header["mode"] == "epoch_audit"
    assert header["epoch_audit_completed"] is True
    assert header["source_uncompressed_sha256"] == digest
    assert header["grouped_outcomes"][0]["strict_full_depth_valid"] == 1
    assert header["actual_broker_fills_verified"] is False
    assert epoch["id"] == header["id"]
    assert epoch["epoch_index"] == 1
    assert epoch["selected_quote_context_available"] is True
    assert epoch["full_book_token_verified_ticks"] == 100
    assert header["journal_excluded_before_canonicalization"] == 1
    assert header["journal_canonicalized_decision_rows"] == 1
    assert epoch["canonical_inclusion_funnel"]["exclusion_reasons"] == {
        "missing_owned_setup_id": 1
    }
    assert epoch["market_first"]["detected"] == 2
    assert epoch["market_first"]["verified_future_snapshots"] == 2
    assert epoch["market_first"]["fresh_full_lot_ticks"] == 50
    assert epoch["market_first"]["catalog_csv_token_rows"] == 100
    assert epoch["market_first"]["target_first_without_candidate_match"] == 1
    assert (
        epoch["market_first"]["quote_status_counts"]["snapshot_discovery_delayed"] == 1
    )
    assert "opportunities" not in epoch["market_first"]
    episodes = epoch["market_first"]["comparison_episodes"]
    assert len(episodes) == 2
    assert episodes[0]["net_25bps"] == 100.0
    assert "symbol" not in episodes[0]
    assert "net_25bps" not in episodes[1]
    original_market = status["epoch_audit"]["epochs"][0]["market_first"]
    status["epoch_audit"]["epochs"][0]["market_first"] = dict(
        original_market, detected=3
    )
    invalid_market_lines = runtime_research_log_lines(status)
    assert "market_first" not in json.loads(invalid_market_lines[1].split(" ", 1)[1])
    status["epoch_audit"]["epochs"][0]["market_first"] = original_market
    assert epoch["full_book_tick_reasons"] == {
        "recorded_full_book_token_verified": 100,
        "non_full_ws_source": 35,
    }
    assert epoch["selected_option_full_book_candidate_ticks"] == 135
    assert all(row["promotion_eligible"] is False for row in (header, epoch))
    assert "PRIVATE" not in str(lines)
    assert "raw_quote" not in str(lines)
    funnel = status["epoch_audit"]["epochs"][0]["canonical_inclusion_funnel"]
    for reasons in (
        {"PRIVATE": 1},
        {"missing_owned_setup_id": 2},
        {"missing_owned_setup_id": True},
        {"missing_owned_setup_id": -1},
    ):
        funnel["exclusion_reasons"] = reasons
        malformed = runtime_research_log_lines(status)
        assert "canonical_inclusion_funnel" not in json.loads(
            malformed[1].split(" ", 1)[1]
        )
    funnel["exclusion_reasons"] = {"missing_owned_setup_id": 1}
    for invalid_counts in (
        {"PRIVATE": 35},
        {"recorded_full_book_token_verified": 99},
        {"recorded_full_book_token_verified": 100, "depth_unavailable": -1},
        {"recorded_full_book_token_verified": 100, "depth_unavailable": True},
        {"recorded_full_book_token_verified": 100, "depth_unavailable": 101},
        None,
    ):
        status["epoch_audit"]["epochs"][0]["full_book_tick_reasons"] = invalid_counts
        invalid_lines = runtime_research_log_lines(status)
        invalid_epoch = json.loads(invalid_lines[1].split(" ", 1)[1])
        assert "full_book_tick_reasons" not in invalid_epoch
        assert "selected_option_full_book_candidate_ticks" not in invalid_epoch
        assert "PRIVATE" not in str(invalid_lines)


def test_partial_epoch_audit_export_preserves_excluded_original_epoch():
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    digest = "a" * 64
    exclusion = {
        "run_id": "b" * 32,
        "epoch_index": 1,
        "error_code": "replay_capture_upstream_loss",
        "first_observed_ts": 10.0,
        "last_observed_ts": 20.0,
    }
    status = {
        "id": "partial-epoch-test",
        "mode": "epoch_audit",
        "state": "partial",
        "epoch_audit_partial": True,
        "epoch_audit_completed": False,
        "requested_work_completed": False,
        "expected_uncompressed_sha256": digest,
        "epoch_audit": {
            "source_uncompressed_sha256": digest,
            "original_epoch_count": 2,
            "analysed_epoch_count": 1,
            "original_writer_integrity_verified": True,
            "unavailable_epochs": [exclusion],
            "epochs": [
                {
                    "epoch_index": 2,
                    "run_id": "c" * 32,
                    "first_observed_ts": 21.0,
                    "last_observed_ts": 30.0,
                }
            ],
        },
    }
    lines = runtime_research_log_lines(status)
    header, row = [json.loads(line.split(" ", 1)[1]) for line in lines]
    assert header["epoch_audit_partial"] is True
    assert header["epoch_audit_completed"] is False
    assert header["requested_work_completed"] is False
    assert header["promotion_eligible"] is False
    assert header["original_epoch_count"] == 2
    assert header["analysed_epoch_count"] == 1
    assert header["unavailable_epochs"] == [exclusion]
    assert row["epoch_index"] == 2
    assert row["first_observed_ts"] == 21.0
    status["expected_uncompressed_sha256"] = "d" * 64
    header = json.loads(runtime_research_log_lines(status)[0].split(" ", 1)[1])
    assert header["epoch_audit_partial"] is False
    assert header["unavailable_epochs"] == []


def test_original_epoch_audit_failed_status_does_not_invent_eligible_epoch():
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    lines = runtime_research_log_lines(
        {
            "mode": "epoch_audit",
            "id": "epoch-audit",
            "start": "2026-12-24",
            "end": "2026-12-24",
            "state": "failed",
            "error_code": "epoch_audit_source_sha256_mismatch",
        }
    )
    assert len(lines) == 1
    header = json.loads(lines[0].split(" ", 1)[1])
    assert header["epoch_audit_completed"] is False
    assert header["sessions_reported"] == 0
    assert header["actual_broker_fills_verified"] is False


def test_sweep_delay_audit_aggregate_reconciles_and_excludes_raw_data():
    from nifty_scalper_bot.infra.market_research_report import (
        _bounded_sweep_delay_audit,
    )

    def item(paired, missing):
        stats = {
            "early_sum": 100.0 if paired else 0.0,
            "late_sum": 40.0 if paired else 0.0,
            "early_positive": paired,
            "late_positive": paired,
            "late_worse": paired,
            "raw": "PRIVATE",
        }
        return {
            "paired": paired,
            "unavailable_reasons": missing,
            "net_25bps": stats,
            "net_50bps": stats,
        }

    audit = {
        "baseline_priced": 1,
        "delays": {
            "30": item(1, {}),
            "60": item(0, {"assumed_cash_exceeded": 1}),
            "120": item(1, {}),
        },
    }
    market = {"full_lot_cost_labelled": 2, "sweep_delay_audit": audit}
    reasons = {"observed_full_lot_markout_not_fill", "assumed_cash_exceeded"}
    safe = _bounded_sweep_delay_audit(market, reasons)
    assert safe is not None and safe["baseline_priced"] == 1
    assert safe["delays"]["60"]["paired"] == 0
    assert "PRIVATE" not in str(safe)
    audit["delays"]["60"]["unavailable_reasons"] = {"PRIVATE": 1}
    assert _bounded_sweep_delay_audit(market, reasons) is None
    audit["delays"]["60"]["unavailable_reasons"] = {}
    assert _bounded_sweep_delay_audit(market, reasons) is None


def test_strike_pair_aggregate_reconciles_and_does_not_export_raw_contracts():
    from nifty_scalper_bot.infra.market_research_report import (
        _bounded_strike_pair_audit,
    )

    def stats():
        return {
            "timely": 2,
            "identity_scoped": 2,
            "selected_priced": 2,
            "neighbor_priced": 2,
            "both_priced": 2,
            "both_cash_eligible": 1,
            "neighbor_only_cash_eligible": 1,
            "neighbor_cheaper": 2,
            **{
                key: {
                    "selected_sum": -50.0,
                    "neighbor_sum": 10.0,
                    "selected_positive": 0,
                    "neighbor_positive": 1,
                    "neighbor_better": 1,
                }
                for key in ("net_25bps", "net_50bps")
            },
            "symbol": "do-not-export",
        }

    audit = {
        key: stats()
        for key in (
            "all",
            "opening_breakout",
            "trend_pullback",
            "range_reversal",
            "liquidity_sweep",
        )
    }
    market = {"timely": 2, "strike_pair_audit": audit}
    safe = _bounded_strike_pair_audit(market)
    assert safe is not None
    assert "symbol" not in safe["all"]
    audit["all"]["neighbor_priced"] = 1
    assert _bounded_strike_pair_audit(market) is None


def test_range_breakout_watch_joins_only_exact_signed_bar_side_and_causal_time(
    tmp_path,
):
    future = "NFO:NIFTY26NOVFUT"
    bar = DECISION - timedelta(minutes=1)
    evidence = {
        "side": "CE",
        "mechanisms": ["prior_30_high"],
        "boundaries": {"prior_30_high": 25000.0},
        "prior_close": 24999.0,
        "current_close": 25010.0,
        "atr": 5.0,
    }
    local = {
        "v": 1,
        "decision_at": DECISION.isoformat(),
        "bar_timestamp": bar.isoformat(),
        "futures_symbol": future,
        "source": "contiguous_session_futures_1m",
        "local_range_state": "BREAKOUT",
        "local_range_breakout": True,
        "local_breakout_evidence": evidence,
        "futures_atr_bps": 5.0,
    }
    proof = {
        "source": "atomic_gate_decision",
        "raw_regime": "range",
        "stable_regime": "range",
        "raw_completed_bar_timestamp": bar.timestamp(),
        "volatility_risk_confidence": 0.0,
    }
    watch = {
        "v": 1,
        "decision_at": (DECISION + timedelta(seconds=41)).isoformat(),
        "bar_timestamp": bar.isoformat(),
        "futures_symbol": future,
        "symbol": CONTRACT,
        "side": "CE",
        "scope": "non_executable_watch",
        "risk_approved": False,
        "status": "direction_full_lot_book_observed_not_entry",
        "breakout_evidence": evidence,
        "regime_research_proof": proof,
        "book": {
            "bid": 99.0,
            "ask": 100.0,
            "lot_size": 65,
            "lot_source": "instrument_manager",
            "bid_qty": 65,
            "ask_qty": 65,
            "timestamp_ms": (DECISION + timedelta(seconds=40)).timestamp() * 1000,
            "quote_update_version": 10,
            "instrument_token": 123,
            "source": "ws",
        },
    }
    rows = [
        {**watch, "decision_at": (DECISION - timedelta(seconds=1)).isoformat()},
        {**watch, "symbol": OTHER},
        {**watch, "breakout_evidence": {**evidence, "current_close": 25011.0}},
        watch,
        {**watch, "decision_at": (DECISION + timedelta(seconds=45)).isoformat()},
    ]
    journal = "RANGE_VWAP_LOCAL_REGIME " + json.dumps(local) + "\n"
    journal += "\n".join("RANGE_VWAP_BREAKOUT_WATCH " + json.dumps(row) for row in rows)
    report = build_session_research_report(
        session_date=date(2026, 11, 3),
        journal=journal,
        replay_path=tmp_path / "missing.jsonl",
        trade_db=tmp_path / "missing.db",
        output_path=tmp_path / "report.json",
    )
    assert report["local_regime_summary"]["signed_local_breakout_minutes"] == 1
    assert report["local_regime_summary"]["range_breakout_watch_matched_minutes"] == 1
    attached = report["local_regime_minutes"][0]["range_breakout_watch"]
    assert attached["decision_at"] == watch["decision_at"]
    assert attached["risk_approved"] is False
    assert report["eligible_for_entry_filter_change"] is False
    assert report["local_regime_summary"]["live_policy_changed"] is False
