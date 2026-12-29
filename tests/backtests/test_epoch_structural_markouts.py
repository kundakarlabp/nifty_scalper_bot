"""Read-only captured-epoch setup and quote-alignment regression fixtures."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from scripts import validate_epoch_structural_markouts as audit

from nifty_scalper_bot.storage.replay_archive import ReplayArchive

_CE1 = "NFO:NIFTY26N0323700CE"
_CE2 = "NFO:NIFTY26N0323750CE"
_PE = "NFO:NIFTY26N0323700PE"
_FUT = "NFO:NIFTY26NOVFUT"
_SPOT = "NSE:NIFTY 50"
_TOKENS = {_CE1: 101, _CE2: 102, _PE: 103, _FUT: 104, _SPOT: 105}


def _snapshot(ce: str) -> dict:
    return {
        "instruments": [
            {
                "instrument_token": token,
                "tradingsymbol": symbol.split(":")[-1],
                "exchange": symbol.split(":")[0],
            }
            for symbol, token in _TOKENS.items()
        ],
        "basket": {
            "selected_ce": ce,
            "selected_pe": _PE,
            "futures_symbol": _FUT,
            "token_by_symbol": dict(_TOKENS),
        },
        "effective_settings": {"risk": {"enabled": True}},
        "runner_config": {"strategy": "test"},
        "initial_balance": 15000.0,
        "initial_positions": [],
    }


def _broker_csv_snapshot(ce: str) -> dict:
    """Use the real CSV producer and instrument manager, no broker/network."""
    from types import SimpleNamespace

    from nifty_scalper_bot.core.instrument_manager import InstrumentManager
    from nifty_scalper_bot.data.rest.zerodha_client import ZerodhaKiteClient

    header = "instrument_token,tradingsymbol,name,exchange,instrument_type,lot_size"
    data = "\n".join(
        [header]
        + [
            f"{token},{symbol.split(':')[1]},NIFTY,NFO,"
            f"{'FUT' if symbol.endswith('FUT') else symbol[-2:]},65"
            for symbol, token in _TOKENS.items()
            if symbol.startswith("NFO:")
        ]
    )
    broker = SimpleNamespace(
        _fetch_instrument_csv=lambda exchange: data,
        _default_exchange="NFO",
        _instrument_cache={},
        token_map={},
        _last_log_instrument_load=0.0,
        _log_throttle_interval=0.0,
    )
    broker.instruments = lambda exchange: ZerodhaKiteClient.load_instruments(
        broker, exchange
    )
    manager = InstrumentManager(broker)
    manager.load()
    raw = manager.get_nifty_instruments_snapshot()
    assert raw and all(
        type(row["instrument_token"]) is str and type(row["lot_size"]) is str
        for row in raw
    )
    state = _snapshot(ce)
    state["instruments"] = raw
    return state


def _tick(symbol: str) -> dict:
    depth = {
        "buy": [{"price": 99 - i, "quantity": 65} for i in range(5)],
        "sell": [{"price": 101 + i, "quantity": 65} for i in range(5)],
    }
    return {
        "symbol": symbol,
        "instrument_token": _TOKENS[symbol],
        "source": "ws_full",
        "depth_available": True,
        "tradable_quote": True,
        "bid": 99.0,
        "ask": 101.0,
        "ltp": 100.0,
        "depth": depth,
    }


def _two_run_source(tmp_path: Path):
    folder = tmp_path / "replay_archive"
    day = datetime.fromisoformat("2026-11-11T09:20:00+05:30")
    runs = []
    decision_times = []
    for index, ce in enumerate((_CE1, _CE2)):
        start = day + timedelta(hours=index)
        archive = ReplayArchive(folder)
        archive.record("snapshot", _snapshot(ce), start)
        for symbol in (ce, _PE, _FUT, _SPOT):
            archive.record("tick", _tick(symbol), start + timedelta(seconds=5))
        for sec in range(9, 80, 5):
            archive.record("tick", _tick(ce), start + timedelta(seconds=sec))
        archive.close()
        decision_times.append((start + timedelta(seconds=10)).timestamp())
        runs.append(archive.run_id)
    return folder / "2026-11-11.jsonl", runs, decision_times


def _row(at: float, symbol: str, setup: str = "shared") -> dict:
    return {
        "timestamp": at,
        "event_name": "candidate.approved",
        "symbol": symbol,
        "reason_code": "order_submitted",
        "meta": {
            "research_context": {
                "setup_id": setup,
                "strategy": "smc",
                "contract_side": "CE",
                "lot_size": 65,
            }
        },
    }


def test_original_two_epochs_never_mix_decisions_or_quotes(tmp_path, monkeypatch):
    session, _runs, times = _two_run_source(tmp_path)
    raw_before = hashlib.sha256(session.read_bytes()).hexdigest()
    db = tmp_path / "trades.db"
    db.touch()
    decisions = [
        _row(times[0] - 86400, _CE1, "yesterday"),
        _row(times[0], _CE1),
        _row(times[0] + 15 * 60, _CE1, "between_epochs"),
        _row(times[1], _CE2),
    ]
    monkeypatch.setattr(audit, "load_candidate_decision_rows", lambda _db: decisions)
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    result = audit.audit_original_session(
        session, db, expected_uncompressed_sha256=raw_before
    )
    assert result["original_writer_integrity_verified"] is True
    assert result["original_epoch_count"] == 2
    assert result["independent_same_epoch_setups"] == 2
    assert result["journal_same_day_decision_rows"] == 3
    assert result["journal_out_of_day_decision_rows"] == 1
    assert result["journal_unassigned_same_day_decision_rows"] == {
        "decision_outside_valid_recording_epochs": 1
    }
    grouped = {item["horizon_seconds"]: item for item in result["grouped_outcomes"]}
    assert grouped[60]["quote_valid"] == 2, [
        o["status"] for o in result["outcomes"] if o["horizon_seconds"] == 60
    ]
    assert grouped[60]["cost_modelled"] == 2
    assert grouped[60]["strict_full_depth_valid"] == 2
    assert grouped[60]["strict_full_depth_missing"] == 0
    assert grouped[900]["strict_full_depth_valid"] == 0
    assert all(
        epoch["full_book_token_verified_ticks"] > 0 for epoch in result["epochs"]
    )
    assert all(
        sum(epoch["full_book_tick_reasons"].values())
        == epoch["selected_option_full_book_candidate_ticks"]
        for epoch in result["epochs"]
    )
    assert grouped[900]["quote_valid"] == 0
    assert grouped[900]["status_counts"] == {"horizon_crosses_epoch_end": 2}
    assert all(item["writer_integrity_verified"] for item in result["epochs"])
    assert result["comparison"]["profitability_inference_allowed"] is False
    assert hashlib.sha256(session.read_bytes()).hexdigest() == raw_before


def test_contract_selection_mismatch_blocks_label(tmp_path, monkeypatch):
    session, _runs, times = _two_run_source(tmp_path)
    db = tmp_path / "trades.db"
    db.touch()
    monkeypatch.setattr(
        audit, "load_candidate_decision_rows", lambda _db: [_row(times[0], _CE2)]
    )
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    result = audit.audit_original_session(session, db)
    item = next(row for row in result["outcomes"] if row["horizon_seconds"] == 60)
    assert item["status"] == "contract_not_selected_at_decision"
    assert item["markout"] is None
    assert item["cost_scenarios"] is None


def test_dropped_capture_and_wrong_sha_fail_closed(tmp_path, monkeypatch):
    session, runs, _times = _two_run_source(tmp_path)
    db = tmp_path / "trades.db"
    db.touch()
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    with pytest.raises(ValueError, match="pinned_uncompressed_sha256_mismatch"):
        audit.audit_original_session(session, db, expected_uncompressed_sha256="0" * 64)
    sidecar = session.parent / f"{runs[0]}.integrity.json"
    metadata = json.loads(sidecar.read_text())
    metadata["dropped"] = 1
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        audit.audit_original_session(session, db)


def test_partial_epoch_audit_excludes_lost_run_and_retains_original_index(
    tmp_path, monkeypatch
):
    session, runs, times = _two_run_source(tmp_path)
    db = tmp_path / "trades.db"
    db.touch()
    zero = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
    for index, run in enumerate(runs):
        path = session.parent / f"{run}.integrity.json"
        meta = json.loads(path.read_text())
        meta["upstream_start"] = zero
        meta["upstream_latest"] = {**zero, "coalesced": 1 - index}
        path.write_text(json.dumps(meta))
    before = hashlib.sha256(session.read_bytes()).hexdigest()
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(
        audit,
        "load_candidate_decision_rows",
        lambda _db: [_row(times[0], _CE1), _row(times[1], _CE2)],
    )
    with pytest.raises(ValueError, match="replay_capture_upstream_loss"):
        audit.audit_original_session(session, db, expected_uncompressed_sha256=before)
    with pytest.raises(ValueError, match="epoch_audit_partial_requires_source_sha256"):
        audit.audit_original_session(session, db, allow_partial_epochs=True)
    result = audit.audit_original_session(
        session, db, expected_uncompressed_sha256=before, allow_partial_epochs=True
    )
    assert result["status"] == "analysed_partial_research_only"
    assert result["original_epoch_count"] == 2
    assert result["analysed_epoch_count"] == 1
    assert result["epochs"][0]["epoch_index"] == 2
    assert result["epochs"][0]["run_id"] == runs[1]
    assert result["unavailable_epochs"][0]["epoch_index"] == 1
    assert result["unavailable_epochs"][0]["run_id"] == runs[0]
    assert (
        result["unavailable_epochs"][0]["error_code"] == "replay_capture_upstream_loss"
    )
    assert result["journal_unassigned_same_day_decision_rows"] == {
        "decision_in_unavailable_recording_epoch": 1,
    }
    assert result["journal_assigned_same_epoch_decision_rows"] == 1
    assert all(o["run_id"] == runs[1] for o in result["outcomes"])
    assert result["promotion_eligible"] is False
    assert hashlib.sha256(session.read_bytes()).hexdigest() == before
    second_sidecar = session.parent / f"{runs[1]}.integrity.json"
    second_metadata = json.loads(second_sidecar.read_text())
    original_second_metadata = dict(second_metadata)
    second_metadata.pop("upstream_latest")
    second_sidecar.write_text(json.dumps(second_metadata))
    with pytest.raises(ValueError, match="epoch_audit_no_valid_epochs"):
        audit.audit_original_session(
            session, db, expected_uncompressed_sha256=before, allow_partial_epochs=True
        )
    second_sidecar.write_text(json.dumps(original_second_metadata))
    # Writer corruption remains a whole-source failure in partial mode.
    bad_sidecar = session.parent / f"{runs[0]}.integrity.json"
    metadata = json.loads(bad_sidecar.read_text())
    metadata["dropped"] = 1
    bad_sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        audit.audit_original_session(
            session, db, expected_uncompressed_sha256=before, allow_partial_epochs=True
        )


def test_research_only_without_local_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    with pytest.raises(ValueError, match="epoch_audit_requires_shadow"):
        audit.audit_original_session(
            tmp_path / "missing.jsonl", tmp_path / "missing.db"
        )
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    with pytest.raises(ValueError, match="epoch_audit_original_tape_missing"):
        audit.audit_original_session(
            tmp_path / "missing.jsonl", tmp_path / "missing.db"
        )


def test_epoch_decision_funnel_accounts_for_missing_setup_ownership(
    tmp_path, monkeypatch
):
    session, _runs, times = _two_run_source(tmp_path)
    db = tmp_path / "trades.db"
    db.touch()
    first = _row(times[0], _CE1)
    repeated = _row(times[0] + 1, _CE1)
    missing_setup = _row(times[0], _CE1)
    missing_setup["meta"]["research_context"].pop("setup_id")
    missing_strategy = _row(times[0], _CE1)
    missing_strategy["meta"]["research_context"].pop("strategy")
    invalid_side = _row(times[0], _CE1)
    invalid_side["meta"]["research_context"]["contract_side"] = "BUY"
    not_candidate = _row(times[0], _CE1)
    not_candidate["event_name"] = "decision.other"
    decisions = [
        _row(times[0] - 86400, _CE1, "yesterday"),
        first,
        repeated,
        missing_setup,
        missing_strategy,
        invalid_side,
        not_candidate,
        _row(times[0] + 15 * 60, _CE1, "between_epochs"),
        _row(times[1], _CE2),
    ]
    monkeypatch.setattr(audit, "load_candidate_decision_rows", lambda _db: decisions)
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    result = audit.audit_original_session(session, db)
    assert result["journal_same_day_decision_rows"] == 8
    assert result["journal_assigned_same_epoch_decision_rows"] == 7
    assert result["journal_canonicalized_decision_rows"] == 3
    assert result["journal_excluded_before_canonicalization"] == 4
    assert result["journal_unassigned_same_day_decision_rows"] == {
        "decision_outside_valid_recording_epochs": 1
    }
    first_epoch = result["epochs"][0]["canonical_inclusion_funnel"]
    assert first_epoch["canonicalized_decision_rows"] == 2
    assert first_epoch["independent_setup_count"] == 1
    assert first_epoch["repeated_decisions_collapsed"] == 1
    assert first_epoch["exclusion_reasons"] == {
        "invalid_option_side": 1,
        "missing_owned_setup_id": 1,
        "missing_owned_strategy": 1,
        "not_candidate_decision_event": 1,
    }
    assert result["independent_same_epoch_setups"] == 2
    assert result["promotion_eligible"] is False


def test_missing_futures_quote_context_remains_explicitly_unlabelled(
    tmp_path, monkeypatch
):
    folder = tmp_path / "replay_archive"
    now = datetime.fromisoformat("2026-11-11T09:20:00+05:30")
    archive = ReplayArchive(folder)
    archive.record("snapshot", _snapshot(_CE1), now)
    for symbol in (_CE1, _PE, _SPOT):
        archive.record("tick", _tick(symbol), now + timedelta(seconds=5))
    archive.close()
    db = tmp_path / "trades.db"
    db.touch()
    monkeypatch.setattr(
        audit,
        "load_candidate_decision_rows",
        lambda _db: [_row((now + timedelta(seconds=5)).timestamp(), _CE1)],
    )
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    report = audit.audit_original_session(folder / "2026-11-11.jsonl", db)
    assert report["original_writer_integrity_verified"] is True
    first = report["epochs"][0]
    assert first["selected_quote_context_available"] is False
    assert first["selected_quote_context_missing_by_requirement"] == {
        "FUT_no_ticks": 1,
        "FUT_no_websocket_ticks": 1,
    }
    assert report["independent_same_epoch_setups"] == 1
    assert all(
        row["status"] == "epoch_selected_quote_context_incomplete"
        and row["markout"] is None
        and row["cost_scenarios"] is None
        for row in report["outcomes"]
    )


def test_recorded_full_book_requires_actual_token_and_all_five_levels():
    full = _tick(_CE1)
    reason, book = audit._recorded_full_book_quote(full, _TOKENS[_CE1])
    assert reason == "recorded_full_book_token_verified"
    assert book == (99.0, 101.0)

    wrong_token = dict(full, instrument_token=998)
    assert audit._recorded_full_book_quote(wrong_token, _TOKENS[_CE1])[0] == (
        "tick_instrument_token_mismatch"
    )
    assert audit._recorded_full_book_quote(full, None)[0] == (
        "selected_catalog_token_unverified"
    )
    missing_token = {k: v for k, v in full.items() if k != "instrument_token"}
    assert audit._recorded_full_book_quote(missing_token, _TOKENS[_CE1])[0] == (
        "tick_instrument_token_missing"
    )

    incomplete = dict(
        full,
        depth={
            "buy": full["depth"]["buy"][:4],
            "sell": full["depth"]["sell"],
        },
    )
    assert audit._recorded_full_book_quote(incomplete, _TOKENS[_CE1])[0] == (
        "five_level_depth_missing"
    )
    reversed_bid = dict(
        full,
        depth={
            "buy": list(reversed(full["depth"]["buy"])),
            "sell": full["depth"]["sell"],
        },
    )
    assert audit._recorded_full_book_quote(reversed_bid, _TOKENS[_CE1])[0] == (
        "five_level_order_invalid"
    )
    duplicate_bid_prices = dict(
        full,
        depth={
            "buy": [dict(full["depth"]["buy"][0]) for _ in range(5)],
            "sell": full["depth"]["sell"],
        },
    )
    assert (
        audit._recorded_full_book_quote(duplicate_bid_prices, _TOKENS[_CE1])[0]
        == "five_level_order_invalid"
    )
    duplicate_ask_prices = dict(
        full,
        depth={
            "buy": full["depth"]["buy"],
            "sell": [dict(full["depth"]["sell"][0]) for _ in range(5)],
        },
    )
    assert (
        audit._recorded_full_book_quote(duplicate_ask_prices, _TOKENS[_CE1])[0]
        == "five_level_order_invalid"
    )

    conflicting_top = dict(full, bid=98.0)
    assert audit._recorded_full_book_quote(conflicting_top, _TOKENS[_CE1])[0] == (
        "top_of_book_depth_conflict"
    )
    assert (
        audit._recorded_full_book_quote(dict(full, source="rest"), _TOKENS[_CE1])[0]
        == "non_full_ws_source"
    )


def test_recorded_full_book_uses_mdm_transport_and_explicit_depth_provenance():
    from nifty_scalper_bot.data.market_data_manager import MarketDataManager

    mdm = MarketDataManager(kite=None)
    raw = dict(
        _tick(_CE1),
        timestamp=datetime.fromisoformat("2026-12-24T09:30:00+05:30"),
    )
    # The canonical live normalizer records transport and depth separately.
    live = mdm.normalize_live_tick(raw, source="ws_full")
    assert live is not None
    assert live["source"] == "ws"
    assert live["bid_ask_source"] == "ws_full"
    assert audit._recorded_full_book_quote(live, _TOKENS[_CE1]) == (
        "recorded_full_book_token_verified",
        (99.0, 101.0),
    )
    for invalid in (
        dict(live, bid_ask_source="quote"),
        {key: value for key, value in live.items() if key != "bid_ask_source"},
        dict(live, source="rest"),
        dict(live, source="poll"),
        dict(live, source="ws_full", bid_ask_source="quote"),
    ):
        assert audit._recorded_full_book_quote(invalid, _TOKENS[_CE1]) == (
            "non_full_ws_source",
            None,
        )
    assert audit._recorded_full_book_quote(
        dict(live, instrument_token=999), _TOKENS[_CE1]
    )[0] == ("tick_instrument_token_mismatch")


def test_catalog_token_requires_continuous_snapshot_identity():
    snapshot = _snapshot(_CE1)
    catalog = audit._recorded_option_tokens(snapshot)
    assert catalog[_CE1] == _TOKENS[_CE1]
    assert audit._selected_snapshot_token(_CE1, snapshot, catalog) == (_TOKENS[_CE1])
    snapshot["basket"]["token_by_symbol"][_CE1] = 909
    assert audit._selected_snapshot_token(_CE1, snapshot, catalog) is None


def test_full_book_evidence_is_not_an_executable_broker_fill(tmp_path, monkeypatch):
    session, _runs, times = _two_run_source(tmp_path)
    db = tmp_path / "trades.db"
    db.touch()
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(
        audit,
        "load_candidate_decision_rows",
        lambda _db: [_row(times[0], _CE1)],
    )
    result = audit.audit_original_session(session, db)
    record = next(x for x in result["outcomes"] if x["horizon_seconds"] == 60)
    assert record["strict_full_depth_markout"] is not None
    assert record["strict_full_depth_status"] == "observed_bid_path_not_broker_fill"
    assert result["actual_broker_fills_verified"] is False
    assert result["promotion_eligible"] is False


def test_mid_epoch_token_identity_gap_cannot_bridge_full_book_markout(
    tmp_path, monkeypatch
):
    directory = tmp_path / "replay_archive"
    start = datetime.fromisoformat("2026-11-11T09:20:00+05:30")
    recorder = ReplayArchive(directory)
    recorder.record("snapshot", _snapshot(_CE1), start)
    for symbol in (_CE1, _PE, _FUT, _SPOT):
        recorder.record("tick", _tick(symbol), start + timedelta(seconds=3))
    recorder.record("tick", _tick(_CE1), start + timedelta(seconds=9))
    invalid = _snapshot(_CE1)
    invalid["basket"]["token_by_symbol"][_CE1] = 999
    recorder.record("snapshot", invalid, start + timedelta(seconds=10))
    recorder.record("tick", _tick(_CE1), start + timedelta(seconds=11))
    recorder.record("snapshot", _snapshot(_CE1), start + timedelta(seconds=13))
    recorder.record("tick", _tick(_CE1), start + timedelta(seconds=14))
    for offset in range(20, 86, 5):
        recorder.record("tick", _tick(_CE1), start + timedelta(seconds=offset))
    recorder.close()

    db = tmp_path / "trades.db"
    db.touch()
    decisions = [
        _row((start + timedelta(seconds=5)).timestamp(), _CE1, "before_gap"),
        _row((start + timedelta(seconds=11)).timestamp(), _CE1, "during_gap"),
        _row((start + timedelta(seconds=15)).timestamp(), _CE1, "restored"),
    ]
    monkeypatch.setattr(audit, "load_candidate_decision_rows", lambda _db: decisions)
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    result = audit.audit_original_session(directory / "2026-11-11.jsonl", db)
    assert result["independent_same_epoch_setups"] == 3
    sixty = [r for r in result["outcomes"] if r["horizon_seconds"] == 60]
    by_time = {int(r["decision_timestamp"]): r for r in sixty}
    for offset in (5, 11):
        item = by_time[int((start + timedelta(seconds=offset)).timestamp())]
        assert item["strict_full_depth_markout"] is None
        assert item["strict_full_depth_status"] == (
            "selected_quote_identity_phase_changed_during_horizon"
        )
    restored = by_time[int((start + timedelta(seconds=15)).timestamp())]
    assert restored["strict_full_depth_markout"] is not None
    assert restored["strict_full_depth_status"] == "observed_bid_path_not_broker_fill"
    epoch = result["epochs"][0]
    assert epoch["full_book_tick_reasons"]["selected_catalog_token_unverified"] == 1
    assert epoch["full_book_token_verified_ticks"] > 0
    assert sum(epoch["full_book_tick_reasons"].values()) == (
        epoch["selected_option_full_book_candidate_ticks"]
    )


@pytest.mark.parametrize("csv_catalog", [False, True])
def test_market_first_snapshot_discovers_without_any_candidate_journal(
    tmp_path, monkeypatch, csv_catalog
):
    # A causal opening breakout is visible in finalized futures history.
    # Its original market decision was 09:36; only the snapshot availability
    # (09:36:01) can authorize a quote observation.
    start = datetime.fromisoformat("2026-11-11T09:15:00+05:30")

    def history(count):
        bars = []
        for i in range(count):
            price = 100.0 if i < 20 else 104.0 + (i - 20) * 0.25
            bars.append(
                {
                    "timestamp": (start + timedelta(minutes=i)).isoformat(),
                    "open": price,
                    "high": price + 0.5,
                    "low": price - 0.5,
                    "close": price,
                    "volume": 100,
                }
            )
        return {_FUT: bars, _SPOT: bars}

    def snapshot(count):
        state = _broker_csv_snapshot(_CE1) if csv_catalog else _snapshot(_CE1)
        for row in state["instruments"]:
            if not csv_catalog and row["tradingsymbol"].endswith(("CE", "PE")):
                row.update(
                    name="NIFTY", instrument_type=row["tradingsymbol"][-2:], lot_size=65
                )
        state["history"] = history(count)
        return state

    folder = tmp_path / "replay_archive"
    archive = ReplayArchive(folder)
    at = start + timedelta(minutes=21, seconds=1)
    archive.record("snapshot", snapshot(21), at)
    for symbol in (_CE1, _PE, _FUT, _SPOT):
        tick = _tick(symbol)
        tick.update(
            source="ws",
            bid_ask_source="ws_full",
            source_timestamp_valid=True,
            timestamp=at.isoformat(),
        )
        archive.record("tick", tick, at)
    for sec in range(5, 901, 5):
        when = at + timedelta(seconds=sec)
        tick = _tick(_CE1)
        tick.update(
            source="ws",
            bid_ask_source="ws_full",
            source_timestamp_valid=True,
            timestamp=when.isoformat(),
        )
        archive.record("tick", tick, when)
    archive.record("snapshot", snapshot(45), start + timedelta(minutes=45, seconds=1))
    archive.close()
    db = tmp_path / "trades.db"
    db.touch()
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(audit, "load_candidate_decision_rows", lambda _: [])
    result = audit.audit_original_session(folder / "2026-11-11.jsonl", db)
    assert result["independent_same_epoch_setups"] == 0
    market = result["epochs"][0]["market_first"]
    assert market["detected"] >= 1
    assert market["verified_future_snapshots"] == 2
    assert market["catalog_csv_token_rows"] == (
        market["catalog_rows"] if csv_catalog else 0
    )
    assert market["max_snapshot_future_bars"] == 45
    assert market["fresh_full_lot_ticks"] > 0
    assert market["journal_matched"] == 0
    first = market["opportunities"][0]
    assert first["decision_at"] == (start + timedelta(minutes=21)).isoformat()
    assert first["capture_delay_seconds"] == 1
    assert first["quote_status"] == "observed_full_lot_markout_not_fill"
    assert first["costs"]["25"]["net_rupees"] < 0
    assert first["actual_risk_and_balance_verified"] is False
    assert market["promotion_eligible"] is False


def test_snapshot_history_never_uses_future_or_provisional_bars():
    from scripts.reporting.market_first_epoch import (
        completed_history,
        source_quote_fresh,
    )

    start = datetime.fromisoformat("2026-11-11T09:15:00+05:30")
    at = start + timedelta(minutes=2)
    base = {"open": 100, "high": 101, "low": 99, "close": 100, "volume": 100}
    snap = {
        "history": {
            _FUT: [
                dict(base, timestamp=start.isoformat()),
                dict(
                    base,
                    timestamp=(start + timedelta(minutes=1)).isoformat(),
                    provisional=True,
                ),
                dict(base, timestamp=at.isoformat()),
            ]
        }
    }
    assert len(completed_history(snap, _FUT, at.timestamp())) == 1
    assert not source_quote_fresh({"timestamp": at.isoformat()}, at.timestamp())
    assert not source_quote_fresh(
        {"timestamp": start.isoformat(), "source_timestamp_valid": True}, at.timestamp()
    )


def test_market_first_dense_futures_ws_minute_uses_only_known_history():
    from scripts.reporting.market_first_epoch import (
        analyze_market_first,
        completed_history,
        observed_futures_minute,
        observed_futures_tick,
    )

    start = datetime.fromisoformat("2026-11-11T09:15:00+05:30")
    moment = start + timedelta(minutes=20)
    history = {
        "history": {
            _FUT: [
                {
                    "timestamp": (start + timedelta(minutes=i)).isoformat(),
                    "open": 100,
                    "high": 100.5,
                    "low": 99.5,
                    "close": 100,
                    "volume": 100,
                }
                for i in range(20)
            ]
        }
    }
    bars = completed_history(history, _FUT, moment.timestamp())
    ticks = [(moment.timestamp() + sec, 104.0, 5) for sec in range(0, 60, 5)]
    assert observed_futures_minute(moment, ticks) is not None
    assert observed_futures_minute(moment, ticks + [None]) is None
    assert observed_futures_minute(moment, ticks[2:]) is None
    assert observed_futures_minute(moment, ticks[:3] + ticks[6:]) is None
    valid_tick = {
        "source": "ws",
        "instrument_token": _TOKENS[_FUT],
        "ltp": 104.0,
        "volume_delta": 5,
        "volume_delta_untrusted": False,
        "volume_delta_reset": False,
        "source_timestamp_valid": True,
        "timestamp": moment.isoformat(),
    }
    assert observed_futures_tick(valid_tick, moment.timestamp(), _TOKENS[_FUT])
    assert (
        observed_futures_tick(
            dict(valid_tick, volume_delta_untrusted=True),
            moment.timestamp(),
            _TOKENS[_FUT],
        )
        is None
    )
    context = {
        "market_first_snapshots": [(moment.timestamp(), _FUT, bars, [])],
        "market_first_futures_ticks": {(_FUT, moment): ticks},
        "end": moment.timestamp() + 600,
        "selections": [(moment.timestamp(), _CE1, _PE, 0)],
        "market_first_lots": {},
        "market_first_full_lot_quotes": {},
    }
    result = analyze_market_first(context, [])
    assert result["ws_discovered"] == 1
    assert result["detected"] == result["timely"] == 1
    row = result["opportunities"][0]
    assert row["decision_at"] == (moment + timedelta(minutes=1)).isoformat()
    assert row["first_observed_at"] == row["decision_at"]
    assert row["quote_status"] == "catalog_lot_unverified"
    assert row["underlying"]["status"] == "missing_forward_path"
    # No retrospective discovery can be called a timely entry.
    late = moment + timedelta(minutes=3)
    later = observed_futures_minute(moment, ticks)
    assert later is not None
    delayed = dict(
        context,
        market_first_snapshots=[(late.timestamp(), _FUT, bars + [later], [])],
        market_first_futures_ticks={},
    )
    result = analyze_market_first(delayed, [])
    assert result["detected"] == 1
    assert result["timely"] == 0
    assert result["opportunities"][0]["quote_status"] == "snapshot_discovery_delayed"


def test_range_excursion_reader_recognizes_actual_mdm_full_book(tmp_path):
    from scripts.reporting.rejected_setup_forward_markout import (
        load_excursion_quote_paths,
    )

    from nifty_scalper_bot.data.market_data_manager import MarketDataManager

    at = datetime.fromisoformat("2026-12-24T10:00:00+05:30")
    recorder = ReplayArchive(tmp_path)
    recorder.record("snapshot", _broker_csv_snapshot(_CE1), at)
    mdm = MarketDataManager(kite=None)
    tick = mdm.normalize_live_tick(dict(_tick(_CE1), timestamp=at), source="ws_full")
    assert tick is not None
    assert tick["source"] == "ws"
    assert tick["bid_ask_source"] == "ws_full"
    for offset, value in enumerate(
        (
            tick,
            dict(tick, source="ws_full"),
            dict(tick, source="poll"),
            dict(tick, source="rest"),
            dict(tick, bid_ask_source="quote"),
            dict(tick, source="ws_full", bid_ask_source="quote"),
            {key: value for key, value in tick.items() if key != "bid_ask_source"},
            dict(tick, instrument_token=999),
        ),
        1,
    ):
        recorder.record("tick", value, at + timedelta(seconds=offset))
    recorder.close()
    _, books, scope_lots = load_excursion_quote_paths(tmp_path / "2026-12-24.jsonl")
    assert scope_lots[(books[_CE1][0][-1], _CE1)] == 65
    assert [row[0] for row in books[_CE1]] == [
        (at + timedelta(seconds=offset)).timestamp() for offset in (1, 2)
    ]


def test_broker_csv_catalog_parser_never_coerces_tick_or_basket_identity():
    from scripts.reporting.market_first_epoch import captured_lots
    from scripts.reporting.rejected_setup_forward_markout import (
        recorded_catalog_positive_int,
    )

    snapshot = _broker_csv_snapshot(_CE1)
    catalog = audit._recorded_option_tokens(snapshot)
    assert catalog[_CE1] == _TOKENS[_CE1]
    assert captured_lots(snapshot, catalog)[_CE1] == 65
    for value in (True, 1.0, 0, -1, "1.0", "+1", "1e3", " 1", "１", "", None):
        assert recorded_catalog_positive_int(value) is None
    assert recorded_catalog_positive_int("101") == 101
    assert recorded_catalog_positive_int(101) == 101
    snapshot["basket"]["token_by_symbol"][_CE1] = str(_TOKENS[_CE1])
    assert audit._selected_snapshot_token(_CE1, snapshot, catalog) is None
    assert (
        audit._recorded_full_book_quote(
            dict(_tick(_CE1), instrument_token=str(_TOKENS[_CE1])), _TOKENS[_CE1]
        )[0]
        == "tick_instrument_token_missing"
    )
    assert (
        audit._recorded_full_book_quote(
            dict(_tick(_CE1), instrument_token=999), _TOKENS[_CE1]
        )[0]
        == "tick_instrument_token_mismatch"
    )
    duplicate = dict(snapshot["instruments"][0], instrument_token="999")
    snapshot["instruments"].append(duplicate)
    assert _CE1 not in audit._recorded_option_tokens(snapshot)


def test_sweep_delay_markout_same_phase_fixed_endpoint_and_cash():
    from scripts.reporting.market_first_epoch import (
        _quote_outcome,
        _sweep_delay_quote_outcomes,
        _sweep_delay_summary,
    )

    at = 1000.0
    phase = 0
    quotes = [
        (at + tick, 100 + tick / 100, 100.1 + tick / 100) for tick in range(0, 301, 2)
    ]
    context = {
        "end": at + 300,
        "selections": [(at, _CE1, _PE, phase)],
        "market_first_lots": {_CE1: 65},
        "market_first_full_lot_quotes": {(phase, _CE1): quotes},
    }
    early = _quote_outcome(context, "CE", at)
    assert early["quote_status"] == "observed_full_lot_markout_not_fill"
    comparisons = _sweep_delay_quote_outcomes(context, "CE", at, early)
    assert set(comparisons) == {"30", "60", "120"}
    for seconds, item in comparisons.items():
        assert item["quote_status"] == "observed_full_lot_markout_not_fill"
        assert item["markout"]["terminal_bid"] == early["markout"]["terminal_bid"]
        assert item["markout"]["entry_ask"] > early["markout"]["entry_ask"]
        assert item["costs"]["25"]["net_rupees"] < early["costs"]["25"]["net_rupees"]
    summary = _sweep_delay_summary(
        [
            {
                "families": ["liquidity_sweep"],
                **early,
                "sweep_delay_quote_outcomes": comparisons,
            }
        ]
    )
    assert summary["baseline_priced"] == 1
    assert summary["delays"]["60"]["paired"] == 1
    assert (
        summary["delays"]["60"]["net_25bps"]["early_sum"]
        == early["costs"]["25"]["net_rupees"]
    )
    assert (
        summary["delays"]["60"]["net_25bps"]["late_sum"]
        == comparisons["60"]["costs"]["25"]["net_rupees"]
    )

    # An eligible original entry does not justify a later entry beyond its cash budget.
    pricey = [q if q[0] != at + 60 else (q[0], 300.0, 300.1) for q in quotes]
    high = {**context, "market_first_full_lot_quotes": {(phase, _CE1): pricey}}
    early_high = _quote_outcome(high, "CE", at)
    late_high = _sweep_delay_quote_outcomes(high, "CE", at, early_high)
    assert late_high["60"]["quote_status"] == "assumed_cash_exceeded"
    # Rotation anywhere before the shared endpoint makes the original unpriced.
    rotated = {
        **context,
        "selections": [(at, _CE1, _PE, phase), (at + 60, _CE1, _PE, 1)],
    }
    early_rotated = _quote_outcome(rotated, "CE", at)
    assert early_rotated["quote_status"] == "selection_rotated"
    assert _sweep_delay_quote_outcomes(rotated, "CE", at, early_rotated) == {}


def test_fixed_otm_neighbor_is_exact_expiry_side_lot_and_strike():
    from scripts.reporting.market_first_epoch import (
        captured_lots,
        captured_otm_neighbors,
    )

    snapshot = _broker_csv_snapshot(_CE1)
    for row in snapshot["instruments"]:
        if row["tradingsymbol"] == _CE1.split(":")[1]:
            row.update(strike="23700.0", expiry="2026-11-03")
        elif row["tradingsymbol"] == _CE2.split(":")[1]:
            row.update(strike="23750.0", expiry="2026-11-03")
    tokens = audit._recorded_option_tokens(snapshot)
    lots = captured_lots(snapshot, tokens)
    assert captured_otm_neighbors(snapshot, tokens, lots)[_CE1] == _CE2
    for row in snapshot["instruments"]:
        if row["tradingsymbol"] == _CE2.split(":")[1]:
            row["expiry"] = "2026-11-10"
    assert _CE1 not in captured_otm_neighbors(snapshot, tokens, lots)


def test_fixed_otm_cash_only_pair_preserves_endpoint_and_scope():
    from scripts.reporting.market_first_epoch import _strike_pair, _strike_pair_summary

    at = 1000.0

    def quotes(ask, move):
        return [
            (at + sec, ask - 0.25 + move * sec / 300, ask + move * sec / 300)
            for sec in range(0, 301, 2)
        ]

    context = {
        "end": at + 300,
        "market_first_lots": {_CE1: 65, _CE2: 65},
        "strike_full_lot_quotes": {
            (0, _CE1): quotes(200, 2),
            (0, _CE2): quotes(100, 5),
        },
        "strike_scopes": [(at, 0, 0, {"CE": (_CE1, _CE2, 102, 1, 101, 1)})],
    }
    pair = _strike_pair(context, "CE", at)
    assert pair["selected"]["cash_eligible"] is True
    assert pair["neighbor"]["cash_eligible"] is True
    summary = _strike_pair_summary([{"strike_pair": pair}])
    assert summary["both_cash_eligible"] == 1
    assert summary["neighbor_cheaper"] == 1
    assert summary["net_50bps"]["neighbor_better"] == 1
    pricey = {
        **context,
        "strike_full_lot_quotes": {
            (0, _CE1): quotes(300, 2),
            (0, _CE2): quotes(100, 5),
        },
    }
    summary = _strike_pair_summary([{"strike_pair": _strike_pair(pricey, "CE", at)}])
    assert summary["neighbor_only_cash_eligible"] == 1
    assert summary["both_cash_eligible"] == 0
    assert summary["net_50bps"]["neighbor_sum"] == 0
    rotated = {
        **context,
        "strike_scopes": [
            *context["strike_scopes"],
            (at + 1, 0, 1, {"CE": (_CE1, _CE2, 102, 2, 101, 1)}),
        ],
    }
    assert _strike_pair(rotated, "CE", at)["status"] == "neighbor_scope_changed"
    empty = {**context, "strike_full_lot_quotes": {(0, _CE1): quotes(200, 2)}}
    summary = _strike_pair_summary([{"strike_pair": _strike_pair(empty, "CE", at)}])
    assert summary["selected_priced"] == 1
    assert summary["neighbor_priced"] == 0
    assert summary["both_priced"] == 0


def test_recorded_neighbor_requires_original_subscription_token_and_generation(
    tmp_path,
):
    start = datetime.fromisoformat("2026-11-03T09:20:00+05:30")
    snapshot = _broker_csv_snapshot(_CE1)
    for row in snapshot["instruments"]:
        if row["tradingsymbol"] == _CE1.split(":")[1]:
            row.update(strike="23700.0", expiry="2026-11-03")
        elif row["tradingsymbol"] == _CE2.split(":")[1]:
            row.update(strike="23750.0", expiry="2026-11-03")
    snapshot["basket"]["option_symbols"] = [_CE1, _CE2, _PE]
    snapshot["subscription_generations"] = {
        _CE1: [_TOKENS[_CE1], 1],
        _CE2: [_TOKENS[_CE2], 1],
    }
    archive = ReplayArchive(tmp_path)
    archive.record("snapshot", snapshot, start)
    for offset, symbol in enumerate((_CE1, _PE, _FUT, _SPOT), 1):
        archive.record("tick", _tick(symbol), start + timedelta(seconds=offset))
    for offset, overrides in (
        (5, {}),
        (6, {"instrument_token": 999}),
        (7, {"_mdm_subscription_generation": 2}),
        (8, {"source": "rest"}),
    ):
        instant = start + timedelta(seconds=offset)
        tick = dict(
            _tick(_CE2),
            timestamp=instant.isoformat(),
            source_timestamp_valid=True,
            _mdm_subscription_generation=1,
        )
        tick.update(overrides)
        archive.record("tick", tick, instant)
    instant = start + timedelta(seconds=8, milliseconds=500)
    archive.record(
        "tick",
        dict(
            _tick(_CE1),
            timestamp=instant.isoformat(),
            source_timestamp_valid=True,
            _mdm_subscription_generation=1,
        ),
        instant,
    )
    snapshot["subscription_generations"] = {}
    archive.record("snapshot", snapshot, start + timedelta(seconds=9))
    instant = start + timedelta(seconds=10)
    archive.record(
        "tick",
        dict(_tick(_CE2), timestamp=instant.isoformat(), source_timestamp_valid=True),
        instant,
    )
    archive.close()
    context = audit._epoch_context(tmp_path / "2026-11-03.jsonl", archive.run_id)
    assert context["strike_scopes"][0][3]["CE"][1] == _CE2
    assert context["strike_scopes"][-1][3] == {}
    assert context["strike_full_lot_quotes"] == {
        (0, _CE2): [((start + timedelta(seconds=5)).timestamp(), 99.0, 101.0)],
        (0, _CE1): [
            ((start + timedelta(seconds=8, milliseconds=500)).timestamp(), 99.0, 101.0)
        ],
    }


def test_fixed_quote_anchor_uses_known_book_and_reports_epoch_gap():
    from datetime import date

    day = date(2026, 11, 3)
    at = datetime.fromisoformat("2026-11-03T10:15:00+05:30").timestamp()
    quotes = [(at + i, 100.0 + i / 100, 100.1 + i / 100) for i in range(0, 601, 2)]
    context = {
        "start": at - 10,
        "end": at + 600,
        "epoch_index": 1,
        "selections": [(at, _CE1, _PE, 0)],
        "market_first_lots": {_CE1: 65},
        "market_first_full_lot_quotes": {(0, _CE1): quotes},
    }
    anchors = [{"time": "10:15:00", "side": "CE"}, {"time": "14:15:00", "side": "PE"}]
    result = audit.audit_quote_anchors([context], day, anchors)
    first = result[0]
    assert first["symbol"] == _CE1
    assert first["horizons"]["60"]["entry_ask"] == 100.1
    assert first["horizons"]["300"]["terminal_bid"] == 103.0
    assert first["horizons"]["600"]["terminal_bid"] == 106.0
    assert first["horizons"]["600"]["mfe_pct"] > first["horizons"]["600"]["mae_pct"]
    assert result[1]["status"] == "valid_epoch_unavailable"
    assert "horizons" not in result[1]
    rotated = {**context, "selections": [(at, _CE1, _PE, 0), (at + 120, _CE2, _PE, 1)]}
    result = audit.audit_quote_anchors([rotated], day, anchors)[0]["horizons"]
    assert result["60"]["status"] == "observed_full_lot_markout_not_fill"
    assert result["300"]["status"] == "selection_rotated"
    assert "entry_ask" not in result["300"]
