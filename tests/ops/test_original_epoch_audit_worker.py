"""Bounded, source-pinned host-local epoch audit through the existing worker."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from nifty_scalper_bot.ops.research_jobs import (
    _same_request_definition,
    require_epoch_audit_offmarket,
    validate_request,
)

_DAY = "2026-11-11"
_SHA = "048bb7d03bd2ac021fe204c06c34bb8542fd678d4ee5968a41376979eb1e5922"


def _payload() -> dict:
    return {
        "id": "original-epoch-test",
        "days": 1,
        "mode": "epoch_audit",
        "session_date": _DAY,
        "expected_uncompressed_sha256": _SHA,
    }


def test_quote_anchor_requests_are_bounded_pinned_and_immutable():
    clock = datetime.fromisoformat("2026-11-13T18:00:00+05:30")
    anchors = [{"time": "13:54:01", "side": "CE"}, {"time": "10:15:00", "side": "PE"}]
    fixed = validate_request({**_payload(), "quote_anchors": anchors}, now=clock)
    assert fixed["quote_anchors"] == list(reversed(anchors))
    assert not _same_request_definition(fixed, validate_request(_payload(), now=clock))
    for invalid in (
        [],
        anchors + [anchors[0]],
        [{"time": "14:00:00", "side": "CE", "price": 100}],
        [{"time": "09:14:59", "side": "PE"}],
        [{"time": "15:30:00", "side": "PE"}],
        [{"time": "13:00:00", "side": "BOTH"}],
        [{"time": f"10:00:{i:02d}", "side": "PE"} for i in range(25)],
    ):
        with pytest.raises(ValueError):
            validate_request({**_payload(), "quote_anchors": invalid}, now=clock)
    with pytest.raises(ValueError):
        validate_request(
            {"id": "wrong", "mode": "runtime", "quote_anchors": anchors}, now=clock
        )


def test_epoch_request_requires_sha_day_and_offmarket_clock():
    after_close = datetime.fromisoformat("2026-11-13T18:00:00+05:30")
    request = validate_request(_payload(), now=after_close)
    assert request["session_date"] == _DAY
    assert request["expected_uncompressed_sha256"] == _SHA
    assert request["mode"] == "epoch_audit"
    partial = validate_request(
        {**_payload(), "allow_partial_epochs": True}, now=after_close
    )
    assert partial["allow_partial_epochs"] is True
    assert not _same_request_definition(request, partial)
    raw = validate_request({**_payload(), "verify_raw_ingress": True}, now=after_close)
    assert raw["verify_raw_ingress"] is True
    assert not _same_request_definition(request, raw)

    for invalid in (
        {**_payload(), "days": 2},
        {**_payload(), "expected_uncompressed_sha256": None},
        {**_payload(), "expected_uncompressed_sha256": "a" * 63},
        {**_payload(), "session_date": None},
        {**_payload(), "profile": "captured_baseline"},
        {**_payload(), "extra_untrusted_path": "/tmp/tape"},
        {**_payload(), "allow_partial_epochs": "true"},
        {**_payload(), "verify_raw_ingress": "true"},
        {"id": "invalid", "days": 1, "mode": "runtime", "verify_raw_ingress": True},
        {"id": "invalid", "days": 1, "mode": "runtime", "allow_partial_epochs": True},
    ):
        with pytest.raises(ValueError):
            validate_request(invalid, now=after_close)

    for blocked in (
        "2026-11-13T05:00:00+05:30",
        "2026-11-13T09:30:00+05:30",
        "2026-11-13T16:59:59+05:30",
    ):
        with pytest.raises(ValueError, match="epoch_audit_off_market_only"):
            validate_request(_payload(), now=datetime.fromisoformat(blocked))
    with pytest.raises(ValueError, match="epoch_audit_insufficient_offmarket_budget"):
        validate_request(
            _payload(), now=datetime.fromisoformat("2026-11-13T03:59:00+05:30")
        )
    for permitted in ("2026-11-13T02:59:00+05:30", "2026-11-13T17:00:00+05:30"):
        require_epoch_audit_offmarket(datetime.fromisoformat(permitted))


def test_epoch_request_rejects_digest_substitution_and_other_modes():
    baseline = _payload()
    changed = {**baseline, "expected_uncompressed_sha256": "f" * 64}
    assert not _same_request_definition(baseline, changed)
    with pytest.raises(ValueError, match="source_digest_only_valid"):
        validate_request(
            {**_payload(), "mode": "runtime"},
            now=datetime.fromisoformat("2026-11-13T18:00:00+05:30"),
        )


def test_deployed_manifest_validates_without_freezing_request_rotation():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "deploy/research_request.json").read_text())
    from nifty_scalper_bot.ops.research_jobs import _manifest_epoch_queue

    queue = _manifest_epoch_queue(manifest)
    for item in queue if queue is not None else [manifest]:
        day = item.get("session_date", "2026-11-27")
        request = validate_request(
            item, now=datetime.fromisoformat(f"{day}T18:00:00+05:30")
        )
        assert request["id"] == item["id"]
        if item["id"] == "research-20261111-exact-full-depth-epoch-01":
            assert request["mode"] == "epoch_audit"
            assert request["session_date"] == _DAY
            assert request["expected_uncompressed_sha256"] == _SHA


@pytest.mark.parametrize(
    ("partial", "raw_unavailable"), [(False, False), (True, False), (True, True)]
)
def test_worker_reads_original_local_tape_without_broker_or_archive_fetch(
    tmp_path, monkeypatch, partial, raw_unavailable
):
    from scripts import run_research_job as worker

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    data_dir = tmp_path / "data"
    folder = data_dir / "replay_archive"
    folder.mkdir(parents=True)
    tape = folder / f"{_DAY}.jsonl.gz"
    tape.write_bytes(b"original-unmodified-tape")
    source_bytes = tape.read_bytes()
    journal = data_dir / "trades.db"
    journal.write_bytes(b"canonical-unmodified-journal")
    captured = []

    anchors = [{"time": "10:15:00", "side": "PE"}, {"time": "13:54:01", "side": "CE"}]
    at = datetime.fromisoformat(f"{_DAY}T10:15:00+05:30").timestamp()

    def audit(
        session,
        trade_db,
        *,
        expected_uncompressed_sha256,
        allow_partial_epochs=False,
        quote_anchors=None,
    ):
        captured.append(
            (
                session,
                trade_db,
                expected_uncompressed_sha256,
                allow_partial_epochs,
                quote_anchors,
            )
        )
        return {
            "session_date_ist": _DAY,
            "source_uncompressed_sha256": _SHA,
            "original_epoch_count": 3 if partial else 2,
            "analysed_epoch_count": 2,
            "unavailable_epochs": (
                [
                    {
                        "run_id": "f" * 32,
                        "epoch_index": 2,
                        "error_code": "replay_capture_upstream_loss",
                        "first_observed_ts": 1.0,
                        "last_observed_ts": 2.0,
                    }
                ]
                if partial
                else []
            ),
            "original_writer_integrity_verified": True,
            **(
                {
                    "quote_anchor_audit": [
                        {
                            **anchors[0],
                            "status": "epoch_observed",
                            "epoch_index": 1,
                            "symbol": "NFO:NIFTY26NOV25200PE",
                            "horizons": {
                                **{
                                    k: {"status": "selection_rotated"}
                                    for k in ("180", "300", "600")
                                },
                                "60": {
                                    "status": "observed_full_lot_markout_not_fill",
                                    "entry_ask": 30.0,
                                    "terminal_bid": 32.0,
                                    "mfe_pct": 10.0,
                                    "mae_pct": -2.0,
                                    "entry_age_s": 0.1,
                                    "terminal_age_s": 0.5,
                                    "forward_quotes": 35,
                                    "lot": 65,
                                    "net_25bps": 65.0,
                                    "net_50bps": 55.0,
                                },
                            },
                            "strike_pair_5m": {"status": "neighbor_scope_changed"},
                            "secret": "NEVER_ARCHIVE_ANCHOR_SECRET",
                        },
                        {**anchors[1], "status": "valid_epoch_unavailable"},
                    ]
                }
                if quote_anchors
                else {}
            ),
            "journal_same_day_decision_rows": 40,
            "journal_assigned_same_epoch_decision_rows": 39,
            "journal_excluded_before_canonicalization": 4,
            "journal_canonicalized_decision_rows": 35,
            "independent_same_epoch_setups": 30,
            "grouped_outcomes": [
                {
                    "strategy": "smc",
                    "horizon_seconds": 60,
                    "strict_full_depth_valid": 4,
                    "strict_full_depth_missing": 26,
                }
            ],
            "epochs": [
                {
                    "epoch_index": 1,
                    "first_observed_ts": at - 30,
                    "last_observed_ts": at + 1000,
                    "run_id": "b" * 32,
                    "archive_sha256": "c" * 64,
                    "selected_quote_context_available": True,
                    "basket_segments": 1,
                    "verified_basket_segments": 1,
                    "canonical_decision_rows": 20,
                    "independent_setups": 15,
                    "canonical_inclusion_funnel": {
                        "source_decision_rows": 20,
                        "canonicalized_decision_rows": 18,
                        "excluded_before_canonicalization": 2,
                        "exclusion_reasons": {"missing_owned_setup_id": 2},
                        "independent_setup_count": 15,
                        "repeated_decisions_collapsed": 3,
                    },
                    "event_count": 100,
                    "snapshot_count": 2,
                    "writer_integrity_verified": True,
                    "full_book_token_verified_ticks": 22,
                    "full_book_tick_reasons": {"recorded_full_book_token_verified": 22},
                },
                {
                    "epoch_index": 3 if partial else 2,
                    "run_id": "d" * 32,
                    "archive_sha256": "e" * 64,
                    "selected_quote_context_available": False,
                    "basket_segments": 2,
                    "verified_basket_segments": 1,
                    "canonical_decision_rows": 19,
                    "independent_setups": 15,
                    "canonical_inclusion_funnel": {
                        "source_decision_rows": 19,
                        "canonicalized_decision_rows": 17,
                        "excluded_before_canonicalization": 2,
                        "exclusion_reasons": {"missing_owned_strategy": 2},
                        "independent_setup_count": 15,
                        "repeated_decisions_collapsed": 2,
                    },
                    "event_count": 200,
                    "snapshot_count": 2,
                    "writer_integrity_verified": True,
                    "full_book_token_verified_ticks": 50,
                    "full_book_tick_reasons": {"recorded_full_book_token_verified": 50},
                },
            ],
            "outcomes": [{"symbol": "NFO:PRIVATE", "markout": {"entry_ask": 10}}],
            "promotion_eligible": False,
            "actual_broker_fills_verified": False,
        }

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.require_epoch_audit_offmarket",
        lambda moment: None,
    )
    monkeypatch.setattr(
        "scripts.validate_epoch_structural_markouts.audit_original_session",
        audit,
    )
    payload = {**_payload(), "allow_partial_epochs": True} if partial else _payload()
    if not raw_unavailable:
        payload["quote_anchors"] = anchors
    if partial:
        payload["verify_raw_ingress"] = True
        raw_dir = data_dir / "replay_raw_ingress"
        raw_dir.mkdir()
        raw_tape = raw_dir / f"{_DAY}.jsonl"
        raw_tape.write_bytes(b"raw-original")
        if raw_unavailable:
            import gzip

            (raw_dir / f"{_DAY}.jsonl.gz").write_bytes(gzip.compress(b"")[:-8])

        def verify(path):
            assert path == raw_tape
            return {
                "verified": True,
                "sha256": "a" * 64,
                "wire_events": 123,
                "counts_by_run_and_contract_epoch": {
                    "private-run": {"NFO:PRIVATE": 123}
                },
            }

        if not raw_unavailable:
            monkeypatch.setattr(
                "nifty_scalper_bot.storage.replay_archive.verify_raw_ingress_session",
                verify,
            )
    result = worker.run_worker(payload, tmp_path / "no-credentials.env")
    assert captured == [
        (tape, journal, _SHA, partial, None if raw_unavailable else anchors)
    ]
    assert result["state"] == ("partial" if partial else "completed")
    assert result["requested_work_completed"] is (not partial)
    assert result["epoch_audit_completed"] is (not partial)
    assert result["epoch_audit_partial"] is partial
    assert result["backtest_completed"] is False
    assert result["promotion_eligible"] is False
    assert result["epoch_audit"]["original_epoch_count"] == (3 if partial else 2)
    assert result["epoch_audit"]["analysed_epoch_count"] == 2
    assert len(result["epoch_audit"]["unavailable_epochs"]) == int(partial)
    epochs = result["epoch_audit"]["epochs"]
    assert [epoch["epoch_index"] for epoch in epochs] == ([1, 3] if partial else [1, 2])
    assert epochs[0]["selected_quote_context_available"] is True
    assert epochs[1]["selected_quote_context_available"] is False
    assert epochs[0]["archive_sha256"] == "c" * 64
    assert result["epoch_audit"]["grouped_outcomes"][0]["strict_full_depth_valid"] == 4
    assert "outcomes" not in result["epoch_audit"]
    # Exercise the actual worker projection, not a hand-built relay status.
    header, *published_epochs = [
        json.loads(line.split(" ", 1)[1]) for line in runtime_research_log_lines(result)
    ]
    assert header["journal_excluded_before_canonicalization"] == 4
    assert header["journal_canonicalized_decision_rows"] == 35
    assert header["epoch_audit_partial"] is partial
    assert header["promotion_eligible"] is False
    if not raw_unavailable:
        assert (
            header["quote_anchor_audit"][0]["horizons"]["300"]["status"]
            == "selection_rotated"
        )
        assert header["quote_anchor_audit"][0]["horizons"]["60"]["net_50bps"] == 55.0
        assert header["quote_anchor_audit"][1]["status"] == "valid_epoch_unavailable"
        assert "NEVER_ARCHIVE_ANCHOR_SECRET" not in json.dumps(header)
        bad = {**result, "quote_anchors": list(reversed(anchors))}
        assert "quote_anchor_audit" not in json.loads(
            runtime_research_log_lines(bad)[0].split(" ", 1)[1]
        )
    else:
        assert "quote_anchor_audit" not in header
    if raw_unavailable:
        assert header["raw_ingress"] == {
            "status": "unavailable",
            "reason": "raw_ingress_verification_failed",
        }
    elif partial:
        assert header["raw_ingress"] == {
            "status": "verified",
            "sha256": "a" * 64,
            "wire_events": 123,
            "recording_runs": 1,
        }
        assert "NFO:PRIVATE" not in str(header["raw_ingress"])
        assert raw_tape.read_bytes() == b"raw-original"
    else:
        assert "raw_ingress" not in header
    assert [
        epoch["canonical_inclusion_funnel"]["exclusion_reasons"]
        for epoch in published_epochs
    ] == [{"missing_owned_setup_id": 2}, {"missing_owned_strategy": 2}]
    assert [
        epoch["canonical_inclusion_funnel"]["canonicalized_decision_rows"]
        for epoch in published_epochs
    ] == [18, 17]
    assert "NFO:PRIVATE" not in str(published_epochs)
    private = json.loads(
        (data_dir / "research/original-epoch-test/epoch_audit.json").read_text()
    )
    assert private["outcomes"][0]["symbol"] == "NFO:PRIVATE"
    assert tape.read_bytes() == source_bytes
    assert journal.read_bytes() == b"canonical-unmodified-journal"


def test_worker_fails_closed_on_live_mode_and_missing_original(tmp_path, monkeypatch):
    from scripts import run_research_job as worker

    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    with pytest.raises(ValueError, match="epoch_audit_requires_shadow"):
        worker.run_worker(_payload(), tmp_path / "unused.env")

    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(
        "nifty_scalper_bot.ops.research_jobs.require_epoch_audit_offmarket",
        lambda moment: None,
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(ValueError, match="epoch_audit_canonical_data_dir_missing"):
        worker.run_worker(_payload(), tmp_path / "unused.env")
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="epoch_audit_original_tape_missing"):
        worker.run_worker(_payload(), tmp_path / "unused.env")


def test_systemd_epoch_audit_inherits_only_canonical_data_path(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops import research_jobs

    root = tmp_path / "checkout"
    root.mkdir()
    actual = tmp_path / "outside-checkout" / "market-evidence"
    actual.mkdir(parents=True)
    config = tmp_path / "protected" / "bot.env"
    config.parent.mkdir()
    config.write_text(
        f'DATA_DIR="{actual}"\nBROKER_API_KEY=SENSITIVE_DO_NOT_EXPORT\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("DATA_DIR", "/stale-parent-value")
    assert research_jobs._configured_epoch_data_dir(root, str(config)) == (
        actual.resolve()
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(research_jobs.subprocess, "run", fake_run)
    research_jobs._launch_systemd_worker(
        root,
        {"id": "strict-epoch", "mode": "epoch_audit"},
        interpreter=root / "python",
        env_file=str(config),
    )
    assert len(calls) == 1
    assert f"--setenv=DATA_DIR={actual.resolve()}" in calls[0]
    assert "--setenv=EXECUTION_MODE=SHADOW" in calls[0]
    assert "--property=CPUWeight=5" in calls[0]
    assert "--property=IOWeight=10" in calls[0]
    assert "SENSITIVE_DO_NOT_EXPORT" not in str(calls[0])
    assert "BROKER_API_KEY" not in str(calls[0])


def test_canonical_data_dir_rejects_unsupported_indirections(tmp_path, monkeypatch):
    from nifty_scalper_bot.ops.research_jobs import _configured_epoch_data_dir

    monkeypatch.delenv("DATA_DIR", raising=False)
    env_file = tmp_path / "operator.env"
    for bad in ("relative/path", "$HOME/recordings"):
        env_file.write_text(f"DATA_DIR={bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="epoch_audit_data_dir_"):
            _configured_epoch_data_dir(tmp_path, str(env_file))
    env_file.write_text("BROKER_API_KEY=UNREAD\n", encoding="utf-8")
    assert (
        _configured_epoch_data_dir(tmp_path, str(env_file))
        == (tmp_path / "data").resolve()
    )


def test_raw_proof_missing_or_invalid_is_explicit_and_does_not_invent_data(
    tmp_path, monkeypatch
):
    from scripts import run_research_job as worker

    assert worker._raw_ingress_proof(tmp_path, _DAY) == {
        "status": "unavailable",
        "reason": "raw_ingress_archive_missing",
    }
    folder = tmp_path / "replay_raw_ingress"
    folder.mkdir()
    (folder / f"{_DAY}.jsonl").write_bytes(b"not-verified")
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_archive.verify_raw_ingress_session",
        lambda _path: {"verified": False, "wire_events": 0},
    )
    assert worker._raw_ingress_proof(tmp_path, _DAY) == {
        "status": "unavailable",
        "reason": "raw_ingress_proof_invalid",
    }


def test_raw_proof_truncated_gzip_is_unavailable(tmp_path):
    import gzip

    from scripts import run_research_job as worker

    folder = tmp_path / "replay_raw_ingress"
    folder.mkdir()
    # Empty valid gzip payload minus the complete trailer: EOFError during read.
    (folder / f"{_DAY}.jsonl.gz").write_bytes(gzip.compress(b"")[:-8])
    assert worker._raw_ingress_proof(tmp_path, _DAY) == {
        "status": "unavailable",
        "reason": "raw_ingress_verification_failed",
    }


def test_raw_gap_request_is_bounded_immutable_and_requires_both_proofs():
    clock = datetime.fromisoformat("2026-11-13T18:00:00+05:30")
    anchors = [{"time": "10:15:00", "side": "CE"}]
    base = {
        **_payload(),
        "quote_anchors": anchors,
        "allow_partial_epochs": True,
        "verify_raw_ingress": True,
    }
    raw = validate_request({**base, "raw_gap_only": True}, now=clock)
    assert raw["raw_gap_only"] is True
    assert not _same_request_definition(raw, validate_request(base, now=clock))
    for patch in (
        {"allow_partial_epochs": False},
        {"verify_raw_ingress": False},
        {"raw_gap_only": "yes"},
        {"mode": "runtime"},
        {"quote_anchors": []},
        {"raw_gap_only": False},
    ):
        with pytest.raises(ValueError):
            validate_request({**base, "raw_gap_only": True, **patch}, now=clock)


def test_raw_gap_worker_uses_raw_only_and_reports_separate_namespace(
    tmp_path, monkeypatch
):
    from scripts import run_research_job as worker
    from scripts import validate_epoch_structural_markouts as original
    from scripts.reporting import raw_gap_quote_audit as gap

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    root = tmp_path / "checkout"
    data = tmp_path / "canonical_data"
    normalized = data / "replay_archive" / f"{_DAY}.jsonl"
    raw = data / "replay_raw_ingress" / f"{_DAY}.jsonl"
    for path in (normalized, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    monkeypatch.setattr(worker, "ROOT", root)
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setattr(
        original,
        "audit_original_session",
        lambda *_a, **_k: pytest.fail("normalized replay rerun"),
    )
    import nifty_scalper_bot.ops.research_jobs as jobs

    monkeypatch.setattr(jobs, "require_epoch_audit_offmarket", lambda _: None)
    anchors = [{"time": "10:15:00", "side": "CE"}]
    request = validate_request(
        {
            **_payload(),
            "quote_anchors": anchors,
            "allow_partial_epochs": True,
            "verify_raw_ingress": True,
            "raw_gap_only": True,
        },
        now=datetime.fromisoformat("2026-11-13T18:00:00+05:30"),
    )
    start = datetime.fromisoformat(f"{_DAY}T10:14:00+05:30").timestamp()

    def inspect(tape, wire, **kw):
        assert tape == normalized and wire == raw
        assert kw == {"expected_uncompressed_sha256": _SHA, "anchors": anchors}
        return {
            "scope": "raw_ws_receipt_markout_not_runtime_replay",
            "session_date_ist": _DAY,
            "source_uncompressed_sha256": _SHA,
            "original_writer_integrity_verified": True,
            "original_epoch_count": 2,
            "raw_ingress": {
                "status": "verified",
                "sha256": "b" * 64,
                "wire_events": 100,
                "recording_runs": 1,
            },
            "raw_gap_epochs": [
                {
                    "epoch_index": 1,
                    "run_id": "a" * 32,
                    "first_observed_ts": start,
                    "last_observed_ts": start + 700,
                    "writer_integrity_verified": True,
                }
            ],
            "raw_run_by_anchor": [{**anchors[0], "raw_run_id": "c" * 32}],
            "raw_gap_quote_anchor_audit": [
                {
                    **anchors[0],
                    "status": "epoch_observed",
                    "epoch_index": 1,
                    "symbol": "NFO:NIFTY26NOV25200CE",
                    "horizons": {
                        str(n): {"status": "no_tradable_exact_contract_quotes"}
                        for n in (60, 180, 300, 600)
                    },
                }
            ],
            "runtime_replay_completed": False,
            "actual_broker_fills_verified": False,
            "promotion_eligible": False,
        }

    monkeypatch.setattr(gap, "audit_raw_gap_quotes", inspect)
    result = worker.run_worker(request, root / "env")
    assert result["requested_work_completed"] is True
    assert result["epoch_audit_completed"] is False
    assert result["runtime_replay_completed"] is False
    assert (root / "data/research/original-epoch-test/raw_gap_audit.json").is_file()
    assert not (root / "data/research/original-epoch-test/epoch_audit.json").exists()
    header = json.loads(runtime_research_log_lines(result)[0].split(" ", 1)[1])
    assert header["raw_gap_only"] is True
    assert header["raw_gap_quote_anchor_audit"][0]["raw_run_id"] == "c" * 32
    assert "quote_anchor_audit" not in header
    assert header["analysed_epoch_count"] == 0
    assert header["promotion_eligible"] is False
    result["raw_ingress"]["sha256"] = "not-a-digest"
    rejected = json.loads(runtime_research_log_lines(result)[0].split(" ", 1)[1])
    assert "raw_gap_quote_anchor_audit" not in rejected
