"""Replaying multiple captured process runs must preserve each run's state."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from nifty_scalper_bot.backtesting.runtime_research import validate_replay_epochs
from nifty_scalper_bot.ops.research_jobs import partition_replay_runs
from nifty_scalper_bot.storage.replay_archive import ReplayArchive, archive_fingerprint


def _snapshot() -> dict:
    return {
        "instruments": [{"instrument_token": 1}],
        "basket": {"selected_ce": "NFO:NIFTY26OCT22600CE"},
        "effective_settings": {"risk": {"enabled": True}},
        "runner_config": {"strategy": "test"},
        "initial_balance": 15000.0,
        "initial_positions": [],
    }


def _record_two_runs(tmp_path):
    now = datetime.fromisoformat("2026-10-21T10:00:00+05:30")
    for offset in (0, 2):
        archive = ReplayArchive(
            tmp_path / "archive",
            upstream_provider=lambda: {
                "dropped": 0,
                "coalesced": 0,
                "legacy_queue_dropped": 0,
            },
        )
        archive.record("snapshot", _snapshot(), now + timedelta(minutes=offset))
        archive.record(
            "tick",
            {"symbol": "NFO:NIFTY26OCT22600CE", "ltp": 100 + offset},
            now + timedelta(minutes=offset + 1),
        )
        archive.close()
    return tmp_path / "archive" / "2026-10-21.jsonl"


def test_same_day_restart_replays_as_two_isolated_epochs(tmp_path):
    path = _record_two_runs(tmp_path)
    before = archive_fingerprint(path)
    with pytest.raises(ValueError, match="replay_multiple_runs_unrestored_state"):
        validate_replay_epochs(path)

    runs = partition_replay_runs(path, tmp_path / "epochs")
    assert len(runs) == 2
    assert runs[0][0] != runs[1][0]
    for _run_id, epoch_path in runs:
        event_count, first, snapshots = validate_replay_epochs(epoch_path)
        assert (event_count, snapshots) == (2, 1)
        assert first["initial_positions"] == []
        assert epoch_path.stem == "2026-10-21"
    assert archive_fingerprint(path) == before


def test_partition_replaces_stale_shards_without_duplicate_ticks(tmp_path):
    path = _record_two_runs(tmp_path)
    destination = tmp_path / "epochs"
    first = partition_replay_runs(path, destination)
    second = partition_replay_runs(path, destination)
    assert first == second
    assert all(validate_replay_epochs(epoch)[0] == 2 for _, epoch in second)


def test_compressed_two_run_session_preserves_epoch_partition(tmp_path):
    from nifty_scalper_bot.storage.replay_compaction import (
        compact_completed_session,
    )

    source = _record_two_runs(tmp_path)
    compact_completed_session(
        source,
        now=datetime.fromisoformat("2026-10-22T10:00:00+05:30"),
    )
    compressed = source.with_name(source.name + ".gz")
    runs = partition_replay_runs(compressed, tmp_path / "epochs")
    assert len(runs) == 2
    for run_id, epoch in runs:
        assert epoch.suffix == ".jsonl"
        assert epoch.name == "2026-10-21.jsonl"
        assert validate_replay_epochs(epoch)[0] == 2
    assert not source.exists()


def test_single_epoch_reuses_original_verified_archive(tmp_path):
    now = datetime.fromisoformat("2026-10-21T10:00:00+05:30")
    archive = ReplayArchive(tmp_path / "archive")
    archive.record("snapshot", _snapshot(), now)
    archive.close()
    path = tmp_path / "archive" / "2026-10-21.jsonl"

    runs = partition_replay_runs(path, tmp_path / "epochs")
    assert runs == [(archive.run_id, path)]
    assert not (tmp_path / "epochs").exists()


def test_single_clean_epoch_does_not_hide_missing_requested_epoch(tmp_path):
    now = datetime.fromisoformat("2026-10-21T10:00:00+05:30")
    archive = ReplayArchive(
        tmp_path / "archive",
        upstream_provider=lambda: {
            "dropped": 0,
            "coalesced": 0,
            "legacy_queue_dropped": 0,
        },
    )
    archive.record("snapshot", _snapshot(), now)
    archive.close()
    path = tmp_path / "archive" / "2026-10-21.jsonl"
    before = archive_fingerprint(path)
    unavailable = {}

    runs = partition_replay_runs(
        path, tmp_path / "epochs", unavailable=unavailable, epoch_indexes=[1, 2]
    )

    assert [run_id for run_id, _ in runs] == [archive.run_id]
    assert unavailable == {
        "epoch-02": {
            "error_code": "replay_epoch_not_recorded",
            "epoch_index": 2,
        }
    }
    assert archive_fingerprint(path) == before


def test_corrupt_archive_is_not_partitioned(tmp_path):
    path = tmp_path / "2026-10-21.jsonl"
    path.write_text('{"bad": true}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        partition_replay_runs(path, tmp_path / "epochs")
    assert not (tmp_path / "epochs").exists()


def test_research_worker_runs_each_epoch_without_live_credentials(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    path = _record_two_runs(tmp_path)
    before = archive_fingerprint(path)
    archive_dir = tmp_path / "data" / "replay_archive"
    archive_dir.mkdir(parents=True)
    for item in path.parent.iterdir():
        (archive_dir / item.name).write_bytes(item.read_bytes())
    monkeypatch.setattr(
        "nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path / "data"
    )
    sessions = []

    def worker(command, **kwargs):
        session = command[command.index("--session") + 1]
        output = command[command.index("--output") + 1]
        sessions.append(session)
        assert kwargs["env"]["ENABLE_LIVE"] == "false"
        assert kwargs["env"]["ALLOW_REAL_BROKER"] == "false"
        assert "KITE_API_KEY" not in kwargs["env"]
        assert "--compare-adaptive" in command
        assert command[command.index("--stress-bps") + 1 :] == ["10", "25", "50"]
        (Path(output) / "paired-comparison.json").write_text(
            '{"state":"MODELED_COMPARISON_ONLY","stress":[]}',
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", worker)
    report = run_recorded_replays(
        tmp_path,
        {
            "id": "epoch-fixture",
            "start": "2026-10-21",
            "end": "2026-10-21",
        },
    )
    assert report["completed_sessions"] == 2
    assert report["failed_sessions"] == 0
    assert report["state"] == "completed"
    assert report["live_equivalent"] is False
    assert len(set(sessions)) == 2
    scratch = tmp_path / "data/research/epoch-fixture/runtime/2026-10-21/_epochs"
    assert not scratch.exists()
    assert archive_fingerprint(path) == before


def test_partition_rejects_reentry_of_a_previous_process_run(tmp_path):
    path = _record_two_runs(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    repeated = dict(rows[1])
    repeated["sequence"] += 1
    repeated["available_at"] = "2026-10-21T10:04:00+05:30"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(repeated) + "\n")
    identity = rows[0]["run_id"]
    sidecar = path.parent / f"{identity}.integrity.json"
    counters = json.loads(sidecar.read_text())
    counters["written_by_day"]["2026-10-21"] += 1
    sidecar.write_text(json.dumps(counters))
    destination = tmp_path / "epochs"
    with pytest.raises(ValueError, match="replay_epoch_noncontiguous"):
        partition_replay_runs(path, destination)
    assert not destination.exists()


def test_partition_preserves_unrestored_open_position_as_independent_blocker(
    tmp_path,
):
    path = _record_two_runs(tmp_path)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    second_run = events[-1]["run_id"]
    for event in events:
        if event["run_id"] == second_run and event["kind"] == "snapshot":
            event["payload"]["initial_positions"] = [{"quantity": 65}]
    path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n",
        encoding="utf-8",
    )
    epochs = partition_replay_runs(path, tmp_path / "epochs")
    assert len(epochs) == 2
    assert validate_replay_epochs(epochs[0][1])[0] == 2
    with pytest.raises(ValueError, match="replay_initial_positions_unsupported"):
        validate_replay_epochs(epochs[1][1])


def _mark_recorded_coalesce(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    affected, unaffected = rows[0]["run_id"], rows[-1]["run_id"]
    for run_id, coalesces in ((affected, 1), (unaffected, 0)):
        sidecar = path.parent / f"{run_id}.integrity.json"
        integrity = json.loads(sidecar.read_text())
        counts = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
        integrity.update(
            upstream_start=counts,
            upstream_latest={**counts, "coalesced": coalesces},
        )
        sidecar.write_text(json.dumps(integrity))
    return affected, unaffected


def test_gap_reporting_salvages_only_verified_separate_epochs(tmp_path):
    path = _record_two_runs(tmp_path)
    affected, unaffected = _mark_recorded_coalesce(path)
    before = archive_fingerprint(path)
    with pytest.raises(ValueError, match="replay_capture_upstream_loss"):
        partition_replay_runs(path, tmp_path / "strict")

    unavailable = {}
    usable = partition_replay_runs(path, tmp_path / "partial", unavailable=unavailable)
    assert [run for run, _ in usable] == [unaffected]
    assert validate_replay_epochs(usable[0][1])[0] == 2
    assert list(unavailable) == [affected]
    excluded = unavailable[affected]
    assert excluded["error_code"] == "replay_capture_upstream_loss"
    assert excluded["epoch_index"] == 1
    assert excluded["first_observed_ts"] < excluded["last_observed_ts"]
    assert archive_fingerprint(path) == before

    # A second epoch without trustworthy loss counters must not be called clean.
    sidecar = path.parent / f"{unaffected}.integrity.json"
    integrity = json.loads(sidecar.read_text())
    integrity.pop("upstream_latest")
    sidecar.write_text(json.dumps(integrity))
    assert (
        partition_replay_runs(path, tmp_path / "unproven", unavailable=unavailable)
        == []
    )
    assert (
        unavailable[unaffected]["error_code"] == "replay_upstream_accounting_unverified"
    )

    integrity["written_by_day"]["2026-10-21"] += 1
    sidecar.write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        partition_replay_runs(path, tmp_path / "broken", unavailable={})


def test_worker_reports_partial_not_completed_when_an_epoch_is_unavailable(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )
    from nifty_scalper_bot.ops.research_jobs import run_recorded_replays

    path = _record_two_runs(tmp_path)
    affected, unaffected = _mark_recorded_coalesce(path)
    archive_dir = tmp_path / "archive"
    data = tmp_path / "data"
    data.mkdir()
    archive_dir.rename(data / "replay_archive")
    monkeypatch.setattr("nifty_scalper_bot.config.paths.get_data_dir", lambda: data)
    used = []

    def worker(command, **kwargs):
        session = Path(command[command.index("--session") + 1])
        used.append(json.loads(session.read_text().splitlines()[0])["run_id"])
        output = Path(command[command.index("--output") + 1])
        (output / "paired-comparison.json").write_text(
            '{"state":"MODELED_COMPARISON_ONLY","stress":[]}', encoding="utf-8"
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("nifty_scalper_bot.ops.research_jobs.subprocess.run", worker)
    report = run_recorded_replays(
        tmp_path, {"id": "gap-fixture", "start": "2026-10-21", "end": "2026-10-21"}
    )
    assert used == [unaffected]
    assert report["state"] == "partial"
    assert report["completed_sessions"] == 1
    assert report["unavailable_sessions"] == 1
    assert report["full_requested_period_covered"] is False
    assert report["available_sessions_fully_processed"] is False
    [excluded] = [s for s in report["sessions"] if s["state"] == "unavailable"]
    assert excluded["run_id"] == affected
    assert excluded["error_code"] == "replay_capture_upstream_loss"
    assert excluded["epoch_index"] == 1
    [completed] = [s for s in report["sessions"] if s["state"] == "completed"]
    assert completed["epoch_index"] == 2
    assert completed["run_id"] == unaffected
    assert (
        tmp_path / "data/research/gap-fixture/runtime/2026-10-21/result-epoch-02"
    ).is_dir()
    status, missing, _completed = runtime_research_log_lines(
        {"mode": "runtime", "runtime_replay": report}
    )
    assert json.loads(status.split(" ", 1)[1])["unavailable_sessions"] == 1
    assert json.loads(missing.split(" ", 1)[1])["epoch_index"] == 1
    assert json.loads(_completed.split(" ", 1)[1])["epoch_index"] == 2
    assert (
        json.loads(missing.split(" ", 1)[1])["last_observed_ts"]
        == excluded["last_observed_ts"]
    )


def test_explicit_replay_excludes_unknown_upstream_accounting(
    tmp_path,
):
    now = datetime.fromisoformat("2026-10-21T10:00:00+05:30")
    archive = ReplayArchive(tmp_path / "archive")
    archive.record("snapshot", _snapshot(), now)
    archive.close()
    path = tmp_path / "archive" / "2026-10-21.jsonl"
    unavailable = {}
    assert (
        partition_replay_runs(path, tmp_path / "epochs", unavailable=unavailable) == []
    )
    assert (
        unavailable[archive.run_id]["error_code"]
        == "replay_upstream_accounting_unverified"
    )
    assert partition_replay_runs(path, tmp_path / "legacy") == [(archive.run_id, path)]


def test_targeted_replay_counts_epochs_before_excluding_gaps(tmp_path, monkeypatch):
    from nifty_scalper_bot.ops import research_jobs

    path = _record_two_runs(tmp_path)
    affected, unaffected = _mark_recorded_coalesce(path)
    before = archive_fingerprint(path)
    unavailable = {}
    runs = partition_replay_runs(
        path, tmp_path / "selected", unavailable=unavailable, epoch_indexes=[1, 2, 3]
    )
    assert [run for run, _ in runs] == [unaffected]
    assert runs[0][1].parent.name == "epoch-02"
    assert validate_replay_epochs(runs[0][1])[0] == 2
    assert unavailable[affected]["error_code"] == "replay_capture_upstream_loss"
    assert unavailable["epoch-03"]["error_code"] == "replay_epoch_not_recorded"
    assert archive_fingerprint(path) == before

    archive = tmp_path / "replay_archive"
    path.parent.rename(archive)
    monkeypatch.setattr("nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path)
    observed = []

    def replay(
        root,
        epoch_path,
        out,
        env,
        interpreter,
        deadline,
        *,
        slippage_scenarios,
        preserve_captured_portfolio,
    ):
        assert preserve_captured_portfolio is False
        observed.append((epoch_path.parent.name, out.name, slippage_scenarios))
        assert env["ALLOW_NETWORK"] == "false"
        assert env["ALLOW_REAL_BROKER"] == "false"
        assert env["ENABLE_LIVE_TRADING"] == "false"
        return {"state": "completed"}

    monkeypatch.setattr(research_jobs, "_run_captured_baseline_stress", replay)
    report = research_jobs.run_recorded_replays(
        tmp_path,
        {
            "id": "selected",
            "start": "2026-10-21",
            "end": "2026-10-21",
            "profile": "captured_baseline",
            "epoch_indexes": [2],
        },
    )
    assert observed == [("epoch-02", "result-epoch-02", (25,))]
    assert report["state"] == "completed"
    assert report["requested_epochs_fully_processed"] is True
    assert report["available_sessions_fully_processed"] is False
    assert report["full_requested_period_covered"] is False
    assert report["sessions"] == [
        {
            "date": "2026-10-21",
            "run_id": unaffected,
            "state": "completed",
            "epoch_index": 2,
        }
    ]
    from nifty_scalper_bot.infra.market_research_report import (
        runtime_research_log_lines,
    )

    header, row = runtime_research_log_lines(
        {"id": "selected", "mode": "runtime", "runtime_replay": report}
    )
    assert json.loads(header.split(" ", 1)[1])["requested_epoch_indexes"] == [2]
    assert json.loads(row.split(" ", 1)[1])["epoch_index"] == 2


def test_deferred_epoch_keeps_original_index_after_gap(tmp_path, monkeypatch):
    from nifty_scalper_bot.ops import research_jobs

    archive = tmp_path / "replay_archive"
    archive.mkdir()
    path = archive / "2026-10-21.jsonl"
    path.touch()
    shard = tmp_path / "epoch-02" / path.name
    monkeypatch.setattr("nifty_scalper_bot.config.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        research_jobs,
        "partition_replay_runs",
        lambda *args, **kwargs: [("second-run", shard)],
    )
    clock = iter([0.0, 1.0, 1501.0])
    monkeypatch.setattr(research_jobs.time, "monotonic", lambda: next(clock))
    report = research_jobs.run_recorded_replays(
        tmp_path,
        {"id": "deferred", "start": "2026-10-21", "end": "2026-10-21"},
    )
    assert report["budget_exhausted"] is True
    assert report["deferred_epoch"] == 2
    assert report["completed_sessions"] == 0
