"""Prove off-market Google Drive backups preserve replay evidence and fail closed."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.ops.research_jobs import partition_replay_runs
from nifty_scalper_bot.storage.replay_archive import ReplayArchive, load_session
from nifty_scalper_bot.storage.replay_compaction import compact_completed_session
from nifty_scalper_bot.storage.replay_drive_backup import backup_prior_sessions

IST = ZoneInfo("Asia/Kolkata")
SESSION = datetime(2026, 11, 4, 9, 15, tzinfo=IST)
AFTER = datetime(2026, 11, 5, 1, 0, tzinfo=IST)


def _source(tmp_path: Path) -> Path:
    directory = tmp_path / "replay_archive"
    archive = ReplayArchive(
        directory,
        upstream_provider=lambda: {
            "dropped": 0,
            "coalesced": 0,
            "legacy_queue_dropped": 0,
        },
    )
    archive.record(
        "snapshot",
        {
            "basket": {"selected_ce": "NFO:NIFTY26N0923850CE"},
            "initial_balance": 100000,
        },
        SESSION,
    )
    archive.record(
        "tick",
        {"symbol": "NFO:NIFTY26N0923850CE", "ltp": 100.5},
        SESSION,
    )
    archive.close()
    original = directory / "2026-11-04.jsonl"
    assert len(load_session(original)) == 2
    result = compact_completed_session(original, now=AFTER)
    assert result["complete_integrity_verified"] is True
    return directory / "2026-11-04.jsonl.gz"


def _fake_rclone(remote_data: dict[str, bytes]):
    def execute(args, **_kwargs):
        operation = args[1]
        if operation == "copyto":
            remote_data[args[3]] = Path(args[2]).read_bytes()
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if operation == "md5sum":
            data = remote_data[args[2]]
            md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
            return subprocess.CompletedProcess(
                args, 0, stdout=f"{md5}  file\n", stderr=""
            )
        raise AssertionError(operation)

    return execute


def test_uploads_verified_tape_and_integrity_with_no_live_io(tmp_path, monkeypatch):
    source = _source(tmp_path)
    (tmp_path / "research" / "fidelity").mkdir(parents=True)
    (tmp_path / "research" / "fidelity" / "2026-11-04.json").write_text(
        json.dumps({"archive_integrity_verified": True})
    )
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which",
        lambda _name: "/usr/bin/rclone",
    )
    remote = {}
    fake = _fake_rclone(remote)
    before_open = backup_prior_sessions(
        tmp_path,
        remote="niftybackup:",
        now=SESSION,
        runner=fake,
    )
    assert before_open == []
    assert not remote

    reports = backup_prior_sessions(
        tmp_path, remote="niftybackup:", now=AFTER, runner=fake
    )
    assert reports[0]["status"] == "uploaded_verified"
    assert reports[0]["files"] == 4
    prefix = "niftybackup:2026/2026-11-04/"
    assert remote[prefix + "2026-11-04.jsonl.gz"] == source.read_bytes()
    assert prefix + "capture-fidelity.json" in remote
    assert prefix + "2026-11-04.manifest.json" in remote
    assert any(key.endswith(".integrity.json") for key in remote)
    receipt = json.loads(
        (tmp_path / "replay_drive_backups" / "2026-11-04.receipt.json").read_text()
    )
    assert receipt["remote_md5_verified"] is True
    assert receipt["session_date_ist"] == "2026-11-04"
    # No retransfers once an immutable, verified receipt is present.
    assert (
        backup_prior_sessions(tmp_path, remote="niftybackup:", now=AFTER, runner=fake)
        == []
    )


def test_checksum_mismatch_never_marks_uploaded_or_removes_source(
    tmp_path, monkeypatch
):
    source = _source(tmp_path)
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which",
        lambda _name: "/usr/bin/rclone",
    )

    def corrupt_remote(args, **_kwargs):
        if args[1] == "copyto":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            args, 0, stdout=f"{'0' * 32}  file\n", stderr=""
        )

    with pytest.raises(ValueError, match="remote_checksum_mismatch"):
        backup_prior_sessions(
            tmp_path,
            remote="niftybackup:",
            now=AFTER,
            runner=corrupt_remote,
        )
    assert source.exists()
    assert not (tmp_path / "replay_drive_backups" / "2026-11-04.receipt.json").exists()


def test_unconfigured_and_invalid_remotes_are_safe(tmp_path, monkeypatch):
    _source(tmp_path)
    assert backup_prior_sessions(tmp_path, remote="", now=AFTER) == []
    with pytest.raises(ValueError, match="remote_name_invalid"):
        backup_prior_sessions(tmp_path, remote="nifty:; rm -rf /", now=AFTER)
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which",
        lambda _name: None,
    )
    with pytest.raises(RuntimeError, match="rclone_not_installed"):
        backup_prior_sessions(tmp_path, remote="niftybackup:", now=AFTER)


@pytest.mark.parametrize("bad_tape", [b"not-gzip", gzip.compress(b"[]\n")])
def test_bad_older_tape_cannot_block_verified_newer_backup(
    tmp_path, monkeypatch, bad_tape
):
    source = _source(tmp_path)
    older = source.with_name("2026-11-03.jsonl.gz")
    older.write_bytes(bad_tape)
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which",
        lambda _name: "/usr/bin/rclone",
    )
    remote = {}
    reports = backup_prior_sessions(
        tmp_path, remote="niftybackup:", now=AFTER, runner=_fake_rclone(remote)
    )
    assert [(r["day"], r["status"]) for r in reports] == [
        ("2026-11-03", "invalid_archive_retained"),
        ("2026-11-04", "uploaded_verified"),
    ]
    assert older.read_bytes() == bad_tape
    assert not any("2026-11-03" in key for key in remote)
    assert remote["niftybackup:2026/2026-11-04/" + source.name] == source.read_bytes()
    assert not (tmp_path / "replay_drive_backups" / "2026-11-03.receipt.json").exists()


def test_mixed_integrity_backup_preserves_quotes_but_replays_only_clean_runs(
    tmp_path, monkeypatch
):
    archive_dir = tmp_path / "replay_archive"
    clean_tick = {
        "symbol": "NFO:NIFTY26NOVFUT",
        "bid": 22757.85,
        "ask": 22758.00,
        "depth": {
            "buy": [{"price": 22757.85, "quantity": 65}],
            "sell": [{"price": 22758.00, "quantity": 130}],
        },
    }
    runs = []
    for i in range(2):
        counters = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
        tape = ReplayArchive(archive_dir, upstream_provider=lambda: dict(counters))
        received = SESSION + timedelta(minutes=i)
        tape.record("snapshot", {"basket": {}}, received)
        tape.record("tick", clean_tick, received)
        counters["coalesced"] = i
        tape.close()
        runs.append(tape.run_id)
    compact = compact_completed_session(archive_dir / "2026-11-04.jsonl", now=AFTER)
    assert compact["archive_integrity_verified"] is True
    assert compact["complete_integrity_verified"] is False

    orphan = archive_dir / "orphan.integrity.json"
    orphan.write_text(json.dumps({"written_by_day": {"2026-11-04": 1}}))
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which", lambda _: None
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    binary = tmp_path / ".local/bin/rclone"
    binary.parent.mkdir(parents=True)
    binary.touch(mode=0o700)
    remote = {}
    fake = _fake_rclone(remote)

    def runner(args, **kwargs):
        assert args[0] == str(binary)
        return fake(args, **kwargs)

    result = backup_prior_sessions(
        tmp_path, remote="niftybackup:", now=AFTER, runner=runner
    )
    assert result[0]["status"] == "uploaded_verified"
    assert result[0]["upstream_issues"] == 1

    restored = tmp_path / "restored"
    restored.mkdir()
    for address, content in remote.items():
        (restored / address.rsplit("/", 1)[-1]).write_bytes(content)
    manifest = json.loads((restored / "2026-11-04.manifest.json").read_text())
    assert manifest["archive_integrity_verified"] is True
    assert manifest["upstream_verified_runs"] == 1
    assert manifest["upstream_issues"] == {runs[1]: "replay_capture_upstream_loss"}
    assert not (restored / orphan.name).exists()

    unavailable = {}
    replay = partition_replay_runs(
        restored / "2026-11-04.jsonl.gz", tmp_path / "replay", unavailable=unavailable
    )
    assert [run for run, _ in replay] == [runs[0]]
    assert list(unavailable) == [runs[1]]
    assert load_session(replay[0][1])[1]["payload"] == clean_tick


def test_source_changed_after_first_copy_prevents_commit_manifest(
    tmp_path, monkeypatch
):
    source = _source(tmp_path)
    monkeypatch.setattr(
        "nifty_scalper_bot.storage.replay_drive_backup.shutil.which",
        lambda _: "/usr/bin/rclone",
    )
    remote = {}
    fake = _fake_rclone(remote)

    def change_source(args, **kwargs):
        if args[1] == "copyto" and args[2].endswith(".integrity.json"):
            source.write_bytes(b"unexpected replacement")
        return fake(args, **kwargs)

    with pytest.raises(ValueError, match="source_changed_before_manifest"):
        backup_prior_sessions(
            tmp_path, remote="niftybackup:", now=AFTER, runner=change_source
        )
    assert not any(key.endswith(".manifest.json") for key in remote)
    assert not (tmp_path / "replay_drive_backups" / "2026-11-04.receipt.json").exists()
