"""Completed replay compression cannot change or fabricate archived market data."""

import gzip
from datetime import datetime, timedelta, timezone

import pytest

from nifty_scalper_bot.storage.replay_archive import ReplayArchive, load_session
from nifty_scalper_bot.storage.replay_compaction import (
    compact_completed_session,
    compact_prior_sessions,
)

SESSION = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)
AFTER = datetime(2026, 11, 4, 0, 30, tzinfo=timezone.utc)


def _archive(directory, *, upstream_gap=False):
    counters = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
    recorder = ReplayArchive(directory, upstream_provider=lambda: dict(counters))
    recorder.record(
        "snapshot",
        {"basket": {"selected_ce": "NFO:NIFTY26N0323750CE"}, "history": {}},
        SESSION,
    )
    recorder.record(
        "tick",
        {
            "symbol": "NFO:NIFTY26N0323750CE",
            "source": "ws",
            "bid": 28.25,
            "ask": 28.35,
            "depth_available": True,
            "tradable_quote": True,
        },
        SESSION + timedelta(seconds=1),
    )
    counters["coalesced"] = int(upstream_gap)
    recorder.close()
    return directory / "2026-11-03.jsonl"


def test_completed_capture_compacts_losslessly_and_prunes_raw(tmp_path):
    original = _archive(tmp_path)
    expected = load_session(original)
    result = compact_completed_session(original, now=AFTER)
    compressed = tmp_path / "2026-11-03.jsonl.gz"
    assert result["complete_integrity_verified"] is True
    assert result["events"] == 2
    assert compressed.exists()
    assert not original.exists()
    assert load_session(compressed) == expected


def test_live_day_cannot_be_compacted(tmp_path):
    original = _archive(tmp_path)
    with pytest.raises(ValueError, match="live_session_forbidden"):
        compact_completed_session(original, now=SESSION)
    assert original.exists()


def test_corrupt_capture_never_deletes_original(tmp_path):
    original = _archive(tmp_path)
    original.write_text(original.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        compact_completed_session(original, now=AFTER)
    assert original.exists()
    assert not (tmp_path / "2026-11-03.jsonl.gz").exists()


def test_compaction_skips_market_and_preopen_hours(tmp_path):
    original = _archive(tmp_path)
    assert (
        compact_prior_sessions(
            tmp_path, now=datetime(2026, 11, 4, 9, 30, tzinfo=timezone.utc)
        )
        == []
    )
    assert original.exists()


def test_compaction_rejects_corrupted_existing_gzip(tmp_path):
    original = _archive(tmp_path)
    target = tmp_path / "2026-11-03.jsonl.gz"
    target.write_bytes(b"not gzip")
    with pytest.raises((ValueError, OSError)):
        compact_completed_session(original, now=AFTER)
    assert original.exists()


def test_upstream_gap_is_preserved_without_certifying_full_session(tmp_path):
    original = _archive(tmp_path, upstream_gap=True)
    recorded_bytes = original.read_bytes()
    result = compact_completed_session(original, now=AFTER)
    compressed = tmp_path / "2026-11-03.jsonl.gz"
    assert gzip.decompress(compressed.read_bytes()) == recorded_bytes
    assert result["archive_integrity_verified"] is True
    assert result["complete_integrity_verified"] is False
    assert list(result["upstream_issues"].values()) == ["replay_capture_upstream_loss"]
    with pytest.raises(ValueError, match="replay_capture_upstream_loss"):
        load_session(compressed)


def _raw_archive(directory):
    counters = {"capture_errors": 0, "day_receipt:2026-11-03|NFO:OPT|7|3": 0}
    recorder = ReplayArchive(directory, upstream_provider=lambda: dict(counters))
    recorder.record("snapshot", {"capture_stream": "raw_ws_ingress"}, SESSION)
    counters["day_receipt:2026-11-03|NFO:OPT|7|3"] = 1
    recorder.record(
        "tick",
        {
            "capture_stream": "raw_ws_ingress",
            "receipt": {
                "symbol": "NFO:OPT",
                "token": 7,
                "generation": 3,
                "sequence": 1,
            },
            "wire": {"instrument_token": 7},
        },
        SESSION + timedelta(seconds=1),
    )
    recorder.close()
    return directory / "2026-11-03.jsonl"


def test_raw_compaction_uses_independent_receipt_proof(tmp_path):
    from nifty_scalper_bot.storage.replay_archive import verify_raw_ingress_session

    original = _raw_archive(tmp_path)
    expected = original.read_bytes()
    result = compact_completed_session(original, now=AFTER, raw_ingress=True)
    compacted = original.with_suffix(".jsonl.gz")
    assert result["complete_integrity_verified"] is True
    assert result["events"] == 2
    assert result["wire_events"] == 1
    assert result["integrity_scope"] == "locally_received_wire_observations"
    assert gzip.decompress(compacted.read_bytes()) == expected
    assert not original.exists()
    assert verify_raw_ingress_session(compacted)["wire_events"] == 1


def test_raw_compaction_refuses_invalid_receipt_even_if_bytes_restore(tmp_path):
    import json

    original = _raw_archive(tmp_path)
    sidecar = next(tmp_path.glob("*.integrity.json"))
    record = json.loads(sidecar.read_text())
    record["upstream_latest"]["capture_errors"] = 1
    sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="raw_ingress_capture_error_observed"):
        compact_completed_session(original, now=AFTER, raw_ingress=True)
    assert original.exists()
    assert not original.with_suffix(".jsonl.gz").exists()


def test_compaction_rejects_symlink_targets_without_changing_source(tmp_path):
    original = _raw_archive(tmp_path)
    target = original.with_suffix(".jsonl.gz")
    unrelated = tmp_path / "other-data"
    unrelated.write_bytes(b"keep")
    target.symlink_to(unrelated)
    with pytest.raises(ValueError, match="target_symlink"):
        compact_completed_session(original, now=AFTER, raw_ingress=True)
    assert original.exists()
    assert unrelated.read_bytes() == b"keep"
