"""A fixed multi-session manifest reuses the existing single-flight worker."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from nifty_scalper_bot.ops import research_jobs as jobs


def _request(day: str, digest: str) -> dict:
    return {
        "id": "batch-" + day,
        "days": 1,
        "mode": "epoch_audit",
        "session_date": day,
        "expected_uncompressed_sha256": digest * 64,
        "allow_partial_epochs": True,
    }


def _manifest() -> dict:
    return {
        "epoch_audit_queue": [
            _request("2026-12-14", "a"),
            _request("2026-12-17", "b"),
        ]
    }


def _status(root: Path, item: dict, state: str) -> dict:
    result = {
        **jobs.validate_request(
            item, now=datetime.fromisoformat("2026-12-28T19:00:00+05:30")
        ),
        "state": state,
        "requested_work_completed": state == "completed",
    }
    jobs.write_json(root / "data/research" / item["id"] / "status.json", result)
    return result


def test_queue_uses_existing_single_flight_and_retains_partial(tmp_path, monkeypatch):
    payload = _manifest()
    first, second = payload["epoch_audit_queue"]
    after_close = datetime.fromisoformat("2026-12-28T19:00:00+05:30")

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return after_close.astimezone(tz)

    monkeypatch.setattr(jobs, "datetime", Clock)
    launched = []

    def launch(root, item, **kwargs):
        launched.append(item["id"])
        return _status(root, item, "queued")

    monkeypatch.setattr(jobs, "start_job", launch)
    assert jobs.start_manifest_job(tmp_path, payload)["id"] == first["id"]
    assert jobs.start_manifest_job(tmp_path, payload)["id"] == first["id"]
    _status(tmp_path, first, "partial")
    assert jobs.start_manifest_job(tmp_path, payload)["id"] == second["id"]
    _status(tmp_path, second, "completed")
    final = jobs.start_manifest_job(tmp_path, payload)
    assert final["state"] == "partial"
    assert final["requested_work_completed"] is False
    assert launched == [first["id"], first["id"], second["id"]]


def test_queue_validates_whole_manifest_before_launch(tmp_path, monkeypatch):
    after_close = datetime.fromisoformat("2026-12-28T19:00:00+05:30")

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return after_close.astimezone(tz)

    monkeypatch.setattr(jobs, "datetime", Clock)
    payload = _manifest()
    payload["epoch_audit_queue"][1]["expected_uncompressed_sha256"] = "bad"
    monkeypatch.setattr(
        jobs, "start_job", lambda *_a, **_k: pytest.fail("invalid queue launched")
    )
    with pytest.raises(ValueError):
        jobs.start_manifest_job(tmp_path, payload)
    assert not (tmp_path / "data").exists()


def test_retained_status_is_exact_pinned_child_without_relaunch(tmp_path, monkeypatch):
    payload = _manifest()
    manifest = tmp_path / "deploy/research_request.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(payload))
    first, second = payload["epoch_audit_queue"]
    _status(tmp_path, first, "partial")
    _status(tmp_path, second, "completed")
    monkeypatch.setattr(
        jobs, "start_job", lambda *_a, **_k: pytest.fail("read launched")
    )
    statuses = jobs.read_manifest_epoch_statuses(tmp_path)
    assert [s["id"] for s in statuses] == [first["id"], second["id"]]
    damaged = dict(second, expected_uncompressed_sha256="c" * 64)
    _status(tmp_path, damaged, "completed")
    assert [s["id"] for s in jobs.read_manifest_epoch_statuses(tmp_path)] == [
        first["id"]
    ]


def test_manifest_rejects_duplicate_session_and_id_without_launch(
    tmp_path, monkeypatch
):
    for bad in ("id", "session_date"):
        payload = _manifest()
        first, second = payload["epoch_audit_queue"]
        second[bad] = first[bad]
        monkeypatch.setattr(
            jobs, "start_job", lambda *_a, **_k: pytest.fail("launched")
        )
        with pytest.raises(ValueError, match="epoch_audit_queue_invalid"):
            jobs.start_manifest_job(tmp_path, payload)


def test_seven_pinned_children_admitted_but_eighth_rejected(tmp_path, monkeypatch):
    """An additional same-day job keeps all existing work and the hard cap."""
    after_close = datetime.fromisoformat("2026-12-29T19:00:00+05:30")

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return after_close.astimezone(tz)

    monkeypatch.setattr(jobs, "datetime", Clock)
    queue = [_request(f"2026-12-{day:02d}", "a") for day in range(14, 19)]
    today = _request("2026-12-29", "b")
    today["quote_anchors"] = [{"time": "10:30:02", "side": "PE"}]
    payload = {"epoch_audit_queue": [today, *queue]}
    for item in queue:
        _status(tmp_path, item, "partial")
    launched = []

    def launch(root, item, **kwargs):
        launched.append(item["id"])
        return {"state": "queued", "id": item["id"]}

    monkeypatch.setattr(jobs, "start_job", launch)
    assert jobs.start_manifest_job(tmp_path, payload)["id"] == today["id"]
    assert launched == [today["id"]]
    raw = _request("2026-12-28", "c")
    raw.update(
        raw_gap_only=True,
        allow_partial_epochs=True,
        verify_raw_ingress=True,
        quote_anchors=[{"time": "10:15:00", "side": "CE"}],
    )
    payload["epoch_audit_queue"].append(raw)
    jobs.write_json(
        tmp_path / "data/research" / today["id"] / "status.json",
        {**jobs.validate_request(today, now=after_close), "state": "partial"},
    )
    assert jobs.start_manifest_job(tmp_path, payload)["id"] == raw["id"]
    assert launched == [today["id"], raw["id"]]
    payload["epoch_audit_queue"].append(_request("2026-12-22", "c"))
    with pytest.raises(ValueError, match="epoch_audit_queue_invalid"):
        jobs.start_manifest_job(tmp_path, payload)
    assert launched == [today["id"], raw["id"]]
