import json
from datetime import datetime, timezone

import pytest

from nifty_scalper_bot.storage.replay_archive import (
    ReplayArchive,
    load_session,
    verify_raw_ingress_session,
)


def test_archive_preserves_depth_basket_history_and_sanitizes_config(tmp_path):
    archive = ReplayArchive(tmp_path)
    now = datetime(2026, 10, 1, 4, 0, tzinfo=timezone.utc)
    archive.record(
        "snapshot",
        {
            "basket": {"selected_ce_token": 123},
            "history": {},
            "configuration": {"ORB_TARGET_RR": "1.8"},
        },
        now,
    )
    archive.record(
        "tick",
        {
            "symbol": "NFO:NIFTY26O0125000CE",
            "ltp": 100,
            "depth": {"buy": [{"price": 99, "quantity": 65}]},
            "instrument_token": 123,
        },
        now,
    )
    archive.close()
    events = load_session(tmp_path / "2026-10-01.jsonl")
    assert [row["kind"] for row in events] == ["snapshot", "tick"]
    assert events[1]["payload"]["depth"]["buy"][0]["quantity"] == 65
    assert events[0]["sequence"] < events[1]["sequence"]


def test_archive_rejects_corrupted_or_truncated_event(tmp_path):
    import pytest

    path = tmp_path / "2026-10-01.jsonl"
    path.write_text('{"sequence": 1}\n')
    with pytest.raises(ValueError, match="invalid_replay_event"):
        load_session(path)


def test_capture_environment_excludes_credentials(monkeypatch):
    from nifty_scalper_bot.storage.replay_archive import capture_environment

    monkeypatch.setenv("ORB_TARGET_RR", "1.8")
    monkeypatch.setenv("BROKER_API_KEY", "SECRET")
    monkeypatch.setenv("RISK_API_SECRET", "SECRET")
    monkeypatch.setenv("ADAPTIVE_PROFIT_LOCK_ENABLED", "true")
    monkeypatch.setenv("ADAPTIVE_PROFIT_MIN_POINTS", "3")
    assert capture_environment()["ADAPTIVE_PROFIT_LOCK_ENABLED"] == "true"
    assert capture_environment()["ADAPTIVE_PROFIT_MIN_POINTS"] == "3"
    assert capture_environment()["ORB_TARGET_RR"] == "1.8"
    assert "SECRET" not in json.dumps(capture_environment())


@pytest.mark.parametrize(
    "mode,configured,expected",
    [
        ("LIVE", "true", "true"),
        ("LIVE", "false", "false"),
        ("PAPER", "true", "false"),
        ("LIVE_SIMULATION", "true", "false"),
    ],
)
def test_capture_environment_records_effective_futures_policy(
    monkeypatch, mode, configured, expected
):
    from nifty_scalper_bot.storage.replay_archive import capture_environment

    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "false")
    monkeypatch.setenv("REGIME_FUTURES_LED_ENABLED", configured)
    monkeypatch.delenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED", raising=False)
    assert capture_environment()["REGIME_FUTURES_LED_ENABLED"] == expected
    assert capture_environment()["REGIME_FUTURES_STRUCTURE_V3_ENABLED"] == expected
    monkeypatch.delenv("REGIME_FUTURES_QUIET_RANGE_ENABLED", raising=False)
    assert capture_environment()["REGIME_FUTURES_QUIET_RANGE_ENABLED"] == expected
    monkeypatch.setenv("REGIME_FUTURES_QUIET_RANGE_ENABLED", "false")
    assert capture_environment()["REGIME_FUTURES_QUIET_RANGE_ENABLED"] == "false"
    monkeypatch.setenv("REGIME_FUTURES_STRUCTURE_V3_ENABLED", "false")
    assert capture_environment()["REGIME_FUTURES_STRUCTURE_V3_ENABLED"] == "false"


def test_archive_rejects_missing_tail_even_without_sequence_gap(tmp_path):
    import pytest

    archive = ReplayArchive(tmp_path)
    now = datetime(2026, 10, 1, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {}, now)
    archive.record("tick", {"symbol": "NSE:NIFTY 50", "ltp": 25000}, now)
    archive.close()
    path = tmp_path / "2026-10-01.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        load_session(path)


def test_writer_size_cap_invalidates_evidence(tmp_path):
    import pytest

    archive = ReplayArchive(tmp_path, max_session_bytes=300)
    now = datetime(2026, 10, 1, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {}, now)
    archive.record("tick", {"large": "x" * 1000}, now)
    archive.close()
    assert archive.stats()["failed"] == 1
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        load_session(tmp_path / "2026-10-01.jsonl")


def test_recorder_serializes_only_on_background_writer(tmp_path, monkeypatch):
    """FULL quote conversion must not run on the WebSocket/tick callback."""
    import threading

    import nifty_scalper_bot.storage.replay_archive as archive_module

    observed_threads = []
    original = archive_module.to_json_safe

    def inspect_conversion(payload):
        observed_threads.append(threading.current_thread().name)
        return original(payload)

    monkeypatch.setattr(archive_module, "to_json_safe", inspect_conversion)
    archive = ReplayArchive(tmp_path)
    t = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {"basket": {"selected_ce": "NFO:CE"}}, t)
    for index in range(200):
        archive.record(
            "tick",
            {
                "symbol": "NFO:NIFTY26NOV24000CE",
                "ltp": 101.0 + index / 10,
                "source": "ws",
                "depth": {
                    "buy": [{"price": 100.0, "quantity": 75}],
                    "sell": [{"price": 101.0, "quantity": 75}],
                },
            },
            t,
        )
    archive.close()
    assert observed_threads
    assert set(observed_threads) == {"replay-archive"}
    events = load_session(tmp_path / "2026-11-03.jsonl")
    assert len(events) == 201
    assert events[-1]["sequence"] == 201
    stats = archive.stats()
    assert stats["written"] == 201
    assert stats["failed"] == 0
    assert stats["dropped"] == 0
    assert stats["queue_capacity"] >= 201


def test_recorder_upstream_coalescing_invalidates_replay(tmp_path):
    import pytest

    upstream = {
        "raw_ws_receipts": 10,
        "submitted": 9,
        "processed": 9,
        "dropped": 0,
        "coalesced": 0,
        "legacy_queue_dropped": 0,
    }
    archive = ReplayArchive(tmp_path, upstream_provider=lambda: dict(upstream))
    now = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {"basket": {}}, now)
    archive.record("tick", {"symbol": "NSE:NIFTY", "ltp": 100}, now)
    upstream["raw_ws_receipts"] += 2
    upstream["submitted"] += 2
    upstream["processed"] += 1
    upstream["coalesced"] += 1
    archive.close()
    sidecar = json.loads((tmp_path / f"{archive.run_id}.integrity.json").read_text())
    assert sidecar["upstream_start"]["coalesced"] == 0
    assert sidecar["upstream_latest"]["coalesced"] == 1
    with pytest.raises(ValueError, match="replay_capture_upstream_loss"):
        load_session(tmp_path / "2026-11-03.jsonl")


def test_recorder_reports_bounded_queue_and_writer_lag(tmp_path):
    archive = ReplayArchive(tmp_path, capacity=3)
    now = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {}, now)
    archive.close()
    sidecar = json.loads((tmp_path / f"{archive.run_id}.integrity.json").read_text())
    assert sidecar["max_pending"] >= 1
    assert sidecar["max_pending"] <= 3
    assert sidecar["queue_capacity"] == 3
    assert sidecar["max_writer_lag_ms"] >= 0.0
    assert sidecar["written_by_day"]["2026-11-03"] == 1


def test_archive_freezes_nested_depth_before_writer_runs(tmp_path):
    archive = ReplayArchive(tmp_path)
    instant = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {"basket": {}}, instant)
    raw = {
        "symbol": "NFO:NIFTY26NOV24000PE",
        "ltp": 90.0,
        "depth": {
            "buy": [{"price": 89.95, "quantity": 25}],
            "sell": [{"price": 90.05, "quantity": 50}],
        },
        "ohlc": {"open": 90.0},
    }
    archive.record("tick", raw, instant)
    raw["depth"]["buy"][0]["price"] = 999.0
    raw["ohlc"]["open"] = 999.0
    archive.close()
    observed = load_session(tmp_path / "2026-11-03.jsonl")[1]["payload"]
    assert observed["depth"]["buy"][0]["price"] == 89.95
    assert observed["ohlc"]["open"] == 90.0


def test_replay_headroom_accepts_larger_tape_only_with_disk_reserve(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import nifty_scalper_bot.storage.replay_archive as module

    mib = 1024 * 1024
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda path: SimpleNamespace(free=4 * 1024**3)
    )
    larger = ReplayArchive(tmp_path, max_session_bytes=1024 * mib)
    assert larger.stats()["max_session_bytes"] == 1024 * mib
    assert larger.stats()["capacity_guard"] == "requested"
    larger.close()

    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda path: SimpleNamespace(free=2 * 1024**3)
    )
    fallback = ReplayArchive(tmp_path, max_session_bytes=1024 * mib)
    assert fallback.stats()["max_session_bytes"] == 512 * mib
    assert fallback.stats()["capacity_guard"] == "insufficient_disk_headroom"
    fallback.close()


def test_raw_wire_receipt_verifier_checks_each_symbol_epoch(tmp_path) -> None:
    """Wire evidence must match upstream per-epoch counts and event ordering."""
    from datetime import timedelta

    key = "day_receipt:2026-11-05|NFO:OPT|7|3"
    observed = {key: 0}
    archive = ReplayArchive(
        tmp_path,
        upstream_provider=lambda: {"capture_errors": 0, **observed},
    )
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    archive.record(
        "snapshot",
        {"capture_stream": "raw_ws_ingress", "version": 1},
        at,
    )
    for sequence in (1, 2):
        observed[key] = sequence
        archive.record(
            "tick",
            {
                "capture_stream": "raw_ws_ingress",
                "receipt": {
                    "symbol": "NFO:OPT",
                    "token": 7,
                    "generation": 3,
                    "sequence": sequence,
                },
                "wire": {
                    "instrument_token": 7,
                    "last_price": 100 + sequence,
                    "depth": {"buy": [{"price": 100, "quantity": 75}]},
                },
            },
            at + timedelta(milliseconds=sequence),
        )
    archive.close()
    proof = verify_raw_ingress_session(tmp_path / "2026-11-05.jsonl")
    assert proof["verified"] is True
    assert proof["wire_events"] == 2
    assert proof["counts_by_run_and_contract_epoch"][archive.run_id] == {
        "NFO:OPT|7|3": 2
    }
    assert len(proof["sha256"]) == 64


def test_raw_wire_verifier_rejects_contract_sequence_holes(tmp_path) -> None:
    import pytest

    key = "day_receipt:2026-11-05|NFO:OPT|7|3"
    archive = ReplayArchive(
        tmp_path, upstream_provider=lambda: {"capture_errors": 0, key: 2}
    )
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    archive.record("snapshot", {"capture_stream": "raw_ws_ingress"}, at)
    for sequence in (1, 3):
        archive.record(
            "tick",
            {
                "capture_stream": "raw_ws_ingress",
                "receipt": {
                    "symbol": "NFO:OPT",
                    "token": 7,
                    "generation": 3,
                    "sequence": sequence,
                },
                "wire": {"instrument_token": 7},
            },
            at,
        )
    archive.close()
    with pytest.raises(ValueError, match="raw_ingress_contract_epoch_sequence_gap"):
        verify_raw_ingress_session(tmp_path / "2026-11-05.jsonl")


def test_raw_wire_verifier_rejects_entire_missing_recording_run(tmp_path):
    day = "2026-11-05"
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    key = f"day_receipt:{day}|NFO:OPT|7|3"
    for index in (1, 2):
        counts = {"capture_errors": 0, key: 0}
        archive = ReplayArchive(tmp_path, upstream_provider=lambda: dict(counts))
        archive.record("snapshot", {"capture_stream": "raw_ws_ingress"}, at)
        counts[key] = 1
        archive.record(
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
            at,
        )
        archive.close()
        if index == 1:
            first = archive.run_id
    path = tmp_path / f"{day}.jsonl"
    path.write_text(
        "\n".join(
            line
            for line in path.read_text().splitlines()
            if json.loads(line)["run_id"] == first
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="replay_capture_recording_run_missing"):
        verify_raw_ingress_session(path)


def test_normalized_verifier_rejects_entire_missing_run(tmp_path):
    day = "2026-11-05"
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    for index in (1, 2):
        archive = ReplayArchive(tmp_path)
        archive.record("snapshot", {}, at)
        archive.record("tick", {"symbol": "NSE:NIFTY", "ltp": index}, at)
        archive.close()
        if index == 1:
            first = archive.run_id
    path = tmp_path / f"{day}.jsonl"
    path.write_text(
        "\n".join(
            line
            for line in path.read_text().splitlines()
            if json.loads(line)["run_id"] == first
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="replay_capture_recording_run_missing"):
        load_session(path)


def test_normalized_verifier_rejects_unsettled_writer(tmp_path):
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    archive = ReplayArchive(tmp_path)
    archive.record("snapshot", {}, at)
    archive.close()
    sidecar = tmp_path / f"{archive.run_id}.integrity.json"
    status = json.loads(sidecar.read_text())
    status["pending"] = 1
    sidecar.write_text(json.dumps(status))
    with pytest.raises(ValueError, match="replay_capture_incomplete"):
        load_session(tmp_path / "2026-11-05.jsonl")


def test_raw_wire_verifier_rejects_absent_run_with_no_written_rows(tmp_path):
    day = "2026-11-05"
    at = datetime(2026, 11, 5, 4, 0, tzinfo=timezone.utc)
    key = f"day_receipt:{day}|NFO:OPT|7|3"
    counts = {"capture_errors": 0, key: 0}
    archive = ReplayArchive(tmp_path, upstream_provider=lambda: dict(counts))
    archive.record("snapshot", {"capture_stream": "raw_ws_ingress"}, at)
    counts[key] = 1
    archive.record(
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
        at,
    )
    archive.close()
    # A second run saw receipts but its writer retained no rows. The first
    # valid run cannot certify the second merely because no sequence breaks.
    absent = ReplayArchive(
        tmp_path,
        max_session_bytes=1,
        upstream_provider=lambda: {"capture_errors": 0, key: 0},
    )
    absent.record("snapshot", {"capture_stream": "raw_ws_ingress"}, at)
    absent.close()
    path = tmp_path / f"{absent.run_id}.integrity.json"
    integrity = json.loads(path.read_text())
    integrity["upstream_latest"][key] = 1
    path.write_text(json.dumps(integrity))
    with pytest.raises(ValueError, match="raw_ingress_recording_run_missing"):
        verify_raw_ingress_session(tmp_path / f"{day}.jsonl")
