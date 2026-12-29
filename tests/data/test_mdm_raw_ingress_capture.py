"""Pre-queue WS receipt fidelity and non-invasive MDM capture wiring."""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import nifty_scalper_bot.config.paths as config_paths
from nifty_scalper_bot.data.market_data_manager import MarketDataManager
from nifty_scalper_bot.storage.replay_archive import verify_raw_ingress_session


def _capture_owner():
    mdm = MarketDataManager.__new__(MarketDataManager)
    mdm._raw_ingress_lock = threading.Lock()
    mdm._raw_ingress_enabled = True
    mdm._raw_ingress_archive = None
    mdm._raw_ingress_count_by_day = {}
    mdm._raw_ingress_capture_errors = 0
    mdm._raw_ingress_day = None
    mdm._symbol_by_token = {}
    mdm._token_to_symbol = {}
    mdm._raw_ws_receipts_total = 0
    mdm._logger = logging.getLogger("test_raw_wire")
    mdm._generation_for_raw_ingress = lambda *_a: 5
    return mdm


def test_raw_capture_defaults_on_only_for_recorded_live(monkeypatch) -> None:
    monkeypatch.delenv("REPLAY_RAW_INGRESS_ENABLED", raising=False)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("REPLAY_CAPTURE_ENABLED", "true")
    assert MarketDataManager(kite=None)._raw_ingress_enabled
    monkeypatch.setenv("REPLAY_CAPTURE_ENABLED", "false")
    assert not MarketDataManager(kite=None)._raw_ingress_enabled
    monkeypatch.setenv("REPLAY_CAPTURE_ENABLED", "true")
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    assert not MarketDataManager(kite=None)._raw_ingress_enabled
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("REPLAY_RAW_INGRESS_ENABLED", "false")
    assert not MarketDataManager(kite=None)._raw_ingress_enabled


def test_raw_capture_precedes_lossy_enqueue_callback(monkeypatch) -> None:
    mdm = _capture_owner()
    mdm._main_loop = SimpleNamespace(is_running=lambda: True)
    observed = []
    mdm._record_raw_ws_receive = lambda *_a: observed.append("receipt")
    mdm._capture_raw_ws_ingress = lambda *_a: observed.append("capture")
    mdm._enqueue_latest_tick_for_drain = lambda *_a: observed.append("queue")
    mdm._enqueue_tick_threadsafe({"instrument_token": 123})
    assert observed == ["receipt", "capture", "queue"]


def test_native_ingress_preserves_preloop_buffer_and_excludes_rest() -> None:
    mdm = _capture_owner()
    mdm._main_loop = None
    observed = []
    mdm._record_raw_ws_receive = lambda *_a: observed.append("receipt")
    mdm._capture_raw_ws_ingress = lambda *_a: observed.append("capture")
    mdm._enqueue_latest_tick_for_drain = lambda *_a: observed.append("queue")
    mdm._emit_priority_summaries_if_due = lambda: None

    mdm._enqueue_tick_threadsafe({"instrument_token": 123})
    assert observed == ["receipt", "capture", "queue"]
    observed.clear()
    mdm._enqueue_tick_threadsafe({"instrument_token": 123, "source": "rest_poll"})
    assert observed == ["queue"]

    observed.clear()
    mdm._main_loop = SimpleNamespace(is_running=lambda: True)
    asyncio.run(mdm.push_tick({"instrument_token": 123, "source": "poll"}))
    assert observed == ["queue"]


def test_raw_wire_capture_preserves_original_nested_depth_and_epoch(
    monkeypatch, tmp_path: Path
) -> None:
    import shutil

    mdm = _capture_owner()
    monkeypatch.setitem(
        MarketDataManager._capture_raw_ws_ingress.__globals__,
        "get_market_session_state",
        lambda _now: "open",
    )
    monkeypatch.setenv("REPLAY_RAW_MAX_SESSION_MB", "128")
    monkeypatch.setattr(config_paths, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=100 * 1024**3),
    )
    mdm._start_raw_ingress_capture()
    wire = {
        "symbol": "NFO:NIFTYOPT",
        "instrument_token": 7,
        "last_price": 120.25,
        "depth": {"buy": [{"price": 120.2, "quantity": 65}]},
    }
    mdm._raw_ws_receipts_total = 1
    mdm._capture_raw_ws_ingress(wire)
    wire["depth"]["buy"][0]["price"] = 9999
    mdm._raw_ws_receipts_total = 2
    mdm._capture_raw_ws_ingress(wire)
    archive = mdm._raw_ingress_archive
    assert archive is not None
    archive.close()

    from datetime import datetime
    from zoneinfo import ZoneInfo

    day = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
    proof = verify_raw_ingress_session(tmp_path / "replay_raw_ingress" / f"{day}.jsonl")
    assert proof["verified"] is True
    assert proof["wire_events"] == 2
    assert mdm.get_raw_ingress_capture_stats()["received_by_symbol_epoch"] == {
        "NFO:NIFTYOPT|7|5": 2
    }
    from nifty_scalper_bot.storage.replay_archive import load_session

    captured = load_session(tmp_path / "replay_raw_ingress" / f"{day}.jsonl")
    assert captured[1]["payload"]["wire"]["depth"]["buy"][0]["price"] == 120.2
    assert captured[2]["payload"]["wire"]["depth"]["buy"][0]["price"] == 9999


def test_raw_capture_reserves_normalized_default_budget(monkeypatch, tmp_path):
    import shutil

    mdm = _capture_owner()
    monkeypatch.setattr(config_paths, "get_data_dir", lambda: tmp_path)
    monkeypatch.setenv("REPLAY_RAW_MAX_SESSION_MB", "1024")
    monkeypatch.delenv("REPLAY_CAPTURE_MAX_SESSION_MB", raising=False)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _path: SimpleNamespace(free=4352 * 1024**2)
    )

    mdm._start_raw_ingress_capture()
    assert mdm._raw_ingress_archive is None
    assert mdm._raw_ingress_capture_errors == 1

    monkeypatch.setenv("REPLAY_CAPTURE_MAX_SESSION_MB", "1024")
    mdm._start_raw_ingress_capture()
    assert mdm._raw_ingress_archive is not None
    mdm._stop_raw_ingress_capture()


def test_raw_capture_uninitialized_or_contended_never_opens_storage(monkeypatch):
    mdm = _capture_owner()
    monkeypatch.setitem(
        MarketDataManager._capture_raw_ws_ingress.__globals__,
        "get_market_session_state",
        lambda _now: "open",
    )

    def forbidden():
        raise AssertionError("disk initialization on tick path")

    monkeypatch.setattr(config_paths, "get_data_dir", forbidden)
    mdm._capture_raw_ws_ingress({"instrument_token": 7})
    assert mdm._raw_ingress_capture_errors == 1
    with mdm._raw_ingress_lock:
        mdm._capture_raw_ws_ingress({"instrument_token": 7})
    assert mdm._raw_ingress_capture_errors == 2
    mdm._raw_ingress_enabled = False
    mdm._capture_raw_ws_ingress({"instrument_token": 7})
    assert mdm._raw_ingress_capture_errors == 2


def test_preloop_ingress_schedules_only_after_real_loop_attachment() -> None:
    mdm = MarketDataManager(broker=None, websocket=None)
    mdm.register_symbol("NSE:NIFTY", 123)
    loop = asyncio.new_event_loop()
    try:
        tick = {"instrument_token": 123, "last_price": 25000.0}
        mdm._enqueue_tick_threadsafe(tick)
        assert mdm._pending_count_locked() == 1
        assert mdm._tick_drain_callbacks_scheduled == 0
        mdm.set_event_loop(loop)
        assert mdm._tick_drain_callbacks_scheduled == 1
        mdm._enqueue_tick_threadsafe(tick)
        assert mdm._pending_count_locked() == 2
        assert mdm._tick_drain_callbacks_scheduled == 1
        loop.run_until_complete(mdm.drain_pending_ticks())
        assert mdm._pending_count_locked() == 0
    finally:
        loop.run_until_complete(mdm.async_stop())
        loop.close()


def test_coalesced_receipts_survive_raw_and_delivered_tick_is_exactly_linked(
    monkeypatch, tmp_path
):
    import shutil
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from nifty_scalper_bot.storage.replay_archive import load_session

    mdm = MarketDataManager(kite=None)
    symbol = "NFO:NIFTY26D2925500CE"
    mdm.register_symbol(symbol, 7)
    mdm._raw_ingress_enabled = True
    monkeypatch.setitem(
        MarketDataManager._capture_raw_ws_ingress.__globals__,
        "get_market_session_state",
        lambda _now: "open",
    )
    monkeypatch.setenv("REPLAY_RAW_MAX_SESSION_MB", "128")
    monkeypatch.setattr(config_paths, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _path: SimpleNamespace(free=100 * 1024**3)
    )
    mdm._start_raw_ingress_capture()
    # Reproduce the production latest-only far-contract path deliberately.
    monkeypatch.setattr(
        mdm,
        "_resolve_tick_key_and_priority",
        lambda _raw: (symbol, 3, "context_or_far", ""),
    )
    monkeypatch.setattr(mdm, "_far_tick_has_headroom_locked", lambda _key: False)
    normalized, delivered = [], []
    monkeypatch.setattr(
        mdm, "_capture_replay_tick", lambda tick: normalized.append(tick)
    )
    mdm.subscribe(symbol, delivered.append)
    at = datetime.now(timezone.utc)
    for price in (100.0, 101.0, 102.0):
        mdm._enqueue_tick_threadsafe(
            {
                "instrument_token": 7,
                "last_price": price,
                "exchange_timestamp": at,
                "depth": {
                    "buy": [{"price": price - 0.05, "quantity": 65}],
                    "sell": [{"price": price + 0.05, "quantity": 65}],
                },
            }
        )
    assert mdm._tick_coalesced_total == 2
    batch = mdm._pop_pending_tick_batch()
    assert len(batch) == 1
    mdm._process_queued_tick(batch[0])
    archive = mdm._raw_ingress_archive
    assert archive is not None
    archive.close()
    day = at.astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat()
    path = tmp_path / "replay_raw_ingress" / f"{day}.jsonl"
    assert verify_raw_ingress_session(path)["wire_events"] == 3
    raw = [row for row in load_session(path) if row["kind"] == "tick"]
    assert [row["payload"]["wire"]["last_price"] for row in raw] == [
        100.0,
        101.0,
        102.0,
    ]
    assert len(normalized) == len(delivered) == 1
    assert normalized[0]["_replay_raw_receipt"] == {
        "run_id": archive.run_id,
        **raw[-1]["payload"]["receipt"],
    }
    assert "_replay_raw_receipt" not in delivered[0]
