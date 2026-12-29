"""Raw-gap observations never certify the missing normalized replay."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.storage.replay_archive import ReplayArchive

IST = ZoneInfo("Asia/Kolkata")
DAY = "2026-12-28"
BASE = datetime(2026, 12, 28, 10, 14, 40, tzinfo=IST)
CE = "NFO:NIFTY26DEC25200CE"
PE = "NFO:NIFTY26DEC25200PE"
FUT = "NFO:NIFTY26DECFUT"
TOKENS = {CE: 101, PE: 102, FUT: 103}


def _snapshot(*, generation=3, select=CE):
    return {
        "instruments": [
            {
                "exchange": "NFO",
                "tradingsymbol": s.split(":")[1],
                "name": "NIFTY",
                "instrument_type": s[-2:] if s != FUT else "FUT",
                "instrument_token": str(t),
                "lot_size": "65",
            }
            for s, t in TOKENS.items()
        ],
        "basket": {
            "selected_ce": select,
            "selected_pe": PE,
            "futures_symbol": FUT,
            "token_by_symbol": TOKENS,
        },
        "subscription_generations": {s: [t, generation] for s, t in TOKENS.items()},
    }


def _archives(
    tmp_path,
    *,
    wrong_generation=False,
    stale=False,
    rotate=False,
    loss=True,
    ambiguous_raw=False,
    restart=False,
    short_book=False,
):
    normalized = tmp_path / "normalized"
    raw = tmp_path / "raw"
    counters = {"dropped": 0, "coalesced": 0, "legacy_queue_dropped": 0}
    archive = ReplayArchive(normalized, upstream_provider=lambda: dict(counters))
    archive.record("snapshot", _snapshot(), BASE)
    if rotate:
        archive.record(
            "snapshot", _snapshot(generation=4), BASE + timedelta(seconds=40)
        )
    if loss:
        counters["coalesced"] = 1
    archive.record("tick", {"symbol": CE}, BASE + timedelta(seconds=665))
    archive.close()
    generation = 4 if wrong_generation else 3
    key = f"day_receipt:{DAY}|{CE}|101|{generation}"
    count = {key: 0}
    writer = ReplayArchive(
        raw, upstream_provider=lambda: {"capture_errors": 0, **count}
    )
    writer.record("snapshot", {"capture_stream": "raw_ws_ingress", "version": 1}, BASE)
    for i in range(0, 665, 2):
        at = BASE + timedelta(seconds=i + 1)
        if restart and i == 100:
            writer.close()
            count[key] = 0
            writer = ReplayArchive(
                raw, upstream_provider=lambda: {"capture_errors": 0, **count}
            )
            writer.record(
                "snapshot",
                {"capture_stream": "raw_ws_ingress", "version": 1},
                at - timedelta(milliseconds=100),
            )
        count[key] += 1
        bid = 100.0 if i < 20 else 110.0
        wire = {
            "instrument_token": 101,
            "mode": "full",
            "exchange_timestamp": (
                at - timedelta(seconds=10 if stale else 0.25)
            ).isoformat(),
            "depth": {
                "buy": [{"price": bid - j, "quantity": 65} for j in range(5)],
                "sell": [{"price": bid + 1 + j, "quantity": 65} for j in range(5)],
            },
        }
        if ambiguous_raw:
            wire["exchange_timestamp"] = at.replace(tzinfo=None).isoformat()
        if short_book:
            wire["depth"]["sell"][0]["quantity"] = 64
        writer.record(
            "tick",
            {
                "capture_stream": "raw_ws_ingress",
                "receipt": {
                    "symbol": CE,
                    "token": 101,
                    "generation": generation,
                    "sequence": count[key],
                },
                "wire": wire,
            },
            at,
        )
    writer.close()
    return normalized / f"{DAY}.jsonl", raw / f"{DAY}.jsonl"


def _audit(tmp_path, **kwargs):
    from scripts.reporting.raw_gap_quote_audit import audit_raw_gap_quotes
    from scripts.validate_epoch_structural_markouts import _semantic_sha256

    normalized, raw = _archives(tmp_path, **kwargs)
    return audit_raw_gap_quotes(
        normalized,
        raw,
        expected_uncompressed_sha256=_semantic_sha256(normalized),
        anchors=[{"time": "10:15:00", "side": "CE"}],
    )


def test_raw_gap_prices_observed_original_receipts_only(tmp_path):
    report = _audit(tmp_path)
    assert report["scope"] == "raw_ws_receipt_markout_not_runtime_replay"
    assert report["original_writer_integrity_verified"] is True
    assert report["raw_ingress"]["status"] == "verified"
    assert report["actual_broker_fills_verified"] is False
    assert report["promotion_eligible"] is False
    assert report["raw_gap_epochs"][0]["epoch_index"] == 1
    row = report["raw_gap_quote_anchor_audit"][0]
    assert row["symbol"] == CE
    mark = row["horizons"]["300"]
    assert mark["status"] == "observed_full_lot_markout_not_fill"
    assert mark["entry_ask"] == 101.0
    assert mark["terminal_bid"] == 110.0
    assert mark["net_50bps"] > 0


@pytest.mark.parametrize(
    "case",
    ["wrong_generation", "stale", "ambiguous_raw", "rotate", "restart", "short_book"],
)
def test_raw_gap_never_bridges_unproved_clock_selection_or_generation(tmp_path, case):
    report = _audit(tmp_path, **{case: True})
    row = report["raw_gap_quote_anchor_audit"][0]
    assert row["horizons"]["300"]["status"] != "observed_full_lot_markout_not_fill"


def test_raw_gap_does_not_reaudit_an_already_valid_epoch(tmp_path):
    report = _audit(tmp_path, loss=False)
    assert report["raw_gap_epochs"] == []
    assert report["raw_gap_quote_anchor_audit"] == [
        {"time": "10:15:00", "side": "CE", "status": "valid_epoch_unavailable"}
    ]


def test_raw_gap_refuses_normalized_source_substitution(tmp_path):
    from scripts.reporting.raw_gap_quote_audit import audit_raw_gap_quotes

    normalized, raw = _archives(tmp_path)
    with pytest.raises(
        ValueError, match="epoch_audit_pinned_uncompressed_sha256_mismatch"
    ):
        audit_raw_gap_quotes(
            normalized,
            raw,
            expected_uncompressed_sha256="0" * 64,
            anchors=[{"time": "10:15:00", "side": "CE"}],
        )


@pytest.mark.parametrize("source", ["normalized", "raw"])
def test_raw_gap_refuses_symlink_before_digest(tmp_path, source):
    from scripts.reporting.raw_gap_quote_audit import audit_raw_gap_quotes

    normalized, raw = _archives(tmp_path)
    target = normalized if source == "normalized" else raw
    alias = tmp_path / "alias"
    alias.mkdir()
    link = alias / target.name
    link.symlink_to(target)
    with pytest.raises(ValueError, match="raw_gap_source_symlink"):
        audit_raw_gap_quotes(
            link if source == "normalized" else normalized,
            link if source == "raw" else raw,
            expected_uncompressed_sha256="0" * 64,
            anchors=[{"time": "10:15:00", "side": "CE"}],
        )
