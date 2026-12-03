"""Read-only broker tradebook fill-verification regression tests."""

from __future__ import annotations

import csv
import json

import pytest

from nifty_scalper_bot.backtesting.broker_tradebook_reconciliation import (
    read_broker_tradebook_csv,
    summarize_broker_tradebook_reconciliation,
)


def _ledger(**overrides):
    row = {
        "trade_id": "TRD-1",
        "state": "CLOSED",
        "ledger_complete": True,
        "entry_order_id": "entry-1",
        "exit_order_id": "exit-1",
        "quantity": 65,
        "entry_price": 100.0,
        "exit_price": 104.0,
        "side": "BUY",
        "symbol": "NFO:NIFTYCE",
    }
    row.update(overrides)
    return row


def _fill(tid, oid, side, quantity, price, symbol="NIFTYCE"):
    return {
        "trade_id": tid,
        "order_id": oid,
        "side": side,
        "quantity": quantity,
        "price": price,
        "symbol": symbol,
    }


def test_partial_entry_fills_aggregate_exact_quantity_and_vwap():
    broker = [
        _fill("broker1", "entry-1", "BUY", 40, 99.0),
        _fill("broker2", "entry-1", "BUY", 25, 101.6),
        _fill("broker3", "exit-1", "SELL", 65, 104.0),
    ]
    report = summarize_broker_tradebook_reconciliation([_ledger()], broker)
    assert report["fills_verified_trade_count"] == 1
    assert report["statuses"] == {"fills_matched": 1}
    assert report["actual_contract_note_charges_verified"] is False
    assert report["final_net_pnl_broker_reconciled"] is False


@pytest.mark.parametrize(
    ("broker", "expected"),
    [
        (
            [
                _fill("b1", "entry-1", "BUY", 65, 100.0),
                _fill("b2", "exit-1", "SELL", 65, 104.3),
            ],
            "entry:matched;exit:fill_price_mismatch",
        ),
        (
            [
                _fill("b1", "entry-1", "BUY", 65, 100.0),
                _fill("b2", "exit-1", "BUY", 65, 104.0),
            ],
            "entry:matched;exit:symbol_or_side_mismatch",
        ),
        (
            [
                _fill("b1", "entry-1", "BUY", 65, 100.0),
                _fill("b2", "exit-1", "SELL", 25, 104.0),
                _fill("b3", "exit-partial-2", "SELL", 40, 105.0),
            ],
            "entry:matched;exit:partial_order_fills",
        ),
        (
            [
                _fill("b1", "entry-1", "BUY", 65, 100.0),
            ],
            "entry:matched;exit:missing_order_fills",
        ),
    ],
)
def test_mismatched_and_split_exit_orders_are_never_declared_reconciled(
    broker, expected
):
    report = summarize_broker_tradebook_reconciliation([_ledger()], broker)
    assert report["fills_verified_trade_count"] == 0
    assert report["trades"][0]["fill_verification"] == expected
    assert report["live_positions_inferred"] is False


def test_broker_order_reconciliation_excludes_nonterminal_legacy_entries():
    report = summarize_broker_tradebook_reconciliation(
        [
            _ledger(),
            _ledger(trade_id="old", state="ENTRY_SUBMITTED"),
            _ledger(trade_id="incomplete", ledger_complete=False),
        ],
        [
            _fill("b1", "entry-1", "BUY", 65, 100),
            _fill("b2", "exit-1", "SELL", 65, 104),
        ],
    )
    assert report["completed_ledger_rows"] == 1
    assert report["incomplete_closed_ledger_rows"] == 1
    assert report["all_closed_ledger_rows"] == 2
    assert report["unverified_closed_trade_count"] == 1
    expected = {"trade_id": "incomplete", "fill_verification": "ledger_incomplete"}
    assert expected in report["trades"]
    assert report["fills_verified_trade_count"] == 1


def test_missing_order_identity_does_not_trigger_symbol_heuristic_matching():
    report = summarize_broker_tradebook_reconciliation(
        [_ledger(exit_order_id=None)],
        [
            _fill("b1", "entry-1", "BUY", 65, 100),
            _fill("b2", "other-sell", "SELL", 65, 104),
        ],
    )
    assert report["statuses"] == {"insufficient_ledger_identity": 1}
    assert report["fills_verified_trade_count"] == 0


def test_duplicate_broker_trade_id_fails_closed():
    with pytest.raises(ValueError, match="duplicate"):
        summarize_broker_tradebook_reconciliation(
            [_ledger()],
            [
                _fill("same", "entry-1", "BUY", 65, 100),
                _fill("same", "exit-1", "SELL", 65, 104),
            ],
        )


def test_csv_aliases_and_duplicate_broker_trade_ids_are_checked(tmp_path):
    path = tmp_path / "kite_trades.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "trade_id",
                "order_id",
                "tradingsymbol",
                "transaction_type",
                "quantity",
                "average_price",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "trade_id": "k1",
                "order_id": "entry-1",
                "tradingsymbol": "NIFTYCE",
                "transaction_type": "BUY",
                "quantity": 65,
                "average_price": 100.0,
            }
        )
    rows = read_broker_tradebook_csv(path)
    assert rows[0] == _fill("k1", "entry-1", "BUY", 65, 100.0)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("k1,entry-1,NIFTYCE,BUY,65,100\n")
    with pytest.raises(ValueError, match="duplicate_trade_id"):
        read_broker_tradebook_csv(path)


@pytest.mark.parametrize(
    "quantity,price", [("0", "100"), ("65", "nan"), ("65.5", "100")]
)
def test_csv_invalid_numeric_inputs_fail_closed(tmp_path, quantity, price):
    path = tmp_path / "broken.csv"
    path.write_text(
        "trade_id,order_id,symbol,side,quantity,price\n"
        f"fill-1,entry-1,NIFTYCE,BUY,{quantity},{price}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid_row"):
        read_broker_tradebook_csv(path)


@pytest.mark.parametrize(
    "problem, verified, unmapped",
    [
        (None, 1, 0),
        ("different_date", 0, 1),
        ("conflict", 0, 1),
        ("duplicate_link", 0, 1),
        ("different_side", 0, 1),
        ("unmapped", 0, 1),
    ],
)
def test_console_fills_require_exact_recorded_order_identity(
    tmp_path, problem, verified, unmapped
):
    csv_path = tmp_path / "console.csv"
    # Deliberately give the Console exit ID the same text as the Kite exit ID.
    # Without an exact recorded link it still must not pass by literal equality.
    csv_path.write_text(
        "trade_id,order_id,symbol,trade_type,quantity,price,trade_date\n"
        "fill-buy,exchange-buy,NIFTYCE,buy,65,100,2026-07-09\n"
        "fill-sell,exit-1,NIFTYCE,sell,65,104,2026-07-09\n",
        encoding="utf-8",
    )
    state_path = tmp_path / "positions.json"
    entry = {
        "order_id": "entry-1",
        "exchange_order_id": "exchange-buy",
        "exchange_order_id_conflict": False,
        "broker_order_timestamp": "2026-07-09 09:30:00",
        "symbol": "NFO:NIFTYCE",
        "side": "BUY",
    }
    exit_order = dict(
        entry, order_id="kite-sell", exchange_order_id="exit-1", side="SELL"
    )
    orders = {"entry-1": entry, "kite-sell": exit_order}
    if problem == "different_date":
        exit_order["broker_order_timestamp"] = "2026-07-10 09:30:00"
    elif problem == "conflict":
        exit_order["exchange_order_id_conflict"] = True
    elif problem == "duplicate_link":
        orders["duplicate"] = dict(exit_order, order_id="duplicate")
    elif problem == "different_side":
        exit_order["side"] = "BUY"
    elif problem == "unmapped":
        orders.pop("kite-sell")
    state_path.write_text(json.dumps({"broker_order_ledger": orders}), encoding="utf-8")

    fills = read_broker_tradebook_csv(csv_path, console_order_state=state_path)
    # For negative cases prove a literal collision with the unverified Console
    # ID cannot certify fills. A valid join uses only the confirmed Kite ID.
    exit_key = "kite-sell" if problem is None else "exit-1"
    report = summarize_broker_tradebook_reconciliation(
        [_ledger(exit_order_id=exit_key)], fills
    )
    assert report["fills_verified_trade_count"] == verified
    assert report["unmapped_console_fill_rows"] == unmapped
    assert report["broker_tradebook_fill_rows"] == 2
    assert report["live_positions_inferred"] is False
