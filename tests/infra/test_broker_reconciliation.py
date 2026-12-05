"""Contract tests for private broker-reconciliation evidence, no network."""

from types import SimpleNamespace

import pytest

from nifty_scalper_bot.infra import broker_reconciliation as audit

SYMBOL = "NIFTY26D0825600CE"


class Broker:
    def __init__(self, orders=(), trades=(), positions=()):
        self.orders = list(orders)
        self.trades = list(trades)
        self.positions = list(positions)

    def get_orders(self, *, allow_cache_fallback):
        assert not allow_cache_fallback
        return self.orders

    def get_day_trades(self):
        return self.trades

    def get_positions(self):
        return self.positions


def row(**fields):
    return {"tradingsymbol": SYMBOL, "exchange": "NFO", "product": "MIS", **fields}


def test_successfully_verified_empty_broker_book(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "get_data_dir", lambda: tmp_path)
    result = audit.read_broker_reconciliation(SimpleNamespace(broker_client=Broker()))
    assert result["status"] == "observed"
    assert result["orders"] == result["fills"] == result["nonflat_positions"] == 0
    assert result["positions_without_exact_broker_stop"] == 0
    assert result["filled_orders_without_ledger_id"] is None


def test_bad_broker_book_never_becomes_flat():
    broken = Broker()
    broken.orders = {}
    result = audit.read_broker_reconciliation(SimpleNamespace(broker_client=broken))
    assert result["status"] == "unavailable"
    assert "nonflat_positions" not in result


def test_partial_fills_reconcile_by_order_with_exact_resident_protection(
    monkeypatch, tmp_path
):
    (tmp_path / "trades.db").touch()
    monkeypatch.setattr(audit, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        audit,
        "load_trade_ledger_rows",
        lambda *a, **k: [
            {"entry_order_id": "private-entry", "exit_order_id": None},
        ],
    )
    entry = row(
        order_id="private-entry",
        filled_quantity=65,
        status="COMPLETE",
        transaction_type="BUY",
    )
    stop = row(
        order_id="private-stop",
        filled_quantity=0,
        status="TRIGGER PENDING",
        quantity=65,
        pending_quantity=65,
        transaction_type="SELL",
        order_type="SL",
        trigger_price=10,
        price=9,
    )
    broker = Broker(
        [entry, stop],
        [
            row(
                trade_id="private-trade-1",
                order_id="private-entry",
                quantity=25,
                transaction_type="BUY",
            ),
            row(
                trade_id="private-trade-2",
                order_id="private-entry",
                quantity=40,
                transaction_type="BUY",
            ),
        ],
        [row(quantity=65)],
    )
    bracket = SimpleNamespace(
        product="MIS",
        side="BUY",
        remaining_quantity=65,
        position_flat_confirmed=False,
        exchange_stop_order_id="private-stop",
        exchange_stop_quantity=65,
        exchange_stop_trigger_price=10,
        exchange_stop_limit_price=9,
    )
    mgr = SimpleNamespace(get_all_brackets_for_symbol=lambda symbol: [bracket, bracket])
    ctx = SimpleNamespace(broker_client=broker, bracket_manager=mgr)
    result = audit.read_broker_reconciliation(ctx)
    assert result["status"] == "observed"
    assert result["nonflat_positions"] == result["nonterminal_orders"] == 1
    assert result["fills"] == 2
    assert result["positions_without_exact_broker_stop"] == 0
    assert result["filled_orders_without_ledger_id"] == 0
    assert "private-" not in str(result) and SYMBOL not in str(result)

    stop["status"] = "OPEN"  # A triggered, unfilled limit is not resting protection.
    broker.trades.pop()
    result = audit.read_broker_reconciliation(ctx)
    assert result["status"] == "inconsistent"
    assert result["positions_without_exact_broker_stop"] == 1


@pytest.mark.parametrize(
    "override",
    [
        {"tradingsymbol": "NIFTY26D0825650CE"},
        {"product": "NRML"},
        {"transaction_type": "SELL"},
        {"transaction_type": None},
        {"product": None},
    ],
)
def test_matching_fill_quantity_cannot_hide_identity_mismatch(override):
    order = row(
        order_id="private-entry",
        filled_quantity=65,
        status="COMPLETE",
        transaction_type="BUY",
    )
    fill = row(
        trade_id="private-fill",
        order_id="private-entry",
        quantity=65,
        transaction_type="BUY",
    )
    fill.update(override)
    result = audit.read_broker_reconciliation(
        SimpleNamespace(broker_client=Broker([order], [fill]))
    )
    assert result["status"] == "inconsistent"
    assert result["fills"] == 1
    assert "private-" not in str(result)


def test_distinct_non_nifty_symbol_is_ignored():
    result = audit.read_broker_reconciliation(
        SimpleNamespace(
            broker_client=Broker(
                [row(tradingsymbol="BANKNIFTY26D0856000CE", status="OPEN")]
            )
        )
    )
    assert result["status"] == "observed"
    assert result["orders"] == 0


def test_archive_separates_old_terminal_records_from_current_broker_exposure():
    manager = SimpleNamespace(
        unresolved_terminal_summary=lambda: {
            "count": 24,
            "current_session_count": 0,
            "prior_session_count": 24,
            "private_id": "must-not-leave-the-host",
        }
    )
    result = audit.read_broker_reconciliation(
        SimpleNamespace(broker_client=Broker(), position_manager=manager)
    )
    assert result["nonflat_positions"] == 0
    assert result["local_unresolved_terminal_current_session_count"] == 0
    assert result["local_unresolved_terminal_prior_session_count"] == 24
    assert "private_id" not in str(result)


def test_archive_joins_stale_terminal_debt_only_by_exact_local_ids(
    monkeypatch, tmp_path
):
    from threading import Lock

    from nifty_scalper_bot.execution.position_manager import PositionManager

    ids = {
        key: object()
        for key in (
            "private-closed",
            "private-open",
            "private-ambiguous",
            "private-missing",
        )
    }
    manager = SimpleNamespace(
        _lock=Lock(),
        _unresolved_terminal_orders=ids,
        unresolved_terminal_summary=lambda: {"count": 4},
    )
    manager.read_unresolved_terminal_order_ids = (
        lambda: PositionManager.read_unresolved_terminal_order_ids(manager)
    )
    (tmp_path / "trades.db").touch()
    monkeypatch.setattr(audit, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        audit,
        "load_trade_ledger_rows",
        lambda *a, **k: [
            {
                "entry_order_id": "private-closed",
                "exit_order_id": "private-ambiguous",
                "state": "CLOSED",
                "ledger_complete": True,
            },
            {
                "entry_order_id": "private-open",
                "exit_order_id": "private-ambiguous",
                "state": "OPEN",
                "ledger_complete": False,
            },
        ],
    )
    evidence = audit.read_broker_reconciliation(
        SimpleNamespace(broker_client=Broker(), position_manager=manager)
    )
    assert evidence["local_terminal_ledger_links"] == {
        "status": "observed",
        "terminal_records_checked": 4,
        "linked_to_complete_closed_row": 1,
        "linked_to_other_row": 1,
        "ambiguous_order_links": 1,
        "not_in_sampled_journal": 1,
        "journal_limit_reached": False,
    }
    assert "private-" not in str(evidence)
    assert len(ids) == 4
    assert evidence["nonflat_positions"] == 0


def test_archive_keeps_local_identity_unknown_when_journal_missing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(audit, "get_data_dir", lambda: tmp_path)
    manager = SimpleNamespace(read_unresolved_terminal_order_ids=lambda: ("private-a",))
    result = audit.read_broker_reconciliation(
        SimpleNamespace(broker_client=Broker(), position_manager=manager)
    )
    assert result["local_terminal_ledger_links"] == {"status": "journal_unavailable"}
    assert "private-a" not in str(result)
