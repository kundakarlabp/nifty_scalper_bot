"""Offline coverage for order acceptance with a lost broker response."""

import time
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from nifty_scalper_bot.data.rest.zerodha_client import ZerodhaKiteClient
from nifty_scalper_bot.execution import order_manager_core
from nifty_scalper_bot.execution.entry_recovery import (
    _reconcile_intent,
    pending_entry_is_terminal_unfilled,
)
from nifty_scalper_bot.execution.order_manager import OrderManager, OrderType
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.utils.errors import (
    OrderSubmissionRejected,
    OrderSubmissionUncertain,
)
from nifty_scalper_bot.utils.rate_limiter import RateLimiter

SYMBOL = "NFO:NIFTY2671423950CE"


@pytest.mark.parametrize(
    "side,order_type", [("BUY", "LIMIT"), ("SELL", "SL"), ("SELL", "MARKET")]
)
@pytest.mark.parametrize(
    "reply", ["timeout", "empty", "malformed", "503", "missing", "malformed400"]
)
def test_kite_placement_never_resends_after_an_ambiguous_reply(
    monkeypatch,
    side,
    order_type,
    reply,
):
    accepted = []

    def respond(request):
        assert request.method == "POST"
        accepted.append(request.content)
        if len(accepted) > 1:
            return httpx.Response(
                200, json={"status": "success", "data": {"order_id": "duplicate"}}
            )
        if reply == "timeout":
            raise httpx.ReadTimeout("lost reply", request=request)
        if reply == "503":
            return httpx.Response(503, content=b"bad gateway")
        if reply == "malformed400":
            return httpx.Response(400, content=b"replaced by proxy")
        if reply == "malformed":
            return httpx.Response(200, content=b"!not-json")
        if reply == "missing":
            return httpx.Response(200, json={"status": "success", "data": {}})
        return httpx.Response(200, content=b"")

    client = ZerodhaKiteClient(api_key="fixture", access_token="fixture")
    with httpx.Client(
        base_url="https://mock.invalid", transport=httpx.MockTransport(respond)
    ) as transport:
        monkeypatch.setattr(client, "_client", transport)
        monkeypatch.setattr(client, "_acquire_bucket", lambda *_: None)
        monkeypatch.setattr(client, "_rotate_base_url", lambda **_: None)
        with pytest.raises(OrderSubmissionUncertain):
            client.place_order(
                symbol=SYMBOL,
                side=side,
                quantity=65,
                order_type=order_type,
                price=100,
                trigger_price=105,
                product="MIS",
                client_order_id="bot123",
            )
    assert len(accepted) == 1
    assert b"tag=bot123" in accepted[0]
    assert b"client_order_id" not in accepted[0]


class _Broker:
    def __init__(self, *, reject=False):
        self.calls = 0
        self.reject = reject
        self.orders = []
        self.positions = []
        self.strict_reads = []

    def get_orders(self, *, allow_cache_fallback=True):
        self.strict_reads.append(not allow_cache_fallback)
        return self.orders

    def get_positions(self):
        return self.positions

    def place_order(self, **kwargs):
        self.calls += 1
        if self.reject and self.calls == 1:
            raise OrderSubmissionRejected("invalid price confirmed by Kite")
        if self.reject:
            return {"order_id": "ACK-1"}
        # The fake accepts the first request but the order is not visible yet.
        raise OrderSubmissionUncertain("order_submission_unconfirmed")


def _manager(monkeypatch, tmp_path, broker):
    monkeypatch.setenv("EXECUTION_MODE", "SHADOW")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NIFTYBOT_CONFIG_DIR", str(tmp_path))
    manager = OrderManager(
        broker,
        PositionManager(str(tmp_path / "positions.json")),
        RateLimiter(),
        history_path=tmp_path / "orders.json",
    )
    # Exercise the LIVE persistence branch with a no-network broker double.
    monkeypatch.setattr(manager, "_execution_mode", "LIVE")
    monkeypatch.setattr(manager, "is_live_mode", lambda: False)
    monkeypatch.setattr(manager, "_lot_size_for_symbol", lambda _: 65)
    monkeypatch.setattr(manager, "_confirm_fill_fast", lambda *a, **k: False)
    monkeypatch.setattr(order_manager_core.time, "sleep", lambda _: None)
    return manager


def _submit(manager, signal, *, symbol=SYMBOL):
    return manager.place_order(
        symbol=symbol,
        side="BUY",
        quantity=65,
        order_type=OrderType.LIMIT,
        price=100,
        stop_loss=95,
        take_profit=110,
        check_risk=False,
        intent="ENTRY",
        signal_id=signal,
    )


def test_lost_ack_blocks_new_signal_and_survives_restart(monkeypatch, tmp_path):
    broker = _Broker()
    first = _manager(monkeypatch, tmp_path, broker)
    assert _submit(first, "first") is None
    assert broker.calls == 1
    assert first.execution_health_snapshot()["uncertain_live_entry_submission"]
    assert (
        first.read_entry_diagnostics()["precheck"]
        == "uncertain_entry_reconciliation_required"
    )
    again = _manager(monkeypatch, tmp_path, broker)
    assert _submit(again, "other", symbol=SYMBOL.replace("CE", "PE")) is None
    assert broker.calls == 1


def test_only_explicit_rejection_releases_local_hold(monkeypatch, tmp_path):
    broker = _Broker(reject=True)
    manager = _manager(monkeypatch, tmp_path, broker)
    assert _submit(manager, "rejected") is None
    assert broker.calls == 1
    assert not manager.execution_health_snapshot()["uncertain_live_entry_submission"]


def test_recovery_never_uses_cached_orders_or_malformed_positions():
    class Broker(_Broker):
        def get_orders(self, *, allow_cache_fallback=True):
            if not allow_cache_fallback:
                raise OSError("fresh read failed")
            return []

    plan = SimpleNamespace(symbol=SYMBOL)
    manager = SimpleNamespace(_broker=Broker(), is_live_mode=lambda: True)
    assert _reconcile_intent(manager, plan)[0] == "unknown"
    broker = _Broker()
    manager._broker = broker
    broker.positions = [{"tradingsymbol": SYMBOL, "product": "MIS", "quantity": 0.5}]
    assert _reconcile_intent(manager, plan)[0] == "unknown"
    assert all(broker.strict_reads)


def test_only_fresh_exact_terminal_unfilled_order_and_flat_position_resolve():
    now = time.time()
    pending = dict(
        client_order_id="bot123",
        symbol=SYMBOL,
        side="BUY",
        product="MIS",
        quantity=65,
        submitted_at=now - 60,
    )
    broker = _Broker()
    row = dict(
        order_id="ORDER1",
        tag="bot123",
        exchange="NFO",
        tradingsymbol=SYMBOL.removeprefix("NFO:"),
        transaction_type="BUY",
        product="MIS",
        quantity=65,
        status="CANCELLED",
        filled_quantity=0,
        order_timestamp=datetime.fromtimestamp(now - 59, timezone.utc).isoformat(),
    )
    manager = SimpleNamespace(_broker=broker)
    for evidence in (
        [],
        [{**row, "product": "NRML"}],
        [{**row, "filled_quantity": 1}],
        [row, row],
    ):
        broker.orders = evidence
        assert not pending_entry_is_terminal_unfilled(manager, pending, now=now)
    broker.orders = [row]
    broker.positions = [
        {"tradingsymbol": row["tradingsymbol"], "product": "MIS", "quantity": 65}
    ]
    assert not pending_entry_is_terminal_unfilled(manager, pending, now=now)
    broker.positions = []
    assert pending_entry_is_terminal_unfilled(manager, pending, now=now)
    assert all(broker.strict_reads)


def _late_fill(order, *, quantity=65, filled=65, status="COMPLETE"):
    return {
        "order_id": "late-order-1",
        "tag": order["client_order_id"],
        "order_timestamp": datetime.fromtimestamp(
            order["submitted_at"] + 1, timezone.utc
        ).isoformat(),
        "exchange": "NFO",
        "tradingsymbol": SYMBOL.removeprefix("NFO:"),
        "transaction_type": "BUY",
        "product": "MIS",
        "quantity": quantity,
        "order_type": "LIMIT",
        "price": 100,
        "filled_quantity": filled,
        "pending_quantity": quantity - filled,
        "cancelled_quantity": 0,
        "average_price": 100,
        "status": status,
    }


def test_delayed_partial_fill_recovers_original_order_after_restart(
    monkeypatch, tmp_path
):
    from unittest.mock import MagicMock

    broker = _Broker()
    first = _manager(monkeypatch, tmp_path, broker)
    assert (
        first.place_order(
            symbol=SYMBOL,
            side="BUY",
            quantity=130,
            order_type=OrderType.LIMIT,
            price=100,
            stop_loss=95,
            take_profit=110,
            check_risk=False,
            intent="ENTRY",
            signal_id="late-two-lot",
            resolved_lot_size=65,
            requested_lots=2,
        )
        is None
    )
    saved = first._entry_submission_ledger.get("pending")
    assert saved["order_template"]["stop_loss"] == 95
    assert first._entry_submission_active_tag is None
    manager = _manager(monkeypatch, tmp_path, broker)
    manager._positions.set_broker_client(broker)
    bm = MagicMock()
    brackets = {}
    bm.get_bracket.side_effect = brackets.get
    bm.register_virtual_bracket.side_effect = lambda **kw: brackets.update(
        {
            kw["order_id"]: SimpleNamespace(
                active=True,
                entry_confirmed=True,
                sl_trigger_price=kw["sl"],
                remaining_quantity=kw["qty"],
                bracket_id=kw["order_id"],
            )
        }
    )
    bm.is_symbol_managed.return_value = False
    bm.has_active_bracket.return_value = False
    bm.confirm_partial_entry_fill.return_value = True
    manager.set_bracket_manager(bm)
    broker.cancel_order = MagicMock()
    broker.orders = [_late_fill(saved, quantity=130, filled=65, status="OPEN")]
    broker.positions = [
        {
            "tradingsymbol": SYMBOL,
            "exchange": "NFO",
            "product": "MIS",
            "quantity": 65,
            "average_price": 100,
        }
    ]
    monkeypatch.setattr(time, "time", lambda: saved["submitted_at"] + 40)

    exact = broker.orders[0]
    broker.orders = [{**exact, "price": 101}]
    manager.reconcile_open_orders_with_broker()
    assert not manager._orders and not bm.register_virtual_bracket.called
    broker.orders = [exact]
    manager.reconcile_open_orders_with_broker()
    # Duplicate broker evidence is idempotent.
    manager.reconcile_open_orders_with_broker()
    assert broker.calls == 1
    assert broker.strict_reads and all(broker.strict_reads)
    order = manager._orders["late-order-1"]
    assert order.intent == "ENTRY"
    assert order.filled_quantity == 65
    assert manager._positions.get_position(SYMBOL).quantity == 65
    assert (
        manager._positions.get_broker_order_ledger()["late-order-1"]["classification"]
        == "managed_order"
    )
    assert bm.register_virtual_bracket.call_args.kwargs["sl"] == 95
    assert bm.register_virtual_bracket.call_args.kwargs["qty"] == 65
    bm.confirm_partial_entry_fill.assert_called_once_with("late-order-1", 65, 100)
    broker.cancel_order.assert_called_once_with("late-order-1")
    assert manager.execution_health_snapshot()["uncertain_live_entry_submission"]


def test_filled_hold_requires_matching_exit_fills_and_no_working_order(
    monkeypatch, tmp_path
):
    broker = _Broker()
    manager = _manager(monkeypatch, tmp_path, broker)
    manager._positions.set_broker_client(broker)
    assert _submit(manager, "already-closed") is None
    saved = manager._entry_submission_ledger.get("pending")
    entry = _late_fill(saved)
    exit_order = {
        **entry,
        "order_id": "exit-order",
        "tag": "exit-tag",
        "transaction_type": "SELL",
    }
    broker.orders = [entry, exit_order]
    trades = []
    broker.get_day_trades = lambda: trades
    monkeypatch.setattr(time, "time", lambda: saved["submitted_at"] + 40)

    manager.reconcile_open_orders_with_broker()
    assert manager.execution_health_snapshot()["uncertain_live_entry_submission"]
    for index, order in enumerate((entry, exit_order), 1):
        trades.append(
            {
                **order,
                "trade_id": f"trade-{index}",
                "fill_timestamp": datetime.fromtimestamp(
                    saved["submitted_at"] + index + 2, timezone.utc
                ).isoformat(),
            }
        )
    working = {**exit_order, "order_id": "unsettled-stop", "status": "TRIGGER PENDING"}
    broker.orders.append(working)
    manager.reconcile_open_orders_with_broker()
    assert manager.execution_health_snapshot()["uncertain_live_entry_submission"]
    broker.orders.pop()
    manager.reconcile_open_orders_with_broker()
    assert not manager.execution_health_snapshot()["uncertain_live_entry_submission"]
    assert not manager._orders  # a historic round trip must not reopen exposure
    assert broker.calls == 1
