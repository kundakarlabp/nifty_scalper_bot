from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from nifty_scalper_bot.execution.entry_geometry import entry_identity_block_reason
from nifty_scalper_bot.execution.order_manager_core import (
    OrderDetails,
    OrderManager,
    OrderStatus,
)
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.utils.rate_limiter import RateLimiter


def _configure_live_sim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")


class _BrokerBook:
    is_simulated_adapter = True

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.get_orders_kwargs: list[dict[str, Any]] = []

    def get_orders(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.get_orders_kwargs.append(dict(kwargs))
        return list(self.rows)

    def place_order(self, **_kwargs: Any) -> dict[str, str]:
        return {"order_id": "EX-SL-1"}


def _make_om(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broker: Any
) -> OrderManager:
    _configure_live_sim(monkeypatch, tmp_path)
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    om = OrderManager(
        broker_client=broker,
        position_manager=pm,
        rate_limiter=RateLimiter(),
    )
    assert om.is_live_mode() is True
    return om


def test_find_open_order_requires_exact_identity_no_suffix_or_substring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    broker = _BrokerBook(
        [
            {
                "order_id": "BRK-1",
                "client_order_id": "ALPHA_20261225",
                "tag": "ENT_ALPHA_20261225",
                "status": "OPEN",
            }
        ]
    )
    om = _make_om(monkeypatch, tmp_path, broker)

    assert om._find_open_order("BETA_20261225") is None
    assert om._find_open_order("ALPHA") is None
    matched = om._find_open_order("ALPHA_20261225")
    assert matched is not None
    assert matched["order_id"] == "BRK-1"


def test_poll_pending_orders_covers_submitted_partial_expired_non_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    broker = _BrokerBook(
        [
            {"order_id": "O-SUB", "status": "EXPIRED", "filled_quantity": 0},
            {
                "order_id": "O-PART",
                "status": "OPEN",
                "filled_quantity": 65,
                "average_price": 102.0,
            },
            {"order_id": "O-PEND", "status": "CANCELED", "filled_quantity": 0},
        ]
    )
    om = _make_om(monkeypatch, tmp_path, broker)
    ts = datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc)
    om._orders["O-SUB"] = OrderDetails(
        order_id="O-SUB",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=100.0,
        status=OrderStatus.SUBMITTED,
        intent="ENTRY",
        timestamp=ts,
    )
    om._orders["O-PART"] = OrderDetails(
        order_id="O-PART",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=130,
        price=100.0,
        filled_quantity=30,
        status=OrderStatus.PARTIALLY_FILLED,
        intent="ENTRY",
        timestamp=ts,
    )
    om._orders["O-PEND"] = OrderDetails(
        order_id="O-PEND",
        symbol="NFO:NIFTY26DEC24500PE",
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=100.0,
        status=OrderStatus.PENDING,
        intent="ENTRY",
        timestamp=ts,
    )
    updates: list[dict[str, Any]] = []
    om.on_order_update = lambda payload: updates.append(dict(payload))  # type: ignore[method-assign]

    om._poll_pending_orders()

    assert broker.get_orders_kwargs
    assert broker.get_orders_kwargs[-1].get("allow_cache_fallback") is False
    updated_ids = {row["order_id"] for row in updates}
    assert updated_ids == {"O-SUB", "O-PART", "O-PEND"}


def test_load_orders_restores_timestamp_and_zombie_check_is_safe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    saved_ts = "2026-12-24T04:00:00+00:00"
    (tmp_path / "orders.json").write_text(
        json.dumps(
            {
                "ORD-TS": {
                    "order_id": "ORD-TS",
                    "symbol": "NFO:NIFTY26DEC24500CE",
                    "side": "BUY",
                    "quantity": 65,
                    "price": 100.0,
                    "order_type": "LIMIT",
                    "status": "PENDING",
                    "intent": "ENTRY",
                    "timestamp": saved_ts,
                }
            }
        ),
        encoding="utf-8",
    )
    om = _make_om(monkeypatch, tmp_path, _BrokerBook([]))
    restored = om._orders.get("ORD-TS")
    assert restored is not None
    assert isinstance(restored.timestamp, datetime)
    assert restored.timestamp == datetime(2026, 12, 24, 4, 0, tzinfo=timezone.utc)

    # Corrupt non-datetime timestamp must not crash _check_zombie_orders.
    restored.timestamp = "not-a-datetime"  # type: ignore[assignment]
    om._check_zombie_orders()


def test_on_order_update_never_fabricates_fill_price_from_limit_price(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    om = _make_om(monkeypatch, tmp_path, _BrokerBook([]))
    om._orders["ORD-NOPX"] = OrderDetails(
        order_id="ORD-NOPX",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=125.0,
        status=OrderStatus.PENDING,
        intent="ENTRY",
        timestamp=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc),
    )

    om._update_from_response(
        om._orders["ORD-NOPX"],
        {
            "order_id": "ORD-NOPX",
            "status": "COMPLETE",
            "filled_quantity": 65,
            "symbol": "NFO:NIFTY26DEC24500CE",
        },
    )

    order = om._orders["ORD-NOPX"]
    assert order.status == OrderStatus.FILLED
    assert order.fill_price is None


def test_position_manager_refuses_missing_confirmed_fill_quantity(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    pm.add_pending_order(
        order_id="ORD-NOQTY",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=100.0,
        order_type="LIMIT",
        intent="ENTRY",
    )
    pm.apply_broker_order_update(
        "ORD-NOQTY",
        {
            "order_id": "ORD-NOQTY",
            "status": "FILLED",
            "filled_quantity": 0,
            "average_price": 100.0,
            "symbol": "NFO:NIFTY26DEC24500CE",
        },
    )
    assert pm.get_open_positions() == []
    ledger = pm._broker_order_ledger["ORD-NOQTY"]
    assert ledger["reason"] == "missing_confirmed_fill_quantity"
    assert ledger["broker_fill_evidence"] is False


def test_entry_identity_guard_uses_token_matching_not_substring() -> None:
    assert (
        entry_identity_block_reason(
            intent="ENTRY", tag="strategy_exit_probe", symbol="NFO:NIFTY26DEC24500CE"
        )
        is not None
    )
    assert (
        entry_identity_block_reason(
            intent="ENTRY", tag="sl_stop_order", symbol="NFO:NIFTY26DEC24500CE"
        )
        is not None
    )
    assert (
        entry_identity_block_reason(
            intent="ENTRY", tag="nifty_guarded_entry", symbol="NFO:NIFTY26DEC24500CE"
        )
        is None
    )
    assert (
        entry_identity_block_reason(
            intent="ENTRY", tag="unstoppable_breakout", symbol="NFO:NIFTY26DEC24500CE"
        )
        is None
    )


def test_insufficient_margin_blacklisted_and_instrument_token_not_auth_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "insufficient margin" in OrderManager.RETRY_BLACKLIST
    om = _make_om(monkeypatch, tmp_path, _BrokerBook([]))
    om._last_margin_refresh_ts = None
    om._allow_entry_with_stale_margin = False

    om._last_order_api_error = "Invalid instrument token 123456"
    snap = om.get_broker_health_snapshot()
    assert snap["block_class"] != "broker_auth_invalid"

    om._last_order_api_error = "Incorrect api_key or access_token"
    snap_auth = om.get_broker_health_snapshot()
    assert snap_auth["block_class"] == "broker_auth_invalid"


def test_new_order_details_preserves_trigger_price_on_sl_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _ExitBroker(_BrokerBook):
        def get_positions(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [
                {
                    "tradingsymbol": "NIFTY26DEC24500CE",
                    "exchange": "NFO",
                    "product": "MIS",
                    "quantity": 65,
                }
            ]

    om = _make_om(monkeypatch, tmp_path, _ExitBroker([]))

    class _Resolver:
        def get_lot_size(self, _symbol: str) -> int:
            return 65

    om.set_instrument_resolver(_Resolver())
    pm = om._positions
    pm.add_pending_order(
        order_id="ENT-SL",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=100.0,
        order_type="LIMIT",
        intent="ENTRY",
    )
    pm.apply_broker_order_update(
        "ENT-SL",
        {
            "order_id": "ENT-SL",
            "status": "FILLED",
            "filled_quantity": 65,
            "average_price": 100.0,
            "symbol": "NFO:NIFTY26DEC24500CE",
        },
    )
    order_id = om.place_order(
        symbol="NFO:NIFTY26DEC24500CE",
        side="SELL",
        quantity=65,
        order_type="SL",
        price=85.5,
        trigger_price=90.0,
        intent="EXIT",
        product="MIS",
    )
    assert order_id is not None
    stored = om._orders.get(order_id)
    assert stored is not None
    assert stored.trigger_price == pytest.approx(90.0)


@pytest.mark.parametrize("status", [OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED])
def test_same_status_regressive_cumulative_fill_cannot_corrupt_confirmed_price(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: OrderStatus
) -> None:
    om = _make_om(monkeypatch, tmp_path, _BrokerBook([]))
    filled = 65 if status == OrderStatus.PARTIALLY_FILLED else 130
    order = OrderDetails(
        order_id="ORD-REGRESS",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=130,
        price=125.0,
        status=status,
        filled_quantity=filled,
        applied_filled_quantity=filled,
        fill_price=111.0,
        intent="ENTRY",
    )
    om._orders[order.order_id] = order
    om.on_order_update(
        {
            "order_id": order.order_id,
            "status": status.name,
            "filled_quantity": 0,
            "average_price": 99.0,
            "price": 125.0,
        }
    )
    assert order.filled_quantity == filled
    assert order.fill_price == 111.0


def test_unfilled_stream_ack_cannot_seed_fill_price_from_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    om = _make_om(monkeypatch, tmp_path, _BrokerBook([]))
    order = OrderDetails(
        order_id="ORD-ACK",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=125.0,
        status=OrderStatus.PENDING,
        intent="ENTRY",
    )
    om._orders[order.order_id] = order
    om.on_order_update(
        {
            "order_id": order.order_id,
            "status": "OPEN",
            "filled_quantity": 0,
            "average_price": 0.0,
            "price": 125.0,
        }
    )
    assert order.filled_quantity == 0
    assert order.fill_price is None


def test_unpriced_positive_fill_waits_for_confirmed_average_and_is_repolled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    broker = _BrokerBook([])
    om = _make_om(monkeypatch, tmp_path, broker)
    order = OrderDetails(
        order_id="ORD-UNPRICED",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        order_type="LIMIT",
        quantity=65,
        price=125.0,
        status=OrderStatus.PENDING,
        intent="ENTRY",
    )
    om._orders[order.order_id] = order
    applied: list[dict[str, Any]] = []
    monkeypatch.setattr(
        om._positions,
        "apply_broker_order_update",
        lambda _id, payload: applied.append(dict(payload)),
    )
    row = {
        "order_id": order.order_id,
        "status": "COMPLETE",
        "filled_quantity": 65,
        "price": 125.0,
    }
    om.on_order_update(row)
    assert order.status == OrderStatus.FILLED
    assert order.filled_quantity == 65
    assert order.fill_price is None
    assert order.applied_filled_quantity == 0
    assert applied == []
    broker.rows = [{**row, "average_price": 119.0}]
    om._poll_pending_orders()
    assert order.fill_price == 119.0
    assert order.applied_filled_quantity == 65
    assert len(applied) == 1
    assert applied[0]["average_price"] == 119.0


def test_position_manager_refuses_unpriced_broker_fill(tmp_path: Path) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    pm.add_pending_order(
        order_id="ORD-NOAVG",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=125.0,
        order_type="LIMIT",
        intent="ENTRY",
    )
    raw = {
        "order_id": "ORD-NOAVG",
        "status": "FILLED",
        "filled_quantity": 65,
        "symbol": "NFO:NIFTY26DEC24500CE",
        "transaction_type": "BUY",
        "quantity": 65,
        "price": 125.0,
    }
    pm.apply_broker_order_update("ORD-NOAVG", raw)
    assert pm.get_open_positions() == []
    ledger = pm._broker_order_ledger["ORD-NOAVG"]
    assert ledger["reason"] == "missing_confirmed_fill_price"
    assert ledger["broker_fill_evidence"] is False
    assert (
        pm.current_entry_protection_blocker("NFO:NIFTY26DEC24500CE")
        == "broker_state_unverified"
    )
    pm.apply_broker_order_update("ORD-NOAVG", {**raw, "average_price": 119.0})
    assert pm.get_open_positions()[0].entry_price == 119.0


def test_position_manager_preserves_cumulative_fill_against_delayed_partial(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    symbol = "NFO:NIFTY26DEC24500CE"
    pm.add_pending_order(
        order_id="PM-REGRESS",
        symbol=symbol,
        side="BUY",
        qty=130,
        price=125.0,
        order_type="LIMIT",
        intent="ENTRY",
    )
    raw = {
        "order_id": "PM-REGRESS",
        "status": "PARTIALLY_FILLED",
        "filled_quantity": 65,
        "symbol": symbol,
        "transaction_type": "BUY",
        "quantity": 130,
        "price": 125.0,
        "average_price": 111.0,
    }
    pm.apply_broker_order_update("PM-REGRESS", raw)
    pm.apply_broker_order_update(
        "PM-REGRESS", {**raw, "filled_quantity": 0, "average_price": 99.0}
    )
    ledger = pm._broker_order_ledger["PM-REGRESS"]
    assert ledger["filled_quantity"] == 65
    assert ledger["average_price"] == 111.0
