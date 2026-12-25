from __future__ import annotations

from types import SimpleNamespace

from nifty_scalper_bot.execution.affordability import (
    evaluate_minimum_lot_affordability,
)


class _OrderManager:
    _margin_factor = 1.0
    _margin_buffer = 0.8

    def resolve_lot_size(self, symbol: str) -> int:
        return 65


class _Hub:
    def __init__(self, balance):
        self.balance = balance

    def get_available_balance(self, force=False):
        return self.balance


class _LiveOrderManager:
    _margin_factor = 1.1
    _margin_buffer = 0.9

    def resolve_lot_size(self, symbol: str) -> int:
        return 65


def test_long_option_cash_reserve_is_not_stacked_with_margin_factor() -> None:
    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26O1322700CE",
        quote={"bid": 153.0, "ask": 153.2, "ltp": 153.1},
        order_manager=_LiveOrderManager(),
        data_hub=_Hub(11_355.70),
    )

    assert result.determinate is True
    assert result.affordable is True
    assert result.required == 153.2 * 65
    assert result.executable_capacity == 11_355.70 * 0.9
    assert result.margin_factor == 1.1
    assert result.to_dict()["margin_factor"] == 1.1
    assert result.to_dict()["effective_margin_factor"] == 1.0
    assert result.margin_buffer == 0.9


def test_minimum_lot_unaffordable_uses_ask_lot_and_cash_reserve() -> None:
    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26AUG25000CE",
        quote={"bid": 171.0, "ask": 172.0, "ltp": 171.5},
        order_manager=_OrderManager(),
        data_hub=_Hub(10_000.0),
        fallback_balance=50_000.0,
    )

    assert result.determinate is True
    assert result.affordable is False
    assert result.reason == "minimum_lot_unaffordable"
    assert result.required == 11_180.0
    assert result.executable_capacity == 8_000.0
    assert result.balance_source == "data_hub"


def test_minimum_lot_affordable_when_reserved_cash_covers_premium() -> None:
    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26AUG25000CE",
        quote=SimpleNamespace(ask=172.0),
        order_manager=_OrderManager(),
        data_hub=_Hub(15_000.0),
    )

    assert result.determinate is True
    assert result.affordable is True
    assert result.required == 11_180.0
    assert result.executable_capacity == 12_000.0


def test_zero_balance_is_known_and_not_replaced_by_fallback() -> None:
    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26AUG25000CE",
        quote={"ask": 100.0},
        order_manager=_OrderManager(),
        data_hub=_Hub(0.0),
        fallback_balance=99_999.0,
    )

    assert result.determinate is True
    assert result.affordable is False
    assert result.available == 0.0
    assert result.balance_source == "data_hub"


def test_legacy_balance_reader_failure_keeps_capacity_unknown() -> None:
    def unavailable():
        raise RuntimeError("balance unavailable")

    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26AUG25000CE",
        quote={"ask": 100.0},
        order_manager=_OrderManager(),
        data_hub=SimpleNamespace(get_available_balance=unavailable),
    )

    assert result.determinate is False
    assert result.affordable is False
    assert result.reason == "available_balance_unavailable"


def test_missing_ask_fails_closed_without_ltp_substitution() -> None:
    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26AUG25000CE",
        quote={"ltp": 100.0},
        order_manager=_OrderManager(),
        data_hub=_Hub(50_000.0),
    )

    assert result.determinate is False
    assert result.affordable is False
    assert result.reason == "executable_quote_unavailable"


def test_known_day_cap_below_one_tick_makes_an_option_lot_non_executable() -> None:
    manager = _LiveOrderManager()
    manager._risk_manager = SimpleNamespace(
        account_balance=59.20,
        settings=SimpleNamespace(per_trade_risk_pct=5.0),
        _switches=SimpleNamespace(max_day_loss=2.96, day_loss=lambda: 0.0),
        _completed_trade_costs_today=0.0,
    )

    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26O1922850CE",
        quote={"bid": 45.8, "ask": 45.85, "tick_size": 0.05},
        order_manager=manager,
        data_hub=_Hub(15_059.20),
    )

    assert result.cash_affordable is True
    assert result.remaining_daily_risk_budget == 2.96
    assert result.max_stop_distance_one_lot < 0.05
    assert result.affordable is False
    assert result.capacity_blocker == "risk"
    assert result.reason == "minimum_lot_one_tick_risk_unaffordable"


def test_no_materialized_stop_remains_eligible_with_adequate_day_cap() -> None:
    manager = _LiveOrderManager()
    manager._risk_manager = SimpleNamespace(
        account_balance=15_059.20,
        settings=SimpleNamespace(per_trade_risk_pct=5.0),
        _switches=SimpleNamespace(max_day_loss=752.96, day_loss=lambda: 0.0),
        _completed_trade_costs_today=0.0,
    )

    result = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY26O1922850CE",
        quote={"bid": 45.8, "ask": 45.85, "tick_size": 0.05},
        order_manager=manager,
        data_hub=_Hub(15_059.20),
    )

    assert result.affordable is True
    assert result.capacity_blocker is None
    assert result.plan_risk_affordable is None
