from types import SimpleNamespace

import pytest

from nifty_scalper_bot.config.env_utils import (
    LIVE_DAILY_LOSS_PCT,
    LIVE_PER_TRADE_RISK_PCT,
)
from nifty_scalper_bot.execution.affordability import evaluate_minimum_lot_affordability
from nifty_scalper_bot.execution.margin_engine import MarginEngine
from nifty_scalper_bot.execution.order_manager_core import OrderManager, TradePlan


class _Switches:
    def __init__(self, max_day_loss: float, day_loss: float = 0.0) -> None:
        self.max_day_loss = max_day_loss
        self._day_loss = day_loss

    def day_loss(self) -> float:
        return self._day_loss


def _order_manager(
    *,
    max_day_loss: float = 319.09,
    day_loss: float = 0.0,
    completed_trade_costs: float = 0.0,
):
    manager = OrderManager.__new__(OrderManager)
    manager._risk_manager = SimpleNamespace(
        account_balance=15_954.60,
        settings=SimpleNamespace(
            per_trade_risk_pct=5.0,
            per_trade_cap_pct=100.0,
            min_lots_per_trade=1,
            max_lots_per_trade=1,
            atr_stop_multiple=1.0,
        ),
        _switches=_Switches(max_day_loss, day_loss),
        _completed_trade_costs_today=completed_trade_costs,
    )
    manager._margin_engine = MarginEngine(
        broker=object(), data_hub=None, lot_size_resolver=None, clock=lambda: 0.0
    )
    manager._margin_factor = 1.0
    manager._margin_buffer = 1.0
    manager._logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    manager.resolve_lot_size = lambda _symbol: 65
    return manager


def _plan(entry: float, stop: float) -> TradePlan:
    return TradePlan(
        symbol="NFO:NIFTY2690124050PE",
        side="BUY",
        quantity=65,
        entry_price=entry,
        stop_loss=stop,
        take_profit=entry + 2.0 * (entry - stop),
        product="NRML",
        requested_lots=1,
        resolved_lot_size=65,
        trace_id="daily-risk-regression",
    )


def test_entry_sizing_rejects_production_one_lot_risk_above_remaining_day_budget():
    manager = _order_manager(max_day_loss=319.09)
    plan = _plan(64.65, 59.70)  # 4.95 * 65 = 321.75

    decision = OrderManager._plan_entry_margin(
        manager,
        plan=plan,
        price=64.65,
        lot_size=65,
        available_balance=15_954.60,
    )

    assert not decision.ok
    assert decision.quantity == 0
    assert decision.reason == "MARGIN no_qty_after_risk"


def test_entry_sizing_accepts_one_lot_when_stop_risk_fits_remaining_day_budget():
    manager = _order_manager(max_day_loss=319.09)
    plan = _plan(65.30, 60.60)  # 4.70 * 65 = 305.50

    decision = OrderManager._plan_entry_margin(
        manager,
        plan=plan,
        price=65.30,
        lot_size=65,
        available_balance=15_954.60,
    )

    assert decision.ok
    assert decision.quantity == 65


def test_entry_sizing_accounts_for_already_consumed_day_loss_capacity():
    manager = _order_manager(max_day_loss=319.09, day_loss=100.0)
    plan = _plan(65.30, 60.60)  # 305.50 > 219.09 remaining

    decision = OrderManager._plan_entry_margin(
        manager,
        plan=plan,
        price=65.30,
        lot_size=65,
        available_balance=15_954.60,
    )

    assert not decision.ok
    assert decision.quantity == 0


def test_no_configured_daily_cap_preserves_existing_per_trade_risk_policy():
    manager = _order_manager(max_day_loss=0.0)
    plan = _plan(64.65, 59.70)

    decision = OrderManager._plan_entry_margin(
        manager,
        plan=plan,
        price=64.65,
        lot_size=65,
        available_balance=15_954.60,
    )

    assert decision.ok
    assert decision.quantity == 65


def test_affordability_reports_risk_without_changing_cash_readiness() -> None:
    manager = _order_manager(max_day_loss=319.09)
    manager._margin_factor = 1.1
    manager._margin_buffer = 0.9

    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"ask": 65.30},
        order_manager=manager,
        fallback_balance=15_954.60,
    )

    assert decision.affordable is True
    assert decision.remaining_daily_risk_budget == pytest.approx(319.09)
    assert decision.per_trade_risk_budget == pytest.approx(797.73)
    assert decision.effective_one_lot_risk_budget == pytest.approx(319.09)
    assert decision.max_stop_distance_one_lot == pytest.approx(319.09 / 65.0)
    assert decision.max_daily_loss == pytest.approx(319.09)
    assert decision.current_day_loss == pytest.approx(0.0)
    assert decision.completed_trade_costs_today == pytest.approx(0.0)
    assert decision.day_loss_source == "risk_switches"


def test_affordability_exposes_cost_adjusted_daily_loss_accounting() -> None:
    manager = _order_manager(
        max_day_loss=741.465,
        day_loss=367.403554,
        completed_trade_costs=136.653554,
    )

    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"ask": 65.30},
        order_manager=manager,
        fallback_balance=15_954.60,
    )

    assert decision.max_daily_loss == pytest.approx(741.465)
    assert decision.current_day_loss == pytest.approx(367.403554)
    assert decision.completed_trade_costs_today == pytest.approx(136.653554)
    assert decision.remaining_daily_risk_budget == pytest.approx(374.061446)


@pytest.mark.parametrize(
    "day_loss, affordable", [(0.0, False), (500.0, False), (741.465, False)]
)
def test_historical_five_percent_envelope_reserves_stop_limit_buffer(
    day_loss, affordable
):
    balance = 14_829.30
    manager = _order_manager(
        max_day_loss=balance * 0.05,
        day_loss=day_loss,
    )
    manager._risk_manager.account_balance = balance
    manager._risk_manager.settings.per_trade_risk_pct = 5.0
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2692223300CE",
        quote={"bid": 119.55, "ask": 119.80},
        order_manager=manager,
        fallback_balance=balance,
        plan_entry_price=119.80,
        plan_stop_loss=115.25,
    )
    assert decision.per_trade_risk_budget == pytest.approx(741.465)
    assert decision.remaining_daily_risk_budget == pytest.approx(741.465 - day_loss)
    assert decision.plan_cost_inclusive_risk > 4.55 * 65
    assert (
        decision.plan_stop_limit_cost_inclusive_risk
        > decision.effective_one_lot_risk_budget
    )
    assert decision.affordable is affordable


@pytest.mark.parametrize(
    "day_loss, expected_budget, affordable",
    [
        (0.0, 1135.48, True),
        (300.0, 1119.35, True),
        (800.0, 619.35, False),
        (1419.35, 0.0, False),
    ],
)
def test_requested_policy_still_binds_risk_and_remaining_day_budget(
    day_loss, expected_budget, affordable
) -> None:
    balance = 14_193.50
    manager = _order_manager(
        max_day_loss=balance * float(LIVE_DAILY_LOSS_PCT) / 100.0,
        day_loss=day_loss,
    )
    manager._risk_manager.account_balance = balance
    manager._risk_manager.settings.per_trade_risk_pct = float(LIVE_PER_TRADE_RISK_PCT)
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2692223300PE",
        quote={"bid": 76.2, "ask": 76.4},
        order_manager=manager,
        fallback_balance=balance,
        plan_entry_price=76.4,
        plan_stop_loss=68.8,
    )
    assert decision.per_trade_risk_budget == pytest.approx(1135.48)
    assert decision.max_daily_loss == pytest.approx(1419.35)
    assert decision.effective_one_lot_risk_budget == pytest.approx(expected_budget)
    assert (
        decision.plan_stop_limit_cost_inclusive_risk > decision.plan_cost_inclusive_risk
    )
    assert decision.affordable is affordable


def test_materialized_entry_refreshes_daily_loss_before_approving_candidate() -> None:
    """The 13:40 candidate must see net losses before the final broker gate."""
    manager = _order_manager(max_day_loss=558.645, day_loss=0.0)
    risk = manager._risk_manager
    calls = []

    def refreshed_snapshot():
        calls.append(1)
        risk._switches._day_loss = 241.527189
        return SimpleNamespace(day_loss=241.527189, max_day_loss=558.645)

    risk.snapshot = refreshed_snapshot
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"bid": 134.45, "ask": 134.55},
        order_manager=manager,
        fallback_balance=11_000.65,
        plan_entry_price=134.55,
        plan_stop_loss=130.10,
    )

    assert calls == [1]
    assert decision.current_day_loss == pytest.approx(241.527189)
    assert decision.remaining_daily_risk_budget == pytest.approx(317.117811)
    assert decision.plan_cost_inclusive_risk > 317.117811
    assert decision.affordable is False
    assert decision.reason == "minimum_lot_risk_unaffordable"


def test_cash_only_readiness_does_not_refresh_live_risk_snapshot() -> None:
    """Periodic readiness checks must not add broker P&L work."""
    manager = _order_manager(max_day_loss=558.645)

    def unexpected_snapshot():
        raise AssertionError("cash readiness must not refresh realized P&L")

    manager._risk_manager.snapshot = unexpected_snapshot
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"ask": 134.55},
        order_manager=manager,
        fallback_balance=11_000.65,
    )
    assert decision.cash_affordable is True
    assert decision.affordable is True


def test_materialized_entry_blocks_if_authoritative_snapshot_fails() -> None:
    """Snapshot errors cannot silently reuse a stale full-day risk allowance."""
    manager = _order_manager(max_day_loss=558.645, day_loss=0.0)

    def failed_snapshot():
        raise RuntimeError("risk ledger cannot be refreshed")

    manager._risk_manager.snapshot = failed_snapshot
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"bid": 134.45, "ask": 134.55},
        order_manager=manager,
        fallback_balance=11_000.65,
        plan_entry_price=134.55,
        plan_stop_loss=130.10,
    )
    assert decision.affordable is False
    assert decision.capacity_blocker == "risk"
    assert decision.reason == "risk_budget_unavailable"
    assert decision.day_loss_source == "risk_snapshot_unavailable"


def test_null_risk_snapshot_is_not_accepted_as_fresh_budget() -> None:
    """A falsey but successful risk read cannot resurrect consumed day budget."""
    manager = _order_manager(max_day_loss=558.645, day_loss=0.0)
    manager._risk_manager.snapshot = lambda: None
    decision = evaluate_minimum_lot_affordability(
        symbol="NFO:NIFTY2690124050PE",
        quote={"bid": 134.45, "ask": 134.55},
        order_manager=manager,
        fallback_balance=11_000.65,
        plan_entry_price=134.55,
        plan_stop_loss=130.10,
    )
    assert decision.affordable is False
    assert decision.reason == "risk_budget_unavailable"
