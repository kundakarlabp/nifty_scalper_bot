from __future__ import annotations

from dataclasses import dataclass

import pytest

from nifty_scalper_bot.execution.execution_policy import ExecutionPolicy
from nifty_scalper_bot.utils.errors import OrderPlacementError


@dataclass
class DummyHub:
    quote: dict[str, float]

    def get_quote(self, symbol: str, allow_pull: bool = True) -> dict[str, float]:
        return dict(self.quote)


def test_build_plan_pegged_prices() -> None:
    hub = DummyHub({"best_bid": 100.0, "best_ask": 101.0})
    policy = ExecutionPolicy(
        hub, peg_k=0.25, retry_steps=3, timeout_sec=3.0, max_spread_pct=0.05
    )

    plan = policy.build_plan("TEST", "BUY")

    assert len(plan.limit_prices) == 3
    assert pytest.approx(plan.limit_prices[0], rel=1e-4) == 100.75
    assert pytest.approx(plan.limit_prices[1], rel=1e-4) == 101.0
    assert pytest.approx(plan.limit_prices[2], rel=1e-4) == 101.25
    assert plan.spread_pct > 0


def test_build_plan_rejects_wide_spread() -> None:
    hub = DummyHub({"best_bid": 100.0, "best_ask": 110.0})
    policy = ExecutionPolicy(
        hub, peg_k=0.1, retry_steps=2, timeout_sec=2.0, max_spread_pct=0.05
    )

    with pytest.raises(OrderPlacementError):
        policy.build_plan("TEST", "SELL")


def test_option_tier_cannot_widen_entry_or_apply_entry_cap_to_emergency_exit(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_ATM_PCT", "0.03")
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_LOW_PREMIUM_PCT", "0.06")
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_HARD_CAP_PCT", "0.10")
    monkeypatch.setenv("OPTION_LOW_PREMIUM_CUTOFF", "50")
    hub = DummyHub({"best_bid": 9.0, "best_ask": 9.5, "ltp": 10.0})
    policy = ExecutionPolicy(hub, max_spread_pct=0.015)
    with pytest.raises(OrderPlacementError, match="Spread too wide"):
        policy.build_plan("NFO:NIFTY26MAY23750CE", "BUY")
    plan = policy.build_plan("NFO:NIFTY26MAY23750CE", "SELL", emergency_exit=True)
    assert plan.spread_pct > 0


def test_execution_policy_rejects_option_spread_above_hard_cap(monkeypatch) -> None:
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_ATM_PCT", "0.03")
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_LOW_PREMIUM_PCT", "0.06")
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_HARD_CAP_PCT", "0.10")
    monkeypatch.setenv("OPTION_LOW_PREMIUM_CUTOFF", "50")
    hub = DummyHub({"best_bid": 10.0, "best_ask": 12.0, "ltp": 10.0})
    policy = ExecutionPolicy(hub, max_spread_pct=0.015)
    with pytest.raises(OrderPlacementError):
        policy.build_plan("NFO:NIFTY26MAY23750CE", "BUY")


def test_execution_policy_keeps_strict_index_spread(monkeypatch) -> None:
    monkeypatch.setenv("OPTION_EXEC_MAX_SPREAD_ATM_PCT", "0.03")
    hub = DummyHub({"best_bid": 100.0, "best_ask": 103.0, "ltp": 101.0})
    policy = ExecutionPolicy(hub, max_spread_pct=0.015)
    with pytest.raises(OrderPlacementError):
        policy.build_plan("NSE:NIFTY", "BUY")


@pytest.mark.parametrize(
    "points, expected", [("30", 0.0075), ("0.4", 0.004), ("0", 0.0075)]
)
def test_manager_normalizes_spread_once(monkeypatch, points, expected):
    import logging
    from types import SimpleNamespace

    from nifty_scalper_bot.execution.order_manager_core import OrderManager

    monkeypatch.setenv("LIQ__MAX_SPREAD_PCT", points)
    monkeypatch.setenv("EXECUTION_MAX_OPTION_SPREAD_PCT", "0.75")
    manager = SimpleNamespace(
        _margin_factor=1.1,
        _margin_buffer=0.9,
        _execution_policy=None,
        _data_hub=DummyHub({"bid": 99.625, "ask": 100.375}),
        _logger=logging.getLogger(__name__),
    )
    OrderManager._maybe_init_execution_policy(manager)  # type: ignore[arg-type]
    assert manager._execution_policy.max_spread_pct == pytest.approx(expected)


def test_option_midpoint_boundary_and_invalid_book():
    symbol = "NFO:NIFTY26MAY23750PE"
    hub = DummyHub({"bid": 99.625, "ask": 100.375})
    policy = ExecutionPolicy(hub, max_spread_pct=0.0075)
    assert policy.build_plan(symbol, "BUY").spread_pct == pytest.approx(0.0075)
    for quote in (
        {"bid": 99.625, "ask": 100.376},
        {"bid": 101.0, "ask": 100.0},
        {"ltp": 100.0},
        {"ask": 100.0, "ltp": 100.0},
    ):
        hub.quote = quote
        with pytest.raises(OrderPlacementError):
            policy.build_plan(symbol, "BUY")


def test_order_diagnostics_use_midpoint_at_spread_boundary():
    from nifty_scalper_bot.execution.order_manager_core import OrderManager

    manager = object.__new__(OrderManager)
    quote = {"bid": 99.625, "ask": 100.376}
    diagnostics = manager._extract_quote_diagnostics(quote)
    assert diagnostics["spread_pct"] > 0.75
    assert (quote["ask"] - quote["bid"]) / quote["ask"] * 100 < 0.75
