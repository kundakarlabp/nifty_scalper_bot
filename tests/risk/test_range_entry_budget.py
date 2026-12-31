"""Risk-owner budget used by range VWAP final repricing."""

from types import SimpleNamespace

import pytest

from nifty_scalper_bot.risk.risk_manager import RiskManager


@pytest.mark.parametrize(
    ("balance", "pct", "day_cap", "loss", "expected"),
    [
        (15000.0, 8.0, 1500.0, 0.0, 1200.0),
        (15000.0, 8.0, 1500.0, 900.0, 600.0),
        (10000.0, 8.0, 1000.0, 1000.0, None),
        (15000.0, 8.0, 0.0, 0.0, None),
        (float("nan"), 8.0, 1500.0, 0.0, None),
        (15000.0, float("inf"), 1500.0, 0.0, None),
    ],
)
def test_range_budget_uses_verified_balance_and_remaining_day(
    balance, pct, day_cap, loss, expected
):
    owner = SimpleNamespace(
        snapshot=lambda: None,
        account_balance=balance,
        settings=SimpleNamespace(per_trade_risk_pct=pct),
        _switches=SimpleNamespace(max_day_loss=day_cap, day_loss=lambda: loss),
    )
    assert RiskManager.remaining_entry_risk_budget(owner) == expected
