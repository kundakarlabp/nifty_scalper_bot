from __future__ import annotations

import pytest

from nifty_scalper_bot.config.settings import RiskSettings
from nifty_scalper_bot.risk import net_rr_gate, risk_manager
from nifty_scalper_bot.risk.cost_model import estimate_round_trip_cost
from nifty_scalper_bot.risk.net_rr_gate import evaluate_final_net_rr
from nifty_scalper_bot.risk.risk_manager import OrderSignal, RiskManager


class _Positions:
    def __init__(self, trades: int = 0) -> None:
        self._trades = trades

    def trades_today(self) -> int:
        return self._trades

    def get_all_positions(self):
        return []

    def get_realized_pnl(self) -> float:
        return 0.0

    def get_total_exposure(self) -> float:
        return 0.0


def test_final_live_rr_does_not_charge_entry_half_spread_twice(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "0")
    signal = OrderSignal(
        symbol="NFO:NIFTY2690124150PE",
        side="BUY",
        quantity=65,
        price=100.50,
        stop_loss=92.50,
        take_profit=116.50,
        metadata={"bid": 99.50, "ask": 100.50},
    )

    result = evaluate_final_net_rr(signal)

    assert result is not None
    full_crossing_cost = estimate_round_trip_cost(
        entry_price=100.50,
        exit_price=116.50,
        quantity=65,
        half_spread=0.50,
    ).total
    # The order price is already the executable ask, so only the future SELL
    # crossing remains to be modelled. The generic cost helper still models
    # both crossings by default; the final live gate must remove one half-spread.
    assert result.target_cost == pytest.approx(full_crossing_cost - (0.50 * 65))
    assert result.half_spread == pytest.approx(0.50)


def test_reference_price_rr_keeps_full_round_trip_spread_cost(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "0")
    signal = OrderSignal(
        symbol="NFO:NIFTY2690124150PE",
        side="BUY",
        quantity=65,
        price=100.00,
        stop_loss=92.00,
        take_profit=116.00,
        metadata={"bid": 99.50, "ask": 100.50},
    )

    result = evaluate_final_net_rr(signal)

    assert result is not None
    full_crossing_cost = estimate_round_trip_cost(
        entry_price=100.00,
        exit_price=116.00,
        quantity=65,
        half_spread=0.50,
    ).total
    assert result.target_cost == pytest.approx(full_crossing_cost)


def test_daily_risk_rejection_reports_full_cap_when_no_loss_today(monkeypatch) -> None:
    monkeypatch.setenv("PAPER_MODE", "true")
    settings = RiskSettings(
        daily_loss_pct=2.0,
        per_trade_risk_pct=10.0,
        cooldown_on_reject_seconds=0.0,
    )
    risk = RiskManager(
        settings=settings,
        position_manager=_Positions(),
        account_balance=15_589.60,
    )
    signal = OrderSignal(
        symbol="NFO:NIFTY2690124150PE",
        side="BUY",
        quantity=65,
        price=64.25,
        stop_loss=58.80,
        take_profit=75.15,
    )

    allowed, reason = risk.check_order(signal, live_enabled=True)

    assert allowed is False
    assert reason == (
        "daily stop-risk cap exceeded: required=354.25 available=311.79 "
        "day_loss=0.00 cap=311.79"
    )
    assert risk._last_rejection == "DAILY_RISK_BUDGET"
    assert risk._switches.day_loss() == pytest.approx(0.0)
    assert risk._switches.max_day_loss == pytest.approx(311.792)


class _VerifiedHub:
    def __init__(self, available: float) -> None:
        self.available = available

    def get_available_balance(self, *, force: bool = False) -> float:
        return self.available


def test_verified_broker_funds_repair_startup_day_cap_before_first_trade() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0, per_trade_risk_pct=5.0),
        position_manager=_Positions(),
        account_balance=59.20,
    )
    assert risk._switches.max_day_loss == pytest.approx(2.96)
    risk._data_hub = _VerifiedHub(15_059.20)

    assert risk.refresh_account_balance(force=True) == pytest.approx(15_059.20)
    assert risk._switches.max_day_loss == pytest.approx(752.96)
    assert risk._switches.day_loss() == pytest.approx(0.0)


def test_verified_deposit_cannot_increase_day_cap_after_a_trade() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(trades=1),
        account_balance=59.20,
    )
    risk._data_hub = _VerifiedHub(15_059.20)

    assert risk.refresh_account_balance(force=True) == pytest.approx(15_059.20)
    assert risk._switches.max_day_loss == pytest.approx(2.96)


def test_premium_debit_cannot_shrink_frozen_day_cap_after_trade() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(trades=1),
        account_balance=15_059.20,
    )
    risk._data_hub = _VerifiedHub(10_000.0)

    risk.refresh_account_balance(force=True)

    # Free cash still shrinks for affordability; the daily loss allowance
    # is established from pre-entry capital, not option premium debits.
    assert risk.account_balance == pytest.approx(10_000.0)
    assert risk._switches.max_day_loss == pytest.approx(752.96)


def test_open_breaker_cannot_be_relaxed_by_balance_reconciliation() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(),
        account_balance=59.20,
    )
    risk._breaker_tripped = True
    risk._data_hub = _VerifiedHub(15_059.20)

    risk.refresh_account_balance(force=True)

    assert risk._switches.max_day_loss == pytest.approx(2.96)


def test_verified_zero_cash_never_uses_stale_positive_balance() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(),
        account_balance=15_059.20,
    )
    risk._data_hub = _VerifiedHub(0.0)

    assert risk.refresh_account_balance(force=True) == pytest.approx(0.0)
    assert risk.account_balance == pytest.approx(0.0)
    assert risk.available_balance == pytest.approx(0.0)
    assert risk.balance_source_label() == "live"


def test_zero_cash_in_valid_margin_payload_is_not_replaced_by_cached_cash() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(),
        account_balance=15_059.20,
    )

    assert risk._extract_balance_from_payload(
        {"equity": {"available": {"live_balance": 0.0}}}
    ) == pytest.approx(0.0)


def test_deposit_after_trade_cannot_bypass_frozen_daily_loss_switch() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(trades=1),
        account_balance=59.20,
    )
    risk._data_hub = _VerifiedHub(15_059.20)
    risk.refresh_account_balance(force=True)
    assert risk.account_balance == pytest.approx(15_059.20)
    assert risk._switches.max_day_loss == pytest.approx(2.96)

    risk._switches.record_pnl(-3.50)
    assert risk._check_daily_loss_limit() is False
    assert risk._breaker_tripped is True


def test_malformed_margin_payload_never_impersonates_verified_cash() -> None:
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(),
        account_balance=15_059.20,
    )
    assert risk._extract_balance_from_payload({"available": "unknown"}) is None


def test_failed_force_refresh_does_not_expand_frozen_risk_cap() -> None:
    class _UnavailableHub:
        def get_available_balance(self, *, force=False):
            return None

        def get_account_snapshot(self, *, force=False):
            return {}

    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0),
        position_manager=_Positions(),
        account_balance=59.20,
    )
    risk._data_hub = _UnavailableHub()
    assert risk.refresh_account_balance(force=True) == pytest.approx(59.20)
    assert risk.balance_source_label() == "cache"
    assert risk._switches.max_day_loss == pytest.approx(2.96)


@pytest.mark.parametrize(
    "failure",
    [
        "missing_target",
        "nan_stop",
        "infinite_target",
        "cost_exception",
        "nonfinite_cost",
    ],
)
def test_real_option_entry_fails_closed_on_unavailable_net_rr(
    monkeypatch, failure
) -> None:
    for name in ("BROKER_SIMULATION", "PAPER_MODE", "PAPER__ENABLED", "SHADOW_MODE"):
        monkeypatch.delenv(name, raising=False)
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=10.0, per_trade_risk_pct=10.0),
        position_manager=_Positions(),
        account_balance=100_000.0,
    )
    signal = OrderSignal(
        symbol="NFO:NIFTY2690124150PE",
        side="BUY",
        quantity=65,
        price=100.0,
        stop_loss=92.0,
        take_profit=120.0,
    )
    if failure == "missing_target":
        signal.take_profit = None
    elif failure == "nan_stop":
        signal.stop_loss = float("nan")
    elif failure == "infinite_target":
        signal.take_profit = float("inf")
    elif failure == "cost_exception":

        def broken_cost(**_kwargs):
            raise ValueError("cost failure")

        monkeypatch.setattr(net_rr_gate, "evaluate_net_reward_risk", broken_cost)
    else:
        monkeypatch.setattr(
            net_rr_gate,
            "estimate_protective_stop_limit_loss",
            lambda **_kwargs: float("nan"),
        )
    allowed, reason = risk.check_order(signal, live_enabled=True)
    assert not allowed
    assert reason.startswith("net reward-risk")
    assert risk._last_rejection == "NET_RR_UNAVAILABLE"


def test_live_admission_reuses_one_economic_result(monkeypatch) -> None:
    for name in ("BROKER_SIMULATION", "PAPER_MODE", "PAPER__ENABLED", "SHADOW_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    risk = RiskManager(
        settings=RiskSettings(daily_loss_pct=10.0, per_trade_risk_pct=10.0),
        position_manager=_Positions(),
        account_balance=100_000.0,
    )
    signal = OrderSignal(
        symbol="NFO:NIFTY2690124150PE",
        side="BUY",
        quantity=65,
        price=100.0,
        stop_loss=92.0,
        take_profit=120.0,
    )
    calls = []

    def counted(order):
        calls.append(order)
        return evaluate_final_net_rr(order)

    monkeypatch.setattr(risk_manager, "evaluate_final_net_rr", counted)
    monkeypatch.setattr(RiskManager, "_check_order_core", lambda *_args: (True, ""))
    assert risk.check_order(signal, live_enabled=True)[0]
    assert calls == [signal]
