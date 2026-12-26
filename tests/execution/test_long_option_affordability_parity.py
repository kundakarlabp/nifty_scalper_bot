"""Parity: LIVE, recovery, and PAPER long-option BUY cash affordability."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from nifty_scalper_bot.execution.entry_recovery import (
    _affordable_quantity,
    install_entry_recovery,
)
from nifty_scalper_bot.execution.margin_engine import (
    MarginEngine,
    MarginInputs,
    estimate_fallback_cash_required,
)
from nifty_scalper_bot.execution.order_manager import TradePlan, TradePlanSubmitResult
from nifty_scalper_bot.execution.order_manager_core import OrderManager
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.utils.rate_limiter import RateLimiter

CAPITAL = 15_000.0
FACTOR = 1.1
BUFFER = 0.9
SYMBOL_CE = "NFO:NIFTY26DEC24500CE"
IST_OPEN = datetime(2026, 12, 24, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


class _Logger:
    def info(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def error(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def critical(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _Quotes:
    def __init__(self, price: float) -> None:
        self.quote = {"ask": price, "bid": price - 0.5, "ltp": price}

    def refresh_quote_now(self, _symbol: str, **_kwargs: Any) -> None:
        return None

    def get_quote(self, _symbol: str) -> dict[str, Any]:
        return dict(self.quote)


class _Broker:
    def get_orders(self) -> list[dict[str, Any]]:
        return []

    def get_positions(self) -> list[dict[str, Any]]:
        return []


class _Resolver:
    def __init__(self, lot: int) -> None:
        self.lot = lot

    def get_lot_size(self, _symbol: str) -> int:
        return self.lot


class _RecoveryManager:
    def __init__(self, *, lot: int, price: float, margin: float) -> None:
        self.responses = [
            TradePlanSubmitResult(
                accepted=False,
                reason="broker_rejected",
                details={
                    "broker_message": (
                        "insufficient funds; required margin exceeds available margin"
                    )
                },
                broker_attempted=True,
            ),
            TradePlanSubmitResult(
                accepted=True,
                order_id="retry-order",
                reason="accepted",
                broker_attempted=True,
            ),
        ]
        self.plans: list[TradePlan] = []
        self._logger = _Logger()
        self._market_data = _Quotes(price)
        self._broker = _Broker()
        self._instrument_resolver = _Resolver(lot)
        self._margin_factor = FACTOR
        self._margin_buffer = BUFFER
        self._last_order_decision: dict[str, Any] = {}
        self.margin = margin

    def submit_trade_plan_result(self, plan: TradePlan) -> TradePlanSubmitResult:
        self.plans.append(plan)
        return self.responses.pop(0)

    def _resolve_available_margin(self) -> tuple[float, str]:
        return self.margin, "fresh"

    def is_live_mode(self) -> bool:
        return False


install_entry_recovery(_RecoveryManager)


def _live_inputs(*, lot: int, price: float, balance: float) -> MarginInputs:
    return MarginInputs(
        symbol=SYMBOL_CE,
        side="BUY",
        price=price,
        stop_loss=price - 10.0,
        atr=None,
        requested_qty=lot,
        product="NRML",
        lot_size=lot,
        balance=balance,
        per_trade_risk_pct=100.0,
        per_trade_cap_pct=100.0,
        margin_factor=FACTOR,
        margin_buffer=BUFFER,
        contract_multiplier=float(lot),
        ist_now=IST_OPEN,
        min_lots_per_trade=1,
        max_lots_per_trade=1,
        atr_multiple=1.0,
    )


def _live_engine() -> MarginEngine:
    return MarginEngine(
        broker=object(), data_hub=None, lot_size_resolver=None, clock=lambda: 0.0
    )


def _canonical_required(*, lot: int, price: float) -> float:
    return estimate_fallback_cash_required(
        symbol=SYMBOL_CE,
        side="BUY",
        price=price,
        quantity=lot,
        margin_factor=FACTOR,
    )


def _live_affordable(*, lot: int, price: float, balance: float = CAPITAL) -> bool:
    decision = _live_engine().plan(_live_inputs(lot=lot, price=price, balance=balance))
    return bool(decision.ok and decision.quantity == lot)


def _recovery_affordable(*, lot: int, price: float, balance: float = CAPITAL) -> bool:
    manager = _RecoveryManager(lot=lot, price=price, margin=balance)
    plan = TradePlan(
        symbol=SYMBOL_CE,
        side="BUY",
        quantity=lot,
        entry_price=price,
        stop_loss=price - 10.0,
        take_profit=price + 20.0,
        signal_id="parity-signal",
        trace_id="parity-trace",
        tag="runner-entry",
    )
    result = manager.submit_trade_plan_result(plan)
    return bool(result.accepted and manager.plans[-1].quantity == lot)


class _PaperBroker:
    is_simulated_adapter = True

    def get_orders(self, **_k: Any) -> list[dict[str, Any]]:
        return []

    def get_positions(self, **_k: Any) -> list[dict[str, Any]]:
        return []

    def margins(self, **_k: Any) -> dict[str, Any]:
        return {"equity": {"available": {"live_balance": 0.0}}}


def _paper_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    lot: int,
    price: float,
    balance: float,
) -> OrderManager:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXECUTION_MODE", "PAPER")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "true")
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")
    monkeypatch.setenv("EXEC__MARGIN_FACTOR", str(FACTOR))
    monkeypatch.setenv("EXEC__MARGIN_BUFFER", str(BUFFER))

    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    om = OrderManager(
        broker_client=_PaperBroker(),
        position_manager=pm,
        rate_limiter=RateLimiter(),
    )
    om._margin_factor = FACTOR
    om._margin_buffer = BUFFER
    om._risk_manager = SimpleNamespace(
        current_balance=balance,
        settings=SimpleNamespace(
            per_trade_risk_pct=100.0,
            per_trade_cap_pct=100.0,
            min_lots_per_trade=1,
            max_lots_per_trade=1,
            atr_stop_multiple=1.0,
            contract_lot_size=lot,
        ),
        balance_source_label=lambda: "paper",
    )
    om._resolve_available_margin = lambda **_k: (balance, "paper")  # type: ignore[method-assign]
    om._get_latest_quote_safe = lambda _s: {  # type: ignore[method-assign]
        "ltp": price,
        "bid": price - 0.5,
        "ask": price,
    }
    om.set_instrument_resolver(SimpleNamespace(get_lot_size=lambda _s: lot))
    return om


def _paper_decision(om: OrderManager, *, lot: int, price: float) -> Any:
    decision, _ctx = om._pre_trade_decision(
        symbol=SYMBOL_CE,
        side="BUY",
        quantity=lot,
        product="NRML",
        price=price,
        stop_loss=price - 10.0,
    )
    return decision


@pytest.mark.parametrize(
    ("lot", "price", "expect_affordable"),
    [
        (65, 200.0, True),
        (65, 210.0, False),
        (75, 170.0, True),
        (75, 185.0, False),
    ],
)
def test_live_recovery_and_paper_share_canonical_long_option_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lot: int,
    price: float,
    expect_affordable: bool,
) -> None:
    required = _canonical_required(lot=lot, price=price)
    assert required == pytest.approx(price * lot)

    live_ok = _live_affordable(lot=lot, price=price)
    recovery_ok = _recovery_affordable(lot=lot, price=price)
    paper = _paper_manager(monkeypatch, tmp_path, lot=lot, price=price, balance=CAPITAL)
    paper_decision = _paper_decision(paper, lot=lot, price=price)
    paper_ok = bool(paper_decision.ok and paper_decision.quantity == lot)

    assert live_ok is expect_affordable
    assert recovery_ok is expect_affordable
    assert paper_ok is expect_affordable
    if expect_affordable:
        live_decision = _live_engine().plan(
            _live_inputs(lot=lot, price=price, balance=CAPITAL)
        )
        assert live_decision.est_required == pytest.approx(required)
        assert paper_decision.est_required == pytest.approx(required)


@pytest.mark.parametrize(("lot", "price"), [(65, 13_000.0), (75, 11_500.0)])
def test_paper_zero_balance_fallback_uses_canonical_long_option_cash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lot: int, price: float
) -> None:
    required = _canonical_required(lot=lot, price=price)
    stacked_required = price * lot * FACTOR
    canonical_balance = required / BUFFER
    stacked_balance = stacked_required / BUFFER
    # Premiums are chosen so stacked 1.1/0.9 exceeds the PAPER 1e6 convenience
    # floor while the canonical LIVE ceiling does not. That makes the invented
    # PAPER balance an observable proxy for the cash ceiling.
    assert stacked_balance > 1_000_000.0
    assert canonical_balance < 1_000_000.0

    paper = _paper_manager(monkeypatch, tmp_path, lot=lot, price=price, balance=0.0)
    assert paper.is_live_mode() is False
    decision = _paper_decision(paper, lot=lot, price=price)

    assert decision.est_required == pytest.approx(required)
    assert decision.available == pytest.approx(1_000_000.0)
    assert decision.available != pytest.approx(stacked_balance)
    assert decision.ok is True
    assert decision.quantity == lot


def test_paper_zero_balance_fifteen_thousand_ceiling_matches_live(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """₹15,000 LIVE/recovery ceilings stay authoritative; PAPER zero-balance
    must not reserve stacked 1.1/0.9 cash for the same 65- and 75-unit lots.
    """
    for lot, price in ((65, 200.0), (75, 170.0)):
        required = _canonical_required(lot=lot, price=price)
        live_ok = _live_affordable(lot=lot, price=price, balance=CAPITAL)
        recovery_ok = _recovery_affordable(lot=lot, price=price, balance=CAPITAL)
        paper_dir = tmp_path / f"paper-{lot}"
        paper_dir.mkdir()
        paper = _paper_manager(
            monkeypatch, paper_dir, lot=lot, price=price, balance=0.0
        )
        decision = _paper_decision(paper, lot=lot, price=price)
        assert live_ok is True
        assert recovery_ok is True
        assert decision.est_required == pytest.approx(required)
        assert CAPITAL * BUFFER >= required
        stacked_needed = (price * lot * FACTOR) / BUFFER
        canonical_needed = required / BUFFER
        assert stacked_needed > CAPITAL
        assert canonical_needed <= CAPITAL


def _mode_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mode: str,
    balance: float | None,
) -> OrderManager:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXECUTION_MODE", mode)
    monkeypatch.setenv("ENABLE_LIVE", "true" if mode == "LIVE" else "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true" if mode == "LIVE" else "false")
    monkeypatch.setenv("SHADOW_MODE", "true" if mode == "SHADOW" else "false")
    monkeypatch.setenv("PAPER_MODE", "true" if mode == "PAPER" else "false")
    monkeypatch.setenv("PAPER__ENABLED", "true" if mode == "PAPER" else "false")
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")
    monkeypatch.setenv("EXEC__MARGIN_FACTOR", str(FACTOR))
    monkeypatch.setenv("EXEC__MARGIN_BUFFER", str(BUFFER))

    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    om = OrderManager(
        broker_client=_PaperBroker(),
        position_manager=pm,
        rate_limiter=RateLimiter(),
    )
    resolved = 0.0 if balance is None else float(balance)
    om._resolve_available_margin = (  # type: ignore[method-assign]
        lambda **_k: (
            (None, "broker_unavailable") if balance is None else (resolved, "broker")
        )
    )
    om._get_latest_quote_safe = lambda _s: {  # type: ignore[method-assign]
        "ltp": 200.0,
        "bid": 199.5,
        "ask": 200.0,
    }
    om.set_instrument_resolver(SimpleNamespace(get_lot_size=lambda _s: 65))
    om._risk_manager = SimpleNamespace(
        current_balance=0.0 if balance is None else float(balance),
        settings=SimpleNamespace(
            per_trade_risk_pct=100.0,
            per_trade_cap_pct=100.0,
            min_lots_per_trade=1,
            max_lots_per_trade=1,
            atr_stop_multiple=1.0,
            contract_lot_size=65,
        ),
        balance_source_label=lambda: "test",
    )
    return om


def _plan_zero_or_balance(om: OrderManager) -> Any:
    decision, context = om._pre_trade_decision(
        symbol=SYMBOL_CE,
        side="BUY",
        quantity=65,
        product="NRML",
        price=200.0,
        stop_loss=190.0,
    )
    return decision, context


@pytest.mark.parametrize("mode", ["LIVE", "LIVE_SIMULATION"])
@pytest.mark.parametrize("balance", [0.0, -1.0, None])
def test_live_unavailable_broker_funds_never_replaced_with_synthetic_capital(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    balance: float | None,
) -> None:
    om = _mode_manager(monkeypatch, tmp_path, mode=mode, balance=balance)
    assert om.is_live_mode() is True
    decision, context = _plan_zero_or_balance(om)

    assert decision.ok is False
    assert decision.quantity == 0
    assert decision.available == 0.0
    assert decision.available != pytest.approx(1_000_000.0)
    assert "unavailable_balance" in str(decision.reason)
    assert context.get("skip_reason") == "margin_unavailable"
    assert context.get("available_source") != "fallback"


@pytest.mark.parametrize("mode", ["SHADOW", "SIMULATION"])
def test_non_paper_zero_balance_does_not_invent_synthetic_capital(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    om = _mode_manager(monkeypatch, tmp_path, mode=mode, balance=0.0)
    assert om.is_live_mode() is False
    decision, context = _plan_zero_or_balance(om)

    assert decision.ok is False
    assert decision.quantity == 0
    assert decision.available == 0.0
    assert decision.available != pytest.approx(1_000_000.0)
    assert context.get("available_source") != "fallback"


def test_paper_zero_balance_fallback_remains_paper_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    om = _mode_manager(monkeypatch, tmp_path, mode="PAPER", balance=0.0)
    assert om.is_live_mode() is False
    decision, context = _plan_zero_or_balance(om)

    assert decision.ok is True
    assert decision.quantity == 65
    assert decision.available == pytest.approx(1_000_000.0)
    assert context.get("available_source") == "fallback"


def test_live_fifteen_thousand_still_applies_canonical_cash_reserve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    om = _mode_manager(monkeypatch, tmp_path, mode="LIVE", balance=CAPITAL)
    decision, context = _plan_zero_or_balance(om)

    required = _canonical_required(lot=65, price=200.0)
    assert required == pytest.approx(13_000.0)
    assert CAPITAL * BUFFER >= required
    assert decision.ok is True
    assert decision.quantity == 65
    assert decision.est_required == pytest.approx(required)
    assert decision.available == pytest.approx(CAPITAL)
    assert context.get("available_source") != "fallback"


def test_live_zero_balance_still_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    om = _mode_manager(monkeypatch, tmp_path, mode="LIVE_SIMULATION", balance=0.0)
    decision, _ctx = _plan_zero_or_balance(om)
    assert decision.ok is False
    assert decision.available == 0.0
    assert "unavailable_balance" in str(decision.reason)


def test_canonical_live_cash_reserve_is_unchanged() -> None:
    required = estimate_fallback_cash_required(
        symbol=SYMBOL_CE,
        side="BUY",
        price=200.0,
        quantity=65,
        margin_factor=FACTOR,
    )
    assert required == pytest.approx(13_000.0)
    decision = _live_engine().plan(_live_inputs(lot=65, price=200.0, balance=CAPITAL))
    assert decision.ok is True
    assert decision.est_required == pytest.approx(13_000.0)
    assert decision.available == pytest.approx(CAPITAL)
    # 0.9 reserve still applies: 15_000 * 0.9 = 13_500 covers 13_000.
    assert CAPITAL * BUFFER >= required


@pytest.mark.parametrize(
    ("buffer", "price", "expected"),
    [(0.4, 100.0, 0), (1.0, 230.0, 65), (0.9, 200.0, 65)],
)
def test_recovery_cash_reserve_matches_canonical_valid_buffer(
    buffer: float, price: float, expected: int
) -> None:
    manager = _RecoveryManager(lot=65, price=price, margin=CAPITAL)
    manager._margin_buffer = buffer
    plan = SimpleNamespace(symbol=SYMBOL_CE, side="BUY", quantity=65)
    live = _live_engine().plan(
        replace(
            _live_inputs(lot=65, price=price, balance=CAPITAL), margin_buffer=buffer
        )
    )
    assert (live.quantity if live.ok else 0) == expected
    assert _affordable_quantity(manager, plan, price) == expected


def test_recovery_does_not_return_fractional_lot() -> None:
    manager = _RecoveryManager(lot=65, price=80.0, margin=CAPITAL)
    plan = SimpleNamespace(symbol=SYMBOL_CE, side="BUY", quantity=66)
    assert _affordable_quantity(manager, plan, 80.0) == 65
