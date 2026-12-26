from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import time_ns
from types import SimpleNamespace
from typing import Any

import pytest

from nifty_scalper_bot.config.settings import RiskSettings
from nifty_scalper_bot.execution.order_manager_core import OrderManager
from nifty_scalper_bot.execution.position_manager import PositionManager
from nifty_scalper_bot.risk.risk_manager import RiskManager, RiskState
from nifty_scalper_bot.utils.rate_limiter import RateLimiter


def test_build_snapshot_preserves_frozen_max_day_loss_after_premium_debit(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    settings = RiskSettings(
        daily_loss_pct=5.0,
        max_daily_loss_absolute=1000.0,
        per_trade_risk_pct=5.0,
    )
    rm = RiskManager(
        settings=settings,
        position_manager=pm,
        account_balance=20_000.0,
    )
    initial_snap = rm._build_snapshot()
    assert initial_snap.max_day_loss == pytest.approx(1000.0)
    assert initial_snap.daily_loss_limit == pytest.approx(1000.0)

    # Simulate option purchase converting ₹16,250 cash into an open option asset.
    rm.account_balance = 3_750.0
    after_buy_snap = rm._build_snapshot()
    assert after_buy_snap.max_day_loss == pytest.approx(1000.0)
    assert after_buy_snap.daily_loss_limit == pytest.approx(
        1000.0
    ), "daily_loss_limit must not collapse to 5% of remaining free cash (187.50)"


def test_risk_state_records_drawdown_and_streak_when_metrics_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nifty_scalper_bot.risk.risk_manager as rm_mod

    class _BoomMetrics:
        @staticmethod
        def set_pnl_breakdown(**_kwargs: Any) -> None:
            raise RuntimeError("metrics down")

    monkeypatch.setattr(rm_mod, "METRICS", _BoomMetrics())
    state = RiskState(
        quote_stale_ms_threshold=5000,
        spread_widen_mult=3.0,
        max_intraday_dd=-1000.0,
        max_consecutive_losses=2,
    )
    now = time_ns()
    state.on_tick(100.0, 101.0, ts_ns=now)
    state.on_trade_update(0.0, 0.0)
    state.on_trade_update(-600.0, 0.0)
    state.on_trade_update(-1200.0, 0.0)
    allowed, reasons = state.should_trade(now_ns=now)
    assert not allowed
    assert {"DD", "LOSER_STREAK"} <= reasons


def test_risk_manager_soft_override_never_bypasses_tripped_breaker_or_inverts_stale(
    tmp_path: Path,
) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    rm = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0, per_trade_risk_pct=5.0),
        position_manager=pm,
        account_balance=20_000.0,
    )
    state = RiskState(
        quote_stale_ms_threshold=5000,
        spread_widen_mult=3.0,
        max_intraday_dd=-1000.0,
        max_consecutive_losses=3,
    )
    state.on_tick(100.0, 101.0, ts_ns=time_ns() - 6_000_000_000)
    rm.bind_risk_state(state)

    rm._soft_override = True
    rm._breaker_tripped = True
    assert rm.can_trade("NFO:NIFTY26DEC24500CE") is False

    rm._breaker_tripped = False
    rm._soft_override = False
    without_override = rm.can_trade("NFO:NIFTY26DEC24500CE")
    rm._soft_override = True
    with_override = rm.can_trade("NFO:NIFTY26DEC24500CE")
    # Soft override must never be stricter than normal mode on STALE alone.
    assert with_override == without_override

    state.on_tick(100.0, 101.0, ts_ns=time_ns())
    state._reasons.update({"DD", "LOSER_STREAK"})
    assert not rm.can_trade("NFO:NIFTY26DEC24500CE")
    state._reasons.clear()
    rm._cooldown_until = datetime.now(timezone.utc) + timedelta(seconds=60)
    assert not rm.can_trade("NFO:NIFTY26DEC24500CE")


def test_live_margin_check_never_invents_one_million_fallback_balance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("ENABLE_LIVE", "false")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")

    class _ZeroFundsBroker:
        is_simulated_adapter = True

        def get_orders(self, **_k: Any) -> list[dict[str, Any]]:
            return []

        def get_positions(self, **_k: Any) -> list[dict[str, Any]]:
            return []

        def margins(self, **_k: Any) -> dict[str, Any]:
            return {"equity": {"available": {"live_balance": 0.0}}}

    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    om = OrderManager(
        broker_client=_ZeroFundsBroker(),
        position_manager=pm,
        rate_limiter=RateLimiter(),
    )
    om._resolve_available_margin = lambda **_k: (0.0, "broker")  # type: ignore[method-assign]
    om._get_latest_quote_safe = lambda _s: {"ltp": 100.0, "bid": 99.5, "ask": 100.5}  # type: ignore[method-assign]
    om.set_instrument_resolver(SimpleNamespace(get_lot_size=lambda _s: 65))

    decision, _ctx = om._pre_trade_decision(
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        quantity=65,
        product="MIS",
        price=100.0,
    )
    assert decision.ok is False
    assert decision.available == 0.0
    assert "unavailable_balance" in decision.reason


def test_soft_override_cannot_suppress_new_hard_loss_breaker(tmp_path: Path) -> None:
    pm = PositionManager(state_file=str(tmp_path / "positions.json"))
    rm = RiskManager(
        settings=RiskSettings(daily_loss_pct=5.0, max_daily_loss_absolute=1000.0),
        position_manager=pm,
        account_balance=20_000.0,
    )
    rm.reset_on_start(override=True)
    rm._switches.record_pnl(-1200.0)
    rm._trip_on_switch_breach()
    assert rm._breaker_tripped is True
    assert "Daily loss" in (rm._breaker_reason or "")
