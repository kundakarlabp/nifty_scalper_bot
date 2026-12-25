from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from nifty_scalper_bot.execution.bracket_core import tick_exchange_epoch
from nifty_scalper_bot.execution.bracket_manager import BracketManager


class _OM:
    def __init__(self) -> None:
        self._broker = None

    def place_order(self, **_kwargs: Any) -> str:
        return "EX-1"

    def cancel_order(self, _order_id: str) -> bool:
        return True


class _FakeMarketData:
    def __init__(self) -> None:
        self.callbacks: dict[str, Any] = {}

    def subscribe(self, symbol: str, callback: Any) -> None:
        self.callbacks[symbol] = callback


def _make_manager(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, market_data: Any = None
) -> BracketManager:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BRACKET_AUTO_RESTORE", "false")
    return BracketManager(order_manager=_OM(), market_data=market_data)


def test_resubscribe_restored_brackets_passes_tick_and_exchange_ts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mdm = _FakeMarketData()
    mgr = _make_manager(monkeypatch, tmp_path, market_data=mdm)
    symbol = "NFO:NIFTY26DEC24500CE"
    mgr.register_virtual_bracket(
        order_id="ENT-RESUB",
        symbol=symbol,
        side="BUY",
        qty=65,
        price=100.0,
        sl=90.0,
        tp=120.0,
    )
    bracket = mgr.get_bracket("ENT-RESUB")
    assert bracket is not None
    bracket.active = True
    bracket.remaining_quantity = 65

    captured: list[dict[str, Any]] = []

    def _spy_on_tick(
        sym: str,
        ltp: float,
        exchange_ts: float | None = None,
        *,
        defer_submission: bool = False,
        tick: Any = None,
    ) -> None:
        captured.append(
            {
                "symbol": sym,
                "ltp": ltp,
                "exchange_ts": exchange_ts,
                "tick": tick,
            }
        )

    monkeypatch.setattr(mgr, "on_tick", _spy_on_tick)
    mgr._resubscribe_restored_brackets()

    ex_dt = datetime(2026, 12, 24, 5, 30, 12, tzinfo=timezone.utc)
    tick_payload = {
        "symbol": symbol,
        "ltp": 105.25,
        "bid": 105.0,
        "ask": 105.5,
        "exchange_timestamp": ex_dt,
    }
    mdm.callbacks[symbol](tick_payload)

    assert len(captured) == 1
    assert captured[0]["symbol"] == symbol
    assert captured[0]["ltp"] == pytest.approx(105.25)
    assert captured[0]["exchange_ts"] == pytest.approx(
        tick_exchange_epoch(tick_payload)
    )
    assert captured[0]["tick"] is tick_payload


def test_confirm_entry_fill_distance_shift_below_zero_clamps_and_flags(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path)
    mgr.register_virtual_bracket(
        order_id="ENT-NEG-SL",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=10.0,
        sl=2.0,
        tp=26.0,
        trade_provenance={
            "bracket_anchor_mode": "distance",
            "approved_risk_budget": 520.0,
        },
    )
    with caplog.at_level(logging.CRITICAL):
        mgr.confirm_entry_fill("ENT-NEG-SL", 7.0, 65)

    bracket = mgr.get_bracket("ENT-NEG-SL")
    assert bracket is not None
    assert 0.05 <= bracket.sl_trigger_price < 7.0
    assert bracket.initial_sl_trigger_price == bracket.sl_trigger_price
    assert any(
        "BRACKET_POST_FILL_STOP_CLAMPED" in r.getMessage()
        or "BRACKET_POST_FILL_STOP_INVALID" in r.getMessage()
        for r in caplog.records
    )


def test_confirm_entry_fill_enforces_approved_risk_budget_without_loosening(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path)
    mgr.register_virtual_bracket(
        order_id="ENT-BUDGET",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=100.0,
        sl=88.0,  # 12 pts * 65 = 780 > 520 budget
        tp=124.0,
        trade_provenance={
            "bracket_anchor_mode": "distance",
            "approved_risk_budget": 520.0,
        },
    )
    with caplog.at_level(logging.CRITICAL):
        mgr.confirm_entry_fill("ENT-BUDGET", 100.0, 65)

    bracket = mgr.get_bracket("ENT-BUDGET")
    assert bracket is not None
    # 520 / 65 = 8.00 max risk per unit -> SL tightened to 92.00
    assert bracket.sl_trigger_price == pytest.approx(92.0)
    assert any(
        "BRACKET_POST_FILL_STOP_CLAMPED" in r.getMessage() for r in caplog.records
    )


def test_confirm_entry_fill_never_loosens_existing_exchange_or_trailed_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path)
    mgr.register_virtual_bracket(
        order_id="ENT-NOLOOSEN",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=100.0,
        sl=95.0,
        tp=120.0,
        trade_provenance={"bracket_anchor_mode": "distance"},
    )
    bracket = mgr.get_bracket("ENT-NOLOOSEN")
    assert bracket is not None
    bracket.exchange_stop_order_id = "EX-SL-99"
    bracket.exchange_stop_trigger_price = 95.0

    mgr.confirm_entry_fill("ENT-NOLOOSEN", 98.0, 65)
    assert bracket.sl_trigger_price == pytest.approx(95.0)

    # Repeated partial fill after trailing upward must not loosen either.
    bracket.exchange_stop_order_id = None
    bracket.exchange_stop_trigger_price = None
    bracket.entry_confirmed = True
    bracket.sl_trigger_price = 96.5
    mgr.confirm_entry_fill("ENT-NOLOOSEN", 97.0, 65)
    assert bracket.sl_trigger_price == pytest.approx(96.5)


def test_confirm_entry_fill_absolute_mode_flags_stop_above_fill_and_stays_active(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path)
    mgr.register_virtual_bracket(
        order_id="ENT-ABS",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=100.0,
        sl=95.0,
        tp=120.0,
        trade_provenance={"bracket_anchor_mode": "absolute"},
    )
    with caplog.at_level(logging.CRITICAL):
        mgr.confirm_entry_fill("ENT-ABS", 94.0, 65)

    bracket = mgr.get_bracket("ENT-ABS")
    assert bracket is not None
    assert bracket.active is True
    assert bracket.sl_trigger_price == pytest.approx(95.0)
    assert any(
        "BRACKET_POST_FILL_STOP_BREACHED_AT_FILL" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize(
    "reason",
    ["TIME_STOP held=720s progress=0.10R", "RANGE_VWAP_MAX_HOLD held=900s"],
)
def test_time_exits_price_off_executable_bid_not_ltp_minus_2pct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reason: str
) -> None:
    mgr = _make_manager(monkeypatch, tmp_path)
    mgr.register_virtual_bracket(
        order_id="ENT-TIME",
        symbol="NFO:NIFTY26DEC24500CE",
        side="BUY",
        qty=65,
        price=145.0,
        sl=135.0,
        tp=165.0,
    )
    bracket = mgr.get_bracket("ENT-TIME")
    assert bracket is not None
    bracket.last_ltp = 150.0
    mgr._extract_exit_quote = lambda _s: (148.50, 148.80, 150.0)  # type: ignore[method-assign]

    order_type, price, meta = mgr._price_exit_order(
        bracket=bracket,
        symbol=bracket.symbol,
        side="SELL",
        reason=reason,
        preferred_order_type="LIMIT",
        qty=65,
    )
    assert order_type == "LIMIT"
    assert meta["mode"] == "TIME_STOP_LIMIT"
    assert meta["bid"] == pytest.approx(148.50)
    # 148.50 - 5 * 0.05 = 148.25, NOT 150.0 * 0.98 = 147.00
    assert price == pytest.approx(148.25)

    # Missing quote falls back to MARKET so mandatory time-stop never stalls.
    bracket.last_ltp = 0.0
    bracket.entry_price = 0.0
    mgr._extract_exit_quote = lambda _s: (None, None, None)  # type: ignore[method-assign]
    fb_type, fb_price, fb_meta = mgr._price_exit_order(
        bracket=bracket,
        symbol=bracket.symbol,
        side="SELL",
        reason=reason,
        preferred_order_type="LIMIT",
        qty=65,
    )
    assert fb_type == "MARKET"
    assert fb_price is None
    assert fb_meta["fallback"] is True
