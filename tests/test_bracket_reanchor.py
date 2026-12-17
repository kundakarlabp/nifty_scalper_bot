"""Regression tests: stale SL/TP bracket re-anchored to live protected price.

Strategy SL/TP are computed off the option premium at signal time. When the
premium moves before submission, distance-derived brackets must move with the
protected price to preserve risk and reward. Absolute technical invalidations
must remain fixed and fail closed if repricing makes their geometry invalid.
"""

from __future__ import annotations

import logging
import types
from typing import Any

import pytest

from nifty_scalper_bot.execution.order_manager import OrderManager, TradePlan
from nifty_scalper_bot.strategies.premium_risk_geometry import (
    apply_premium_risk_contract,
)
from nifty_scalper_bot.strategies.runner import StrategyRunner
from nifty_scalper_bot.strategies.signal_generator import Signal


def _plan(
    side: str,
    entry: float,
    sl: float,
    tp: float,
    *,
    anchor_mode: str = "distance",
) -> TradePlan:
    return TradePlan(
        symbol="NFO:NIFTY2662324050CE",
        side=side,  # type: ignore[arg-type]
        quantity=65,
        entry_price=entry,
        stop_loss=sl,
        take_profit=tp,
        bracket_anchor_mode=anchor_mode,  # type: ignore[arg-type]
    )


class _Stub:
    _logger = logging.getLogger("reanchor-test")


def _reanchor(plan: TradePlan, price: float) -> TradePlan:
    return OrderManager._reanchor_bracket_to_price(_Stub(), plan, price)


async def test_buy_stale_band_reanchored_preserving_distances() -> None:
    # Signal-time band [108.56, 116.93] around entry 112.7; live price jumped
    # to 138.45 -> original TP (116.93) is below live price (invalid).
    plan = _plan("BUY", entry=112.70, sl=108.56, tp=116.93)
    out = _reanchor(plan, 138.45)

    # Distances preserved: sl_dist=4.14, tp_dist=4.23
    assert out.stop_loss == 134.31  # 138.45 - 4.14
    assert out.take_profit == 142.68  # 138.45 + 4.23
    # Now a valid long bracket.
    assert out.stop_loss < 138.45 < out.take_profit


async def test_sell_stale_band_reanchored() -> None:
    # Short: valid means tp < price < sl. Signal entry 112.7, sl above, tp below.
    plan = _plan("SELL", entry=112.70, sl=116.93, tp=108.56)
    out = _reanchor(plan, 90.00)
    # sl_dist=4.23, tp_dist=4.14
    assert out.stop_loss == 94.23  # 90 + 4.23
    assert out.take_profit == 85.86  # 90 - 4.14
    assert out.take_profit < 90.00 < out.stop_loss


async def test_distance_bracket_reanchors_even_while_old_levels_remain_valid() -> None:
    plan = _plan("BUY", entry=130.0, sl=125.0, tp=140.0)
    out = _reanchor(plan, 131.0)  # 125 < 131 < 140 already valid

    assert out.stop_loss == 126.0
    assert out.take_profit == 141.0


async def test_reanchor_is_labelled_as_pre_submit_plan_adjustment(caplog) -> None:
    plan = _plan("BUY", entry=130.0, sl=125.0, tp=140.0)

    with caplog.at_level(logging.INFO, logger="reanchor-test"):
        _reanchor(plan, 131.0)

    record = next(
        item
        for item in caplog.records
        if "TRADE_PLAN_BRACKET_REANCHORED" in item.getMessage()
    )
    assert record.levelno == logging.INFO
    assert "stage=pre_submit" in record.getMessage()
    assert "broker_attempted=False" in record.getMessage()


async def test_absolute_invalidation_passes_through_unchanged() -> None:
    plan = _plan(
        "BUY",
        entry=130.0,
        sl=125.0,
        tp=140.0,
        anchor_mode="absolute_level",
    )
    out = _reanchor(plan, 131.0)

    assert out.stop_loss == 125.0
    assert out.take_profit == 140.0
    assert out is plan  # untouched


async def test_missing_levels_untouched() -> None:
    plan = TradePlan(
        symbol="NFO:NIFTY2662324050CE",
        side="BUY",
        quantity=65,
        entry_price=112.0,
        stop_loss=None,
        take_profit=None,
    )
    out = _reanchor(plan, 138.45)
    assert out is plan


def test_materialized_explicit_premium_stop_is_marked_absolute() -> None:
    runner = types.SimpleNamespace(
        _logger=logging.getLogger("materialize-test"),
        _validate_long_option_geometry=lambda **kwargs: kwargs["signal"],
        _anchor_sl_tp_to_execution=lambda **kwargs: kwargs["signal"],
    )
    signal = Signal(
        action="BUY",
        symbol="NFO:NIFTY2662324050CE",
        quantity=65,
        confidence=0.8,
        reason="technical_invalidation",
        stop_loss=97.5,
        take_profit=105.0,
        metadata={"setup_invalidation_premium": 97.5},
    )

    out = StrategyRunner._materialize_option_trade_plan(
        runner,
        signal,
        execution_price=100.0,
        atr=2.0,
        entry_side="BUY",
    )

    assert out.metadata["option_trade_plan_source"] == "explicit_premium_stop"
    assert out.metadata["bracket_anchor_mode"] == "absolute_level"


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    ("entry", "stop", "target", "proof_stop", "proof_target", "error"),
    [
        (104.1, 97.95, 114.1, 97.95, 114.1, None),
        (97.95, 97.95, 114.1, 97.95, 114.1, "invalid"),
        (115.0, 97.95, 114.1, 97.95, 114.1, "invalid"),
        (104.1, None, 114.1, 97.95, 114.1, "invalid"),
        (104.1, 97.95, None, 97.95, 114.1, "invalid"),
        (104.1, float("nan"), 114.1, 97.95, 114.1, "invalid"),
        (104.1, 97.95, 114.1, 97.95, None, "invalid"),
        (104.1, 98.0, 114.1, 97.95, 114.1, "invalid"),
        (100.0, 20.0, 250.0, 20.0, 250.0, "normalization_required"),
    ],
)
def test_materialized_vwap_completed_bar_invalidation_stays_absolute(
    side, entry, stop, target, proof_stop, proof_target, error
) -> None:
    runner = object.__new__(StrategyRunner)
    runner._logger = logging.getLogger("materialize-test")
    signal = Signal(
        action="BUY",
        symbol=f"NFO:NIFTY2662324050{side}",
        quantity=65,
        confidence=1.0,
        reason="vwap_reclaim",
        stop_loss=stop,
        take_profit=target,
        metadata={
            "strategy": "VWAPPro",
            "bracket_anchor_mode": "absolute_level",
            "vwap_structural_invalidation": True,
            "setup_invalidation_premium": proof_stop,
            "setup_target_premium": proof_target,
            "premium_stop_distance": 5.0,
            "premium_target_rr": 2.0,
            "invalidation_level_domain": "option_premium",
        },
    )
    prepared = apply_premium_risk_contract(signal, entry)
    assert prepared is signal or (
        prepared.stop_loss == signal.stop_loss
        and prepared.take_profit == signal.take_profit
    )
    if error is not None:
        with pytest.raises(ValueError, match=f"vwap_absolute_bracket_{error}"):
            runner._materialize_option_trade_plan(
                prepared, execution_price=entry, atr=5.0, entry_side="BUY"
            )
        return
    out = runner._materialize_option_trade_plan(
        prepared, execution_price=entry, atr=5.0, entry_side="BUY"
    )
    assert out.stop_loss == stop
    assert out.take_profit == target
    assert out.metadata["premium_geometry_validated"] is True
    assert out.metadata["premium_risk_contract_applied"] is True
    assert out.metadata["bracket_anchor_mode"] == "absolute_level"


async def test_submit_reanchors_instead_of_rejecting(monkeypatch: Any) -> None:
    """End-to-end: ordinary quote drift is re-anchored, not rejected."""
    from nifty_scalper_bot.execution.order_manager import OrderPreflightResult
    from nifty_scalper_bot.execution.position_manager import PositionManager
    from nifty_scalper_bot.utils.rate_limiter import RateLimiter

    class _Broker:
        def place_order(self, **k: Any) -> dict[str, Any]:
            return {"order_id": "ORD-1", "status": "success"}

    mgr = OrderManager(_Broker(), PositionManager(), RateLimiter())

    captured: dict[str, Any] = {}

    def _fake_managed(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return types.SimpleNamespace(
            accepted=True,
            order_id="ORD-1",
            reason="accepted",
            details={},
            broker_attempted=True,
        )

    monkeypatch.setattr(mgr, "is_kill_switch_active", lambda: False)
    monkeypatch.setattr(
        mgr,
        "_validate_trade_plan",
        lambda plan: OrderPreflightResult(True, "ok", {}),
    )
    monkeypatch.setattr(mgr, "_protected_limit_price", lambda plan: 119.00)
    monkeypatch.setattr(mgr, "place_managed_order_result", _fake_managed)
    # Entry margin gate needs a resolvable lot size and a trusted balance;
    # a runner-built plan always carries resolved_lot_size in production.
    monkeypatch.setattr(mgr, "_lot_size_for_symbol", lambda symbol: 65)
    monkeypatch.setattr(
        mgr, "_resolve_available_margin", lambda **kw: (1_000_000.0, "mdm")
    )
    # Stub the sizing engine (an external collaborator of the method under
    # test) so this re-anchoring test stays deterministic and does not depend
    # on wall-clock trading-session windows.
    monkeypatch.setattr(
        mgr,
        "_margin_engine",
        types.SimpleNamespace(
            plan=lambda inputs: types.SimpleNamespace(
                ok=True, quantity=65, reason=None, est_required=7735.0
            )
        ),
    )

    plan = _plan("BUY", entry=112.70, sl=108.56, tp=116.93)
    result = mgr.submit_trade_plan_result(plan)

    assert result.reason != "protected_price_invalidates_bracket"
    assert result.accepted
    # Re-anchored levels were what got submitted.
    assert captured["entry_price"] == 119.00
    assert captured["stop_loss"] < 119.00 < captured["take_profit"]
