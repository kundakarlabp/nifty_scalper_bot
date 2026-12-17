from __future__ import annotations

from types import SimpleNamespace

import pytest

from nifty_scalper_bot.execution.runtime_order_manager import _cost_adjust_entry_target
from nifty_scalper_bot.risk.net_rr_gate import (
    evaluate_final_net_rr,
    minimum_target_for_net_rr,
)
from nifty_scalper_bot.strategies.premium_risk_geometry import (
    apply_cost_aware_risk_floor,
)
from nifty_scalper_bot.strategies.signal_generator import Signal


SYMBOL = "NFO:NIFTY2681824200CE"
LIVE_SYMBOL = "NFO:NIFTY2691523400PE"


def _signal(*, target: float, entry: float = 29.45, stop: float = 26.21):
    return SimpleNamespace(
        symbol=SYMBOL,
        action="BUY",
        quantity=65,
        entry_price=entry,
        stop_loss=stop,
        take_profit=target,
        metadata={"bid": 29.40, "ask": 29.50},
    )


def _live_tight_stop_signal() -> SimpleNamespace:
    return SimpleNamespace(
        symbol=LIVE_SYMBOL,
        action="BUY",
        quantity=65,
        entry_price=80.10,
        stop_loss=77.47,
        take_profit=85.35,
        metadata={"bid": 80.00, "ask": 80.20},
    )


def test_minimum_target_repairs_20260818_cost_eroded_two_r_case(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.35")
    signal = _signal(target=35.94)

    before = evaluate_final_net_rr(signal)
    target = minimum_target_for_net_rr(signal)

    assert before is not None and before.allowed is False
    assert before.net_rr == pytest.approx(1.3515, rel=1e-3)
    assert target is not None
    assert target > signal.take_profit
    # The target must remain a modest bounded uplift, not an arbitrary expansion.
    risk_points = signal.entry_price - signal.stop_loss
    assert (target - signal.entry_price) / risk_points <= 2.35

    repaired = _signal(target=target)
    after = evaluate_final_net_rr(repaired)
    assert after is not None and after.allowed is True
    assert after.net_rr >= 1.5


def test_minimum_target_fails_closed_when_required_uplift_exceeds_cap(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.05")
    signal = _signal(target=35.94)

    assert minimum_target_for_net_rr(signal) is None


def test_20260910_tight_stop_live_case_repairs_without_increasing_risk(monkeypatch) -> None:
    """Live VWAPPro geometry needs >0.35R cost repair but must keep its stop."""
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.delenv("MAX_NET_RR_TARGET_UPLIFT_R", raising=False)
    monkeypatch.delenv("MAX_NET_RR_TARGET_UPLIFT_PCT", raising=False)
    signal = _live_tight_stop_signal()

    before = evaluate_final_net_rr(signal)
    repaired_target = minimum_target_for_net_rr(signal)

    assert before is not None and before.allowed is False
    assert before.net_rr < 1.5
    assert repaired_target is not None
    assert repaired_target > signal.take_profit
    risk_points = signal.entry_price - signal.stop_loss
    assert (repaired_target - signal.take_profit) / risk_points <= 0.75 + 1e-9
    assert repaired_target - signal.take_profit <= signal.entry_price * 0.025 + 1e-9

    repaired = SimpleNamespace(
        **{
            **signal.__dict__,
            "take_profit": repaired_target,
        }
    )
    after = evaluate_final_net_rr(repaired)
    assert after is not None and after.allowed is True
    assert after.net_rr >= 1.5
    assert repaired.stop_loss == signal.stop_loss


def test_20260910_tight_stop_case_remains_blocked_under_legacy_035r_cap(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.35")
    monkeypatch.delenv("MAX_NET_RR_TARGET_UPLIFT_PCT", raising=False)

    assert minimum_target_for_net_rr(_live_tight_stop_signal()) is None


def test_target_repair_fails_closed_when_premium_percent_cap_is_too_small(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.75")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_PCT", "0.5")

    assert minimum_target_for_net_rr(_live_tight_stop_signal()) is None


def test_runtime_adjusts_only_distance_anchored_entry_and_preserves_risk(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "0.35")
    manager = SimpleNamespace(
        _get_latest_quote_safe=lambda _symbol: {"bid": 29.40, "ask": 29.50},
        _extract_quote_diagnostics=lambda quote: quote,
        _logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )
    kwargs = {
        "symbol": SYMBOL,
        "side": "BUY",
        "quantity": 65,
        "price": 29.45,
        "stop_loss": 26.21,
        "take_profit": 35.94,
        "check_risk": True,
        "intent": "ENTRY",
        "trade_provenance": {
            "bracket_anchor_mode": "distance",
            "initial_reward_risk": 2.0,
        },
    }

    adjusted = _cost_adjust_entry_target(manager, kwargs)

    assert adjusted is not kwargs
    assert adjusted["price"] == kwargs["price"]
    assert adjusted["stop_loss"] == kwargs["stop_loss"]
    assert adjusted["quantity"] == kwargs["quantity"]
    assert adjusted["take_profit"] > kwargs["take_profit"]
    assert adjusted["trade_provenance"]["net_rr_target_adjusted"] is True
    assert adjusted["trade_provenance"]["original_take_profit"] == kwargs["take_profit"]


def test_runtime_never_moves_absolute_strategy_target(monkeypatch) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    manager = SimpleNamespace(
        _get_latest_quote_safe=lambda _symbol: {"bid": 29.40, "ask": 29.50},
        _extract_quote_diagnostics=lambda quote: quote,
        _logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )
    kwargs = {
        "symbol": SYMBOL,
        "side": "BUY",
        "quantity": 65,
        "price": 29.45,
        "stop_loss": 26.21,
        "take_profit": 35.94,
        "check_risk": True,
        "intent": "ENTRY",
        "trade_provenance": {"bracket_anchor_mode": "absolute_level"},
    }

    adjusted = _cost_adjust_entry_target(manager, kwargs)

    assert adjusted == kwargs


def test_target_repair_uses_same_executable_ask_spread_model_as_final_gate(
    monkeypatch,
) -> None:
    """The repaired target must be minimal under the authoritative net-R gate."""
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", "2.0")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_PCT", "25")
    signal = SimpleNamespace(
        symbol=SYMBOL,
        action="BUY",
        quantity=65,
        entry_price=80.20,
        stop_loss=76.20,
        take_profit=86.20,
        metadata={"bid": 79.70, "ask": 80.20},
    )

    repaired_target = minimum_target_for_net_rr(signal)
    assert repaired_target is not None
    assert repaired_target > signal.take_profit

    repaired = SimpleNamespace(**{**signal.__dict__, "take_profit": repaired_target})
    final = evaluate_final_net_rr(repaired)
    assert final is not None and final.allowed

    previous_tick = SimpleNamespace(
        **{**signal.__dict__, "take_profit": round(repaired_target - 0.05, 2)}
    )
    previous = evaluate_final_net_rr(previous_tick)
    assert previous is not None and not previous.allowed


@pytest.mark.parametrize(
    ("risk_cap", "pct_cap", "bid", "can_repair"),
    [
        ("0.60", "2.5", 79.95, True),
        ("0.60", "2.5", 79.70, False),
        ("0.75", "1.8", 79.70, False),
    ],
)
def test_runtime_uses_only_remaining_original_target_allowance(
    monkeypatch, risk_cap, pct_cap, bid, can_repair
) -> None:
    monkeypatch.setenv("MIN_NET_REWARD_RISK", "1.5")
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_R", risk_cap)
    monkeypatch.setenv("MAX_NET_RR_TARGET_UPLIFT_PCT", pct_cap)
    initial = Signal(
        symbol=LIVE_SYMBOL,
        action="BUY",
        quantity=1,
        confidence=0.85,
        reason="setup",
        stop_loss=77.47,
        take_profit=85.35,
        metadata={
            "entry_price": 80.10,
            "bid": 79.90,
            "ask": 80.10,
            "bracket_anchor_mode": "distance",
        },
    )
    repaired = apply_cost_aware_risk_floor(
        initial, entry_price=80.10, quantity=65, half_spread=0.10
    )
    assert repaired.metadata["premium_cost_target_adjusted"] is True
    assert repaired.take_profit > initial.take_profit
    # A repeated runner invocation cannot consume another repair allowance.
    assert (
        apply_cost_aware_risk_floor(
            repaired, entry_price=80.10, quantity=65, half_spread=0.30
        )
        is repaired
    )

    # Match the order manager's protected price and translated distance bracket.
    entry = 80.35
    delta = entry - 80.10
    stop = round(initial.stop_loss + delta, 2)
    target = round(repaired.take_profit + delta, 2)
    provenance = {
        **repaired.metadata,
        "entry_arrival_price": 80.10,
    }
    quote = {"bid": bid, "ask": 80.30}
    manager = SimpleNamespace(
        _get_latest_quote_safe=lambda _symbol: quote,
        _extract_quote_diagnostics=lambda snapshot: snapshot,
    )
    kwargs = {
        "symbol": LIVE_SYMBOL,
        "side": "BUY",
        "quantity": 65,
        "price": entry,
        "stop_loss": stop,
        "take_profit": target,
        "check_risk": True,
        "intent": "ENTRY",
        "trade_provenance": provenance,
    }
    original_at_entry = initial.take_profit + delta
    cap = original_at_entry + min(
        (80.10 - initial.stop_loss) * float(risk_cap),
        80.10 * float(pct_cap) / 100,
    )
    fresh_signal = SimpleNamespace(
        symbol=LIVE_SYMBOL,
        action="BUY",
        quantity=65,
        entry_price=entry,
        stop_loss=stop,
        take_profit=target,
        metadata=quote,
    )
    assert not evaluate_final_net_rr(fresh_signal).allowed
    # Before the correction the second stage would grant a fresh full cap.
    unconstrained = minimum_target_for_net_rr(fresh_signal)
    assert unconstrained is not None and unconstrained > target
    adjusted = _cost_adjust_entry_target(manager, kwargs)
    if can_repair:
        assert adjusted["take_profit"] > target
        assert adjusted["take_profit"] <= cap + 1e-9
        assert adjusted["stop_loss"] == stop
        assert adjusted["quantity"] == 65
        assert adjusted["price"] == entry
        assert adjusted["trade_provenance"]["original_take_profit"] == pytest.approx(
            original_at_entry
        )
        assert adjusted["trade_provenance"]["net_rr_target_adjustment_r"] == (
            pytest.approx(
                (adjusted["take_profit"] - original_at_entry) / (entry - stop)
            )
        )
        final = SimpleNamespace(
            **{**fresh_signal.__dict__, "take_profit": adjusted["take_profit"]}
        )
        assert evaluate_final_net_rr(final).allowed
        assert _cost_adjust_entry_target(manager, adjusted) is adjusted
    else:
        assert unconstrained > cap
        assert adjusted is kwargs
        assert not evaluate_final_net_rr(fresh_signal).allowed


@pytest.mark.parametrize(
    "missing_or_bad",
    [
        {"entry_arrival_price": None},
        {"premium_cost_floor_original_distance": None},
        {"premium_cost_floor_original_target": float("nan")},
        {"premium_cost_adjusted_target": 86.0},
    ],
)
def test_runtime_cannot_replenish_uplift_with_unverified_origin(missing_or_bad):
    kwargs = {
        "symbol": LIVE_SYMBOL,
        "side": "BUY",
        "quantity": 65,
        "price": 80.35,
        "stop_loss": 77.72,
        "take_profit": 86.85,
        "trade_provenance": {
            "bracket_anchor_mode": "distance",
            "premium_cost_target_adjusted": True,
            "entry_arrival_price": 80.10,
            "premium_cost_floor_original_distance": 2.63,
            "premium_cost_floor_original_target": 85.35,
            "premium_cost_adjusted_target": 86.60,
            **missing_or_bad,
        },
    }
    assert _cost_adjust_entry_target(SimpleNamespace(), kwargs) is kwargs
