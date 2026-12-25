"""Separate session VWAP bias from EMA9/21 structure without a live policy change."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import pytest

from nifty_scalper_bot.core.strategy_context_fast_path import (
    CONTEXT_REQUIRED_INDICATORS,
)
from nifty_scalper_bot.core.strategy_manager import (
    Signal,
    StrategyEvidence,
    StrategyManager,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_CE = "NFO:NIFTY2670724050CE"


def _manager() -> StrategyManager:
    manager = object.__new__(StrategyManager)
    manager._latest_context_snapshots = {}
    manager._last_no_signal_decision_by_symbol = {}
    return manager


def _afternoon_reversal_inputs() -> dict[str, float]:
    """EMA9/21 and location have reversed; cumulative session VWAP slope lags."""
    return {
        "close": 99.0,
        "ltp": 99.0,
        "vwap": 100.0,
        "ema_fast": 99.0,
        "ema_slow": 100.0,
        "ema_50": 100.0,
        "previous_close": 100.5,
        "day_open": 101.0,
        "vwap_slope": 0.25,
        "atr": 2.0,
    }


def _aligned_bearish_inputs() -> dict[str, float]:
    payload = _afternoon_reversal_inputs()
    payload["vwap_slope"] = -0.25
    return payload


def _enable_isolated_horizon_research(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE_SIMULATION")
    monkeypatch.setenv("REPLAY_ISOLATED_PROCESS", "true")
    monkeypatch.setenv("BROKER_SIMULATION", "true")
    for key in (
        "ALLOW_REAL_BROKER",
        "ALLOW_NETWORK",
        "ENABLE_LIVE",
        "ENABLE_LIVE_TRADING",
        "ORDERS__ENABLE_LIVE",
        "PAPER__ENABLED",
        "PAPER_MODE",
        "SHADOW_MODE",
    ):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("STRATEGY_RESEARCH_HORIZON_DISAGREEMENT", "true")


def test_ema_slope_has_no_live_producer_or_required_consumer() -> None:
    producers: list[str] = []
    for path in _SRC_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in {
                "get_ema_slope",
                "ema_slope",
            }:
                producers.append(f"{path}:{node.lineno}")
            if isinstance(node, ast.Constant) and node.value == "ema_slope":
                producers.append(f"{path}:{node.lineno}:literal")
    assert producers == []
    assert "ema_slope" not in CONTEXT_REQUIRED_INDICATORS
    required = StrategyManager._strategy_required_indicator_union(
        type(
            "M",
            (),
            {"_required_indicators": set(), "_strategy_required_indicators": {}},
        )()
    )
    assert "ema_slope" not in required


def test_injected_ema_slope_cannot_manufacture_or_conflict_direction() -> None:
    manager = _manager()
    baseline, _, baseline_reasons = manager._derive_context_direction(
        _aligned_bearish_inputs(),
        role="futures_context",
    )
    injected, _, injected_reasons = manager._derive_context_direction(
        {**_aligned_bearish_inputs(), "ema_slope": 0.4},
        role="futures_context",
    )
    assert baseline == injected == "PE"
    assert "ema_slope_positive" not in injected_reasons
    assert "ema_slope_negative" not in injected_reasons
    assert "trend_structure_conflict" not in baseline_reasons
    assert "trend_structure_conflict" not in injected_reasons


def test_afternoon_reversal_records_reliable_horizon_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    manager = _manager()
    manager._update_context_snapshot(
        symbol="NFO:NIFTY26DECFUT",
        indicators=_afternoon_reversal_inputs(),
        role="futures_context",
    )
    snapshot = manager._latest_context_snapshots["futures_context"]
    assert snapshot["session_bias"] == "CE"
    assert snapshot["current_structure"] == "PE"
    assert snapshot["horizon_disagreement"] is True
    assert snapshot["horizon_data_reliable"] is True
    reasons = snapshot["direction_context_reasons"]
    assert "horizon_disagreement" in reasons
    assert "trend_structure_conflict" not in reasons
    assert "direction_requires_location_and_trend" not in reasons
    # Default LIVE admission stays fail-closed until explicitly authorized.
    assert snapshot["direction_bias"] is None
    assert snapshot.get("underlying_direction_state") != "TRANSITION"
    assert "TRANSITION" not in reasons


def test_live_research_flag_cannot_authorize_horizon_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("STRATEGY_RESEARCH_HORIZON_DISAGREEMENT", "true")
    manager = _manager()
    direction, confidence, reasons = manager._derive_context_direction(
        _afternoon_reversal_inputs(),
        role="spot_context",
    )
    assert direction is None
    assert confidence == 0.0
    assert "horizon_disagreement" in reasons
    assert "horizon_disagreement_research_candidate" not in reasons


def test_research_candidate_can_evaluate_reliable_horizon_disagreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_isolated_horizon_research(monkeypatch)
    manager = _manager()
    direction, confidence, reasons = manager._derive_context_direction(
        _afternoon_reversal_inputs(),
        role="futures_context",
    )
    assert direction == "PE"
    assert confidence >= 0.80
    assert "horizon_disagreement" in reasons
    assert "horizon_disagreement_research_candidate" in reasons
    assert "current_structure_pe" in reasons
    assert "session_bias_ce" in reasons


def test_missing_ema_structure_does_not_become_a_new_hard_blocker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_isolated_horizon_research(monkeypatch)
    manager = _manager()
    direction, confidence, reasons = manager._derive_context_direction(
        {
            "close": 99.0,
            "vwap": 100.0,
            "ema_50": 100.0,
            "vwap_slope": -0.25,
            "atr": 2.0,
        },
        role="futures_context",
    )
    assert direction == "PE"
    assert confidence >= 0.80
    assert "current_structure_unavailable" in reasons
    assert "session_bias_trend_fallback" in reasons
    assert "horizon_disagreement" not in reasons

    blocked, blocked_confidence, blocked_reasons = manager._derive_context_direction(
        {
            "close": 99.0,
            "vwap": 100.0,
            "ema_50": 100.0,
            "atr": 2.0,
        },
        role="futures_context",
    )
    assert blocked is None
    assert blocked_confidence == 0.0
    assert "direction_requires_location_and_trend" in blocked_reasons


def test_nonfinite_session_slope_is_unreliable_not_horizon_disagreement() -> None:
    manager = _manager()
    direction, confidence, reasons = manager._derive_context_direction(
        {**_aligned_bearish_inputs(), "vwap_slope": float("nan")},
        role="futures_context",
    )
    assert direction == "PE"
    assert confidence >= 0.80
    assert "horizon_disagreement" not in reasons
    assert "session_bias_unreliable" in reasons


def test_aligned_session_bias_and_ema_structure_still_authorize_direction() -> None:
    manager = _manager()
    direction, confidence, reasons = manager._derive_context_direction(
        _aligned_bearish_inputs(),
        role="futures_context",
    )
    assert direction == "PE"
    assert confidence >= 0.80
    assert "horizon_disagreement" not in reasons
    assert "session_bias_pe" in reasons
    assert "current_structure_pe" in reasons


def test_fresh_opposing_order_flow_still_vetoes_horizon_research_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_isolated_horizon_research(monkeypatch)
    manager = _manager()
    trigger = Signal(
        action="BUY",
        symbol=_CE,
        quantity=65,
        confidence=1.0,
        reason="VWAPPro",
        stop_loss=100.0,
        take_profit=130.0,
        metadata={
            "strategy": "VWAPPro",
            "strategy_name": "VWAPPro",
            "role": "trigger",
            "side": "CE",
            "trade_side": "CE",
            "contract_side": "CE",
            "setup_pass": True,
            "trigger_conditions_met": True,
            "is_selected_option": True,
            "quote_depth_valid": True,
            "tradable_quote": True,
            "spread_pct": 0.2,
            "required_data_present": True,
            "stale_data_used": False,
        },
    )
    trigger_evidence = StrategyEvidence(
        strategy="VWAPPro",
        side="CE",
        reasons=["fixture"],
        metadata=dict(trigger.metadata),
    )
    adverse_metadata = {
        **trigger.metadata,
        "strategy": "OrderFlow",
        "strategy_name": "OrderFlow",
        "role": "context",
        "setup_pass": True,
        "trigger_conditions_met": False,
        "trigger_block_reason": "context_only_role",
        "context_quality_eligible": True,
        "effective_context_alignment": False,
        "effective_context_conflict": True,
        "vote_timestamp": time.time(),
    }
    adverse_signal = Signal(
        action="BUY",
        symbol=_CE,
        quantity=65,
        confidence=1.0,
        reason="OrderFlow",
        stop_loss=100.0,
        take_profit=130.0,
        metadata=adverse_metadata,
    )
    adverse = StrategyEvidence(
        strategy="OrderFlow",
        side="CE",
        reasons=["opposing"],
        metadata=adverse_metadata,
    )
    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(trigger, trigger_evidence), (adverse_signal, adverse)],
        indicators={
            "direction_bias": "CE",
            "underlying_direction_bias": "CE",
            "underlying_direction_state": "CONFIRMED_BULL",
            "context_fresh": True,
            "context_age_seconds": 0.1,
            "direction_context_source": "spot_futures_agree",
            "horizon_disagreement": True,
            "session_bias": "PE",
            "current_structure": "CE",
            "selected_ce": _CE,
            "is_selected_option": True,
            "quote_depth_valid": True,
            "tradable_quote": True,
            "spread_pct": 0.2,
            "stale_data_used": False,
        },
    )
    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "fresh_opposing_context"
