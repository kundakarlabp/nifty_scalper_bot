from __future__ import annotations

import time

import pytest

from nifty_scalper_bot.config.strategy_taxonomy import canonical_signal_family
from nifty_scalper_bot.core.strategy_manager import (
    Signal,
    StrategyEvidence,
    StrategyManager,
)

_CE = "NFO:NIFTY2670724050CE"
_PE = "NFO:NIFTY2670724050PE"


def _signal_evidence(
    strategy: str,
    *,
    symbol: str = _CE,
    side: str = "CE",
    role: str = "trigger",
    aligned_context: bool = True,
    conflict: bool | None = None,
    quality_eligible: bool = True,
    vote_age_seconds: float = 0.0,
    block_reason: str | None = None,
    primary_proof: bool = True,
) -> tuple[Signal, StrategyEvidence]:
    signal = Signal(
        action="BUY",
        symbol=symbol,
        quantity=65,
        confidence=1.0,
        reason=strategy,
        stop_loss=100.0,
        take_profit=130.0,
        metadata={
            "strategy": strategy,
            "strategy_name": strategy,
            "role": role,
            "side": side,
            "trade_side": side,
            "contract_side": side,
            "setup_pass": role == "trigger",
            "trigger_conditions_met": role == "trigger",
            "is_selected_option": True,
            "quote_depth_valid": True,
            "tradable_quote": True,
            "spread_pct": 0.2,
            "required_data_present": True,
            "stale_data_used": False,
        },
    )
    if strategy == "VWAPPro" and primary_proof:
        signal = signal.with_metadata(
            vwap_continuation_proof="retest_rebreak",
            vwap_entry_reference_source="verified_ask",
            vwap_signal_bar_evidence={"timestamp": "2026-07-07T10:00:00+05:30"},
        )
    metadata = dict(signal.metadata)
    if role == "context":
        opposing = (not aligned_context) if conflict is None else conflict
        metadata.update(
            {
                "setup_pass": True,
                "trigger_conditions_met": False,
                "trigger_block_reason": "context_only_role",
                "context_quality_eligible": quality_eligible,
                "effective_context_alignment": aligned_context,
                "effective_context_conflict": opposing,
                "vote_timestamp": time.time() - vote_age_seconds,
                "context_alignment_block_reason": block_reason,
            }
        )
    evidence = StrategyEvidence(
        strategy=strategy,
        side=side,
        reasons=["fixture"],
        metadata=metadata,
    )
    return signal, evidence


def _trend_indicators(direction: str = "CE") -> dict[str, object]:
    return {
        "direction_bias": direction,
        "underlying_direction_bias": direction,
        "underlying_direction_state": (
            "CONFIRMED_BULL" if direction == "CE" else "CONFIRMED_BEAR"
        ),
        "context_fresh": True,
        "context_age_seconds": 0.1,
        "direction_context_source": "spot_futures_agree",
        "selected_ce": _CE,
        "selected_pe": _PE,
        "is_selected_option": True,
        "quote_depth_valid": True,
        "tradable_quote": True,
        "spread_pct": 0.2,
        "stale_data_used": False,
        "regime": "TREND",
        "regime_stable": "TREND",
        "regime_raw": "TREND",
    }


def _manager() -> StrategyManager:
    manager = StrategyManager.__new__(StrategyManager)
    manager._last_no_signal_decision_by_symbol = {}
    return manager


def test_reclaim_structure_taxonomy_keeps_vwap_and_smc_together() -> None:
    assert canonical_signal_family("VWAPPro") == "reclaim_structure"
    assert canonical_signal_family("SMC") == "reclaim_structure"
    assert canonical_signal_family("VWAPPro") == canonical_signal_family("SMC")


def test_trend_vwap_fresh_neutral_orderflow_is_not_blocked_by_redundant_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    neutral_flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        block_reason="no_independent_flow_confirmation",
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, neutral_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is not None
    assert result.metadata["is_approved"] is True
    assert result.metadata["strategy_name"] == "VWAPPro"
    assert result.metadata["signal_family"] == "reclaim_structure"
    assert result.metadata["requires_runner_execution_validation"] is True
    assert result.metadata["confirmation_contract"]["passed"] is True
    assert result.metadata["confirmation_contract"]["trigger_consensus"] is False


def test_trend_vwap_fresh_opposing_orderflow_still_hard_vetoes(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    opposing_flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=True,
        block_reason="adverse_microstructure",
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, opposing_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "fresh_opposing_context"
    assert decision.blocked_at == "context_contract"


def test_trend_vwap_missing_orderflow_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger],
        indicators=_trend_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_trend_vwap_stale_orderflow_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    stale_flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        vote_age_seconds=120.0,
        block_reason="no_independent_flow_confirmation",
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, stale_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_trend_vwap_unready_orderflow_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    unready_flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        quality_eligible=False,
        block_reason="context_quality_unready",
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, unready_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_trend_vwap_orderflow_holdoff_still_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro", symbol=_PE, side="PE")
    holdoff_flow = _signal_evidence(
        "OrderFlow",
        symbol=_PE,
        side="PE",
        role="context",
        aligned_context=False,
        conflict=False,
        block_reason="ofi_reversal_holdoff",
    )

    result = manager._combine_strategy_votes(
        symbol=_PE,
        signals=[trigger, holdoff_flow],
        indicators=_trend_indicators("PE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_PE]
    assert decision.reason == "independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_unconfirmed_smc_does_not_veto_trend_vwap_with_fresh_neutral_orderflow(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    vwap = _signal_evidence("VWAPPro")
    smc = _signal_evidence("SMC")
    neutral_flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        block_reason="no_independent_flow_confirmation",
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[vwap, smc, neutral_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is not None
    assert result.metadata["strategy_name"] == "VWAPPro"
    assert result.metadata["signal_family"] == "reclaim_structure"
    assert result.metadata["excluded_unconfirmed_triggers"] == ["SMC"]


def test_smc_neutral_orderflow_still_requires_independent_confirmation(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("SMC")
    aligned_flow = _signal_evidence("OrderFlow", role="context")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, aligned_flow],
        indicators=_trend_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "smc_independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


@pytest.mark.parametrize(
    "block_reason",
    [
        None,
        "unknown_new_reason",
        "ofi_3s_not_aligned",
        "depth_persistence_unconfirmed",
        "underlying_direction_mismatch",
        "adverse_microstructure",
    ],
)
def test_trend_vwap_neutral_exception_needs_positive_neutral_evidence(
    monkeypatch,
    block_reason,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    flow = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        block_reason=block_reason,
    )
    assert (
        manager._combine_strategy_votes(
            symbol=_CE, signals=[trigger, flow], indicators=_trend_indicators("CE")
        )
        is None
    )


def test_unproven_vwap_thesis_cannot_use_neutral_exception(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro", primary_proof=False)
    neutral = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
        conflict=False,
        block_reason="no_independent_flow_confirmation",
    )
    assert (
        manager._combine_strategy_votes(
            symbol=_CE, signals=[trigger, neutral], indicators=_trend_indicators("CE")
        )
        is None
    )
