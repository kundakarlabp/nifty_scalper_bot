from __future__ import annotations

import time
from dataclasses import replace

import pytest

from nifty_scalper_bot.core.strategy_manager import (
    Signal,
    StrategyEvidence,
    StrategyManager,
    _context_snapshot_fresh,
)
from nifty_scalper_bot.data.market_data_manager import MarketDataManager

_CE = "NFO:NIFTY2670724050CE"
_PE = "NFO:NIFTY2670724050PE"


def _signal_evidence(
    strategy: str,
    *,
    symbol: str = _CE,
    side: str = "CE",
    role: str = "trigger",
    aligned_context: bool = True,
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
    metadata = dict(signal.metadata)
    if role == "context":
        metadata.update(
            {
                "setup_pass": True,
                "trigger_conditions_met": False,
                "trigger_block_reason": "context_only_role",
                "context_quality_eligible": True,
                "effective_context_alignment": aligned_context,
                "effective_context_conflict": not aligned_context,
                "vote_timestamp": time.time(),
            }
        )
    evidence = StrategyEvidence(
        strategy=strategy,
        side=side,
        reasons=["fixture"],
        metadata=metadata,
    )
    return signal, evidence


def _live_indicators(
    direction: str = "CE", *, transition: bool = False
) -> dict[str, object]:
    return {
        "direction_bias": direction,
        "underlying_direction_bias": direction,
        "underlying_direction_state": (
            "TRANSITION"
            if transition
            else ("CONFIRMED_BULL" if direction == "CE" else "CONFIRMED_BEAR")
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
    }


def _manager() -> StrategyManager:
    manager = StrategyManager.__new__(StrategyManager)
    manager._last_no_signal_decision_by_symbol = {}
    return manager


def test_only_verified_range_reversal_may_use_neutral_context(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    monkeypatch.setenv("ENABLE_RANGE_VWAP_LIVE", "true")
    monkeypatch.setenv("PAPER__ENABLED", "false")
    monkeypatch.setenv("PAPER_MODE", "false")
    monkeypatch.setenv("SHADOW_MODE", "false")
    signal, evidence = _signal_evidence("RangeVWAPReclaim")
    proof = {
        "range_option_flow_verified": True,
        "range_structure": {
            "qualified": True,
            "side": "CE",
            "reversal_direction_source": "two_completed_futures_candles",
        },
        "option_cost_risk": {
            "qualified": True,
            "model_only": True,
            "worst_stop_loss_including_costs": 700.0,
            "net_reward_risk": 1.6,
        },
    }
    signal.metadata.update(proof)
    evidence.metadata.update(proof)
    neutral = {
        **_live_indicators(),
        "direction_bias": None,
        "underlying_direction_bias": None,
        "underlying_direction_state": "NEUTRAL",
        "regime": "RANGE",
        "range_neutral_context_verified": True,
        "direction_context_source": "spot_futures_neutral",
    }
    manager = _manager()
    approved = manager._combine_strategy_votes(
        symbol=_CE, signals=[(signal, evidence)], indicators=neutral
    )
    assert approved is not None
    assert approved.metadata["direction_contract"]["underlying_state"] == "NEUTRAL"
    assert approved.metadata["direction_contract"]["reversal_exemption"] is True
    assert (
        approved.metadata["direction_contract"]["range_neutral_context_verified"]
        is True
    )
    assert approved.metadata["direction_contract"]["underlying_direction"] == ""

    # An explicitly verified futures-led range reversal may also oppose
    # confirmed older trend direction; a normal trigger never inherits it.
    countertrend = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(signal, evidence)],
        indicators={**_live_indicators("PE"), "regime": "RANGE"},
    )
    assert countertrend is not None
    assert countertrend.metadata["direction_contract"]["reversal_exemption"] is True
    assert (
        countertrend.metadata["direction_contract"]["range_neutral_context_verified"]
        is False
    )

    # A supplementary trigger must neither veto the verified reversal nor
    # inherit its exception. Test both orderings and both direction paths.
    for other in ("ORBPro", "SMC"):
        supplementary = _signal_evidence(other)
        for votes in (
            [(signal, evidence), supplementary],
            [supplementary, (signal, evidence)],
        ):
            for context in (neutral, {**_live_indicators("PE"), "regime": "RANGE"}):
                approved = manager._combine_strategy_votes(
                    symbol=_CE, signals=votes, indicators=context
                )
                assert approved is not None
                assert approved.metadata["strategy_name"] == "RangeVWAPReclaim"
                assert approved.metadata["direction_contract"]["reversal_exemption"]
                assert approved.metadata["excluded_unconfirmed_triggers"] == [other]
                assert [
                    item["strategy"]
                    for item in approved.metadata["qualified_trigger_candidates"]
                ] == ["RangeVWAPReclaim"]

    signal.metadata["range_option_flow_verified"] = False
    evidence.metadata["range_option_flow_verified"] = False
    unverified = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(signal, evidence)],
        indicators={**_live_indicators("PE"), "regime": "RANGE"},
    )
    assert unverified is None
    assert (
        manager._combine_strategy_votes(
            symbol=_CE,
            signals=[(signal, evidence), _signal_evidence("ORBPro")],
            indicators={**_live_indicators("PE"), "regime": "RANGE"},
        )
        is None
    )
    signal.metadata["range_option_flow_verified"] = True
    evidence.metadata["range_option_flow_verified"] = True

    for changed in (
        {"range_neutral_context_verified": False},
        {"regime": "TREND"},
        {"underlying_direction_state": "TRANSITION"},
    ):
        rejected = manager._combine_strategy_votes(
            symbol=_CE, signals=[(signal, evidence)], indicators={**neutral, **changed}
        )
        assert rejected is None
        assert (
            manager._combine_strategy_votes(
                symbol=_CE,
                signals=[(signal, evidence), _signal_evidence("ORBPro")],
                indicators={**neutral, **changed},
            )
            is None
        )

    # Real opposing context still vetoes the otherwise valid range reversal.
    assert (
        manager._combine_strategy_votes(
            symbol=_CE,
            signals=[
                (signal, evidence),
                _signal_evidence("ORBPro"),
                _signal_evidence("OrderFlow", role="context", aligned_context=False),
            ],
            indicators=neutral,
        )
        is None
    )

    ordinary = _signal_evidence("VWAPPro")
    assert (
        manager._combine_strategy_votes(
            symbol=_CE, signals=[ordinary], indicators=neutral
        )
        is None
    )


def test_countertrend_pe_is_blocked_during_confirmed_bull(monkeypatch) -> None:
    """Regression for the 2026-10-05 losing PE-in-uptrend failure mode."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    pe_trigger = _signal_evidence("VWAPPro", symbol=_PE, side="PE")

    result = manager._combine_strategy_votes(
        symbol=_PE,
        signals=[pe_trigger],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_PE]
    assert decision.reason == "countertrend_requires_structural_reversal_contract"
    assert decision.blocked_at == "direction_contract"


@pytest.mark.parametrize("bias", ["CE", None])
def test_direction_transition_blocks_new_entry(monkeypatch, bias) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    ce_trigger = _signal_evidence("VWAPPro")
    indicators = _live_indicators("CE", transition=True)
    indicators["direction_bias"] = bias
    indicators["underlying_direction_bias"] = bias

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[ce_trigger],
        indicators=indicators,
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "underlying_direction_transition"


@pytest.mark.parametrize(
    "reason", ["fresh_spot_futures_disagreement", "underlying_reversal_pending"]
)
def test_canonical_transition_attribution_requires_explicit_transition(reason) -> None:
    indicators = {
        "direction_transition": True,
        "direction_resolution_reason": reason,
    }
    assert StrategyManager._canonical_no_signal_root_cause(indicators) == (
        "context_direction_transition",
        "underlying_direction_transition",
    )
    indicators["direction_transition"] = False
    assert StrategyManager._canonical_no_signal_root_cause(indicators) is None


def test_single_trigger_requires_fresh_independent_context(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    context = _signal_evidence("OrderFlow", role="context")
    checked = []
    timestamped = manager._context_vote_is_timestamped

    def check_once(evidence):
        checked.append(evidence)
        return timestamped(evidence)

    monkeypatch.setattr(manager, "_context_vote_is_timestamped", check_once)
    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, context],
        indicators=_live_indicators("CE"),
    )

    assert checked == [context[1]]
    assert result is not None
    assert result.metadata["approval_path"] == "single_trigger_context_confirmed"
    assert result.metadata["direction_contract"]["passed"] is True
    assert result.metadata["setup_contract"]["passed"] is True
    assert result.metadata["confirmation_contract"]["passed"] is True
    assert result.metadata["context_confirmation_strategies"] == ["OrderFlow"]


def test_smc_proof_is_audited_without_admission_when_flag_disabled(monkeypatch) -> None:
    """Research observation cannot silently authorize a real SMC order."""
    from nifty_scalper_bot.core import strategy_manager as module

    observations = []

    class AlwaysProven:
        def observe(self, **kwargs):
            observations.append(kwargs)
            return True

    monkeypatch.setattr(module, "SustainedSMCFlow", AlwaysProven)
    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "false")
    manager = _manager()
    smc_signal, smc_evidence = _signal_evidence("SMC")
    smc_signal.metadata["setup_id"] = "smcv2:20261023:CE:one"
    smc_evidence.metadata["setup_id"] = smc_signal.metadata["setup_id"]
    context = _signal_evidence("OrderFlow", role="context")

    rejected = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), context],
        indicators=_live_indicators(),
    )
    assert rejected is None
    assert len(observations) == 1
    assert observations[0]["setup_id"] == "smcv2:20261023:CE:one"
    assert manager._last_no_signal_decision_by_symbol[_CE].reason == (
        "smc_independent_confirmation_missing"
    )

    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "true")
    approved = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), context],
        indicators=_live_indicators(),
    )
    assert approved is not None
    assert approved.metadata["approval_path"] == "smc_sustained_orderflow_confirmed"


def test_smc_is_not_confirmed_by_short_orderflow_context_alone(
    monkeypatch,
) -> None:
    """2026-10-14: transient one-second OFI must not authorize an SMC entry."""
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc = _signal_evidence("SMC")
    orderflow = _signal_evidence("OrderFlow", role="context")
    orderflow[1].metadata.update(
        {
            "context_alignment_source": "temporal_ofi",
            "ofi_ready": True,
            "ofi_update_count_1s": 2,
            "ofi_1s_normalized": 3.14,
        }
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[smc, orderflow],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "smc_independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_smc_confirmation_wait_tracks_one_nonterminal_setup_across_retries(
    monkeypatch,
) -> None:
    """Repeated manager vetoes must not multiply distinct SMC opportunities."""
    from nifty_scalper_bot.strategies import setup_lifecycle

    registry = setup_lifecycle.SetupLifecycleRegistry()
    monkeypatch.setattr(setup_lifecycle, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc_signal, smc_evidence = _signal_evidence("SMC")
    smc_signal.metadata["setup_id"] = "smcv2:futures:CE:2026-10-16T09:31"
    smc_evidence.metadata["setup_id"] = smc_signal.metadata["setup_id"]
    setup_lifecycle.transition_setup(
        setup_lifecycle.SetupStage.TRIGGER_QUALIFIED,
        strategy="SMC",
        setup_id=smc_signal.metadata["setup_id"],
        symbol=_CE,
        side="CE",
        reason="structural_setup_valid",
    )
    context = _signal_evidence("OrderFlow", role="context")

    for _ in range(3):
        result = manager._combine_strategy_votes(
            symbol=_CE,
            signals=[(smc_signal, smc_evidence), context],
            indicators=_live_indicators("CE"),
        )
        assert result is None

    snapshot = registry.snapshot()
    assert snapshot["tracked_count"] == 1
    assert snapshot["active_count"] == 1
    record = snapshot["active"][0]
    assert record["setup_id"] == smc_signal.metadata["setup_id"]
    assert record["stage"] == "TRIGGER_QUALIFIED"
    assert record["reason"] == "smc_independent_confirmation_missing"
    assert record["transitions"] == 1  # same stage, new reason is observation

    approved = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), _signal_evidence("ORBPro")],
        indicators=_live_indicators("CE"),
    )
    assert approved is not None
    snapshot = registry.snapshot()
    assert snapshot["tracked_count"] == 1
    assert snapshot["active"][0]["stage"] == "MANAGER_QUALIFIED"
    assert snapshot["active"][0]["transitions"] == 2  # actual new stage


def test_smc_capacity_retry_confirmation_wait_is_tracked_without_new_approval(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.strategies import setup_lifecycle

    registry = setup_lifecycle.SetupLifecycleRegistry()
    monkeypatch.setattr(setup_lifecycle, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc_signal, evidence = _signal_evidence("SMC")
    smc_signal.metadata["setup_id"] = "smcv2:futures:CE:2026-10-16T09:32"
    smc_signal.metadata["capacity_rejection_retry"] = True
    evidence.metadata.update(smc_signal.metadata)

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, evidence), _signal_evidence("OrderFlow", role="context")],
        indicators=_live_indicators("CE"),
    )
    assert result is None
    active = registry.snapshot()["active"]
    assert len(active) == 1
    assert active[0]["reason"] == "capacity_retry_independent_confirmation_missing"


def test_smc_confirmation_wait_never_invents_missing_setup_id(monkeypatch) -> None:
    from nifty_scalper_bot.strategies import setup_lifecycle

    registry = setup_lifecycle.SetupLifecycleRegistry()
    monkeypatch.setattr(setup_lifecycle, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[
            _signal_evidence("SMC"),
            _signal_evidence("OrderFlow", role="context"),
        ],
        indicators=_live_indicators("CE"),
    )
    assert result is None
    assert registry.snapshot()["tracked_count"] == 0


def test_smc_with_independent_trigger_still_approves_despite_short_orderflow(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc = _signal_evidence("SMC")
    orb = _signal_evidence("ORBPro")
    orderflow = _signal_evidence("OrderFlow", role="context")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[smc, orb, orderflow],
        indicators=_live_indicators("CE"),
    )

    assert result is not None
    assert result.metadata["approval_path"] == "aligned_trigger_consensus"
    assert result.metadata["confirmation_contract"]["trigger_consensus"] is True


def test_capacity_rejected_smc_retry_requires_trigger_consensus(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc_signal, smc_evidence = _signal_evidence("SMC")
    smc_signal.metadata["capacity_rejection_retry"] = True
    smc_evidence.metadata["capacity_rejection_retry"] = True
    context = _signal_evidence("OrderFlow", role="context")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), context],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "capacity_retry_independent_confirmation_missing"
    assert decision.blocked_at == "context_contract"


def test_capacity_rejected_smc_retry_allows_independent_trigger_consensus(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    smc_signal, smc_evidence = _signal_evidence("SMC")
    smc_signal.metadata["capacity_rejection_retry"] = True
    smc_evidence.metadata["capacity_rejection_retry"] = True
    orb = _signal_evidence("ORBPro")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), orb],
        indicators=_live_indicators("CE"),
    )

    assert result is not None
    assert result.metadata["approval_path"] == "aligned_trigger_consensus"
    assert result.metadata["confirmation_contract"]["trigger_consensus"] is True


def test_two_independent_same_side_triggers_can_confirm(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    vwap = _signal_evidence("VWAPPro")
    orb = _signal_evidence("ORBPro")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[vwap, orb],
        indicators=_live_indicators("CE"),
    )

    assert result is not None
    assert result.metadata["approval_path"] == "aligned_trigger_consensus"
    assert result.metadata["confirmation_contract"]["trigger_consensus"] is True
    assert result.metadata["confirming_trigger_strategies"] == ["ORBPro"]
    assert result.metadata["strategy_name"] == "VWAPPro"
    assert result.metadata["primary_selection_policy"] == "first_eligible_trigger"
    assert [
        vote["strategy"] for vote in result.metadata["qualified_trigger_candidates"]
    ] == ["VWAPPro", "ORBPro"]
    assert result.metadata["confidence_semantics"] == "binary_structural_admission"
    assert result.metadata["confidence_calibrated"] is False
    assert result.confidence == 1.0


def test_fresh_same_side_context_conflict_vetoes_trigger_consensus(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    vwap = _signal_evidence("VWAPPro")
    orb = _signal_evidence("ORBPro")
    adverse_context = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[vwap, orb, adverse_context],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "fresh_opposing_context"
    assert decision.blocked_at == "context_contract"


def test_adverse_orderflow_preserves_smc_trigger_stage_without_entry(
    monkeypatch,
) -> None:
    from nifty_scalper_bot.core import strategy_manager as module

    transitions = []

    def capture_transition(stage, **kwargs):
        transitions.append((stage, kwargs))

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setattr(module, "transition_setup", capture_transition)
    manager = _manager()
    smc_signal, smc_evidence = _signal_evidence("SMC")
    smc_signal.metadata["setup_id"] = "smcv2:test:adverse:one"
    smc_evidence.metadata["setup_id"] = smc_signal.metadata["setup_id"]
    adverse = _signal_evidence(
        "OrderFlow",
        role="context",
        aligned_context=False,
    )

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[(smc_signal, smc_evidence), adverse],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    assert manager._last_no_signal_decision_by_symbol[_CE].reason == (
        "fresh_opposing_context"
    )
    assert len(transitions) == 1
    stage, metadata = transitions[0]
    assert stage.name == "TRIGGER_QUALIFIED"
    assert metadata["setup_id"] == "smcv2:test:adverse:one"
    assert metadata["reason"] == "fresh_opposing_context"


def test_adverse_manager_veto_resets_unconsumed_smc_flow(monkeypatch) -> None:
    from nifty_scalper_bot.core.smc_flow_confirmation import SustainedSMCFlow

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "true")
    manager = _manager()
    tracker = SustainedSMCFlow()
    manager._smc_sustained_flow_tracker = tracker
    smc = _signal_evidence("SMC")
    setup_id = "smcv2:adverse:persistence"
    smc[0].metadata["setup_id"] = setup_id
    flow = _signal_evidence("OrderFlow", role="context")
    flow[1].metadata.update(
        {
            "context_alignment_source": "temporal_ofi",
            "ofi_ready": True,
            "ofi_sustained_confirmation": True,
            "ofi_3s_complete": True,
            "ofi_reversal_holdoff_active": False,
            "quote_update_version": 10,
            "ofi_update_count_3s": 5,
            "ofi_3s_span_seconds": 2.5,
        }
    )
    first_at = time.monotonic() - 5.0
    assert not tracker.observe(
        setup_id=setup_id,
        symbol=_CE,
        side="CE",
        votes=[flow],
        monotonic_now=first_at,
    )
    adverse = _signal_evidence("OrderFlow", role="context", aligned_context=False)
    assert (
        manager._combine_strategy_votes(
            symbol=_CE, signals=[smc, adverse], indicators=_live_indicators()
        )
        is None
    )
    flow[1].metadata["quote_update_version"] = 20
    flow[1].metadata["vote_timestamp"] = time.time()
    assert not tracker.observe(
        setup_id=setup_id,
        symbol=_CE,
        side="CE",
        votes=[flow],
        monotonic_now=first_at + 6.0,
    )


def test_opposite_trigger_sides_fail_closed(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    ce = _signal_evidence("VWAPPro")
    pe = _signal_evidence("SMC", symbol=_PE, side="PE")

    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[ce, pe],
        indicators=_live_indicators("CE"),
    )

    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "trigger_side_conflict"


def _wired_mdm() -> tuple[MarketDataManager, str, str]:
    # This contract tests the installed runtime overload policy, not the
    # unpatched MarketDataManager fallback or another test's import order.
    from nifty_scalper_bot.core.runtime_reliability_hardening import (
        _install_mdm_overload_patch,
    )

    assert _install_mdm_overload_patch() is True
    mdm = MarketDataManager(kite=None)
    selected = "NFO:NIFTY26AUG24550CE"
    selected_pe = "NFO:NIFTY26AUG24550PE"
    near_context = "NFO:NIFTY26AUG24600CE"
    mapping = {
        1: selected,
        2: selected_pe,
        3: "NSE:NIFTY",
        4: "NFO:NIFTY26AUGFUT",
        5: near_context,
    }
    for token, symbol in mapping.items():
        mdm._symbol_by_token[token] = symbol
        mdm._token_to_symbol[token] = symbol
        mdm._symbol_to_token[symbol] = token
        mdm._token_by_symbol[symbol] = token
    mdm.set_active_contract_basket(
        {
            "all_tokens": list(mapping),
            "token_by_symbol": {symbol: token for token, symbol in mapping.items()},
            "spot_symbol": "NSE:NIFTY",
            "futures_symbol": "NFO:NIFTY26AUGFUT",
            "selected_ce": selected,
            "selected_pe": selected_pe,
            "option_symbols": [selected, selected_pe, near_context],
        }
    )
    mdm._overload_enter_oldest_ms = 100.0
    mdm._overload_exit_oldest_ms = 40.0
    return mdm, selected, near_context


def _stale_pending(symbol: str, bucket: str) -> dict[str, object]:
    return {
        "symbol": symbol,
        "last_price": 100.0,
        "_mdm_priority_bucket": bucket,
        "_mdm_enqueued_mono": time.monotonic() - 1.0,
    }


def test_stale_nonselected_near_atm_context_does_not_disarm_entry() -> None:
    mdm, _selected, near_context = _wired_mdm()
    tick = _stale_pending(near_context, "near_atm")
    with mdm._pending_tick_lock:
        mdm._pending_tick_queues[near_context].append(tick)
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, near_context)
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is False


def test_stale_selected_option_remains_age_critical() -> None:
    mdm, selected, _near_context = _wired_mdm()
    tick = _stale_pending(selected, "selected_option")
    with mdm._pending_tick_lock:
        mdm._pending_tick_queues[selected].append(tick)
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, selected)
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is True


def test_unknown_normal_queue_remains_fail_closed() -> None:
    mdm, _selected, _near_context = _wired_mdm()
    unknown = "NFO:NIFTY26AUG24700CE"
    tick = {
        "symbol": unknown,
        "last_price": 100.0,
        "_mdm_enqueued_mono": time.monotonic() - 1.0,
    }
    with mdm._pending_tick_lock:
        mdm._pending_tick_queues[unknown].append(tick)
        mdm._pending_tick_count = 1
        mdm._pending_heap_push_locked(tick, unknown)
        mdm._update_pipeline_overload_locked()
    assert mdm.pipeline_overloaded is True


def test_opt_in_smc_is_disabled_by_default(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.delenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", raising=False)
    manager = _manager()
    manager._smc_sustained_flow_tracker = SimpleNamespace(observe=lambda **kw: True)
    smc = _signal_evidence("SMC")
    smc[0].metadata["setup_id"] = "smcv2:underlying:CE:2026-10-22T12:39"
    flow = _signal_evidence("OrderFlow", role="context")
    assert (
        manager._combine_strategy_votes(
            symbol=_CE, signals=[smc, flow], indicators=_live_indicators("CE")
        )
        is None
    )


def test_opt_in_smc_sustained_evidence_preserves_order_execution_checks(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "true")
    manager = _manager()
    manager._smc_sustained_flow_tracker = SimpleNamespace(observe=lambda **kw: True)
    smc = _signal_evidence("SMC")
    smc[0].metadata["setup_id"] = "smcv2:underlying:CE:2026-10-22T12:39"
    flow = _signal_evidence("OrderFlow", role="context")
    result = manager._combine_strategy_votes(
        symbol=_CE, signals=[smc, flow], indicators=_live_indicators("CE")
    )
    assert result is not None
    assert result.metadata["approval_path"] == "smc_sustained_orderflow_confirmed"
    assert result.metadata["requires_runner_execution_validation"] is True
    contract = result.metadata["confirmation_contract"]
    assert contract["smc_sustained_flow_confirmed"] is True


def test_smc_capacity_rejection_still_requires_independent_trigger(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "true")
    manager = _manager()
    manager._smc_sustained_flow_tracker = SimpleNamespace(observe=lambda **kw: True)
    smc = _signal_evidence("SMC")
    smc[0].metadata["setup_id"] = "smcv2:underlying:CE:2026-10-22T12:49"
    smc[0].metadata["capacity_rejection_retry"] = True
    flow = _signal_evidence("OrderFlow", role="context")
    result = manager._combine_strategy_votes(
        symbol=_CE, signals=[smc, flow], indicators=_live_indicators("CE")
    )
    assert result is None
    decision = manager._last_no_signal_decision_by_symbol[_CE]
    assert decision.reason == "capacity_retry_independent_confirmation_missing"


@pytest.mark.parametrize("trigger_order", [("SMC", "VWAPPro"), ("VWAPPro", "SMC")])
@pytest.mark.parametrize("capacity_retry", [False, True])
def test_unconfirmed_smc_cannot_veto_independently_confirmed_vwap(
    monkeypatch, trigger_order, capacity_retry
) -> None:
    """An SMC-only corroboration rule must not suppress a valid VWAP entry."""
    from nifty_scalper_bot.strategies import setup_lifecycle

    registry = setup_lifecycle.SetupLifecycleRegistry()
    monkeypatch.setattr(setup_lifecycle, "SETUP_LIFECYCLE", registry)
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "false")
    manager = _manager()
    votes = []
    for name in trigger_order:
        signal, evidence = _signal_evidence(name)
        signal.metadata["setup_id"] = f"{name}:setup-1"
        evidence.metadata["setup_id"] = signal.metadata["setup_id"]
        if name == "SMC" and capacity_retry:
            signal.metadata["capacity_rejection_retry"] = True
        votes.append((signal, evidence))
    votes.append(_signal_evidence("OrderFlow", role="context"))

    approved = manager._combine_strategy_votes(
        symbol=_CE,
        signals=votes,
        indicators=_live_indicators(),
    )

    assert approved is not None
    assert approved.metadata["strategy_name"] == "VWAPPro"
    assert approved.metadata["approval_path"] == "single_trigger_context_confirmed"
    assert approved.metadata["excluded_unconfirmed_triggers"] == ["SMC"]
    assert approved.metadata["confirmation_contract"]["passed"] is True
    assert approved.metadata["primary_selection_policy"] == "first_eligible_trigger"
    assert [
        item["strategy"] for item in approved.metadata["qualified_trigger_candidates"]
    ] == ["VWAPPro"]
    smc_records = [
        item for item in registry.snapshot()["active"] if item["strategy"] == "SMC"
    ]
    assert len(smc_records) == 1
    assert smc_records[0]["setup_id"] == "SMC:setup-1"
    assert smc_records[0]["stage"] == "TRIGGER_QUALIFIED"
    assert smc_records[0]["reason"] == (
        "capacity_retry_independent_confirmation_missing"
        if capacity_retry
        else "smc_independent_confirmation_missing"
    )


@pytest.mark.parametrize("strike_distance", [-25.0, float("inf"), float("nan")])
def test_near_atm_rejects_invalid_distance(strike_distance) -> None:
    manager = _manager()
    eligible, _metadata = manager._is_selected_or_near_atm(
        "NFO:NIFTY26102622900CE",
        {"strike_distance_from_atm": strike_distance},
        {"selected_ce": _CE, "selected_pe": _PE},
    )
    assert eligible is False


def test_near_atm_accepts_valid_unsigned_distance() -> None:
    manager = _manager()
    eligible, metadata = manager._is_selected_or_near_atm(
        "NFO:NIFTY26102622900CE",
        {"strike_distance_from_atm": 25.0},
        {"selected_ce": _CE, "selected_pe": _PE},
    )
    assert eligible is True
    assert metadata["selected_ok_reason"] == "near_atm"


@pytest.mark.parametrize(
    "context",
    [
        {"timestamp": 1_800_000_000.5},
        {"last_tick_ts_ms": 1_800_000_000_500.0, "tick_age_ms": 100},
        {"last_tick_ts_ms": float("inf"), "tick_age_ms": 100},
        {"timestamp": float("nan")},
    ],
)
def test_underlying_context_never_trusts_future_or_nonfinite_times(context) -> None:
    assert (
        _context_snapshot_fresh(
            context,
            max_age_seconds=5.0,
            now_ts=1_800_000_000.0,
        )
        is False
    )


def test_underlying_context_timestamp_age_is_bounded() -> None:
    now_ts = 1_800_000_000.0
    assert _context_snapshot_fresh(
        {"timestamp": now_ts - 1.0},
        max_age_seconds=5.0,
        now_ts=now_ts,
    )
    assert not _context_snapshot_fresh(
        {"timestamp": now_ts - 6.0},
        max_age_seconds=5.0,
        now_ts=now_ts,
    )


def test_unconfirmed_context_logs_parseable_reasons_without_allowing_entry(
    monkeypatch, caplog
) -> None:
    import logging

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    context = _signal_evidence("OrderFlow", role="context", aligned_context=False)
    context[1].metadata["effective_context_conflict"] = False
    context[1].metadata["context_alignment_block_reason"] = "ofi_reversal_holdoff"

    with caplog.at_level(logging.INFO):
        result = manager._combine_strategy_votes(
            symbol=_CE,
            signals=[trigger, context],
            indicators=_live_indicators("CE"),
        )

    assert result is None
    matching = [
        record
        for record in caplog.records
        if "STRATEGY_CONFIRMATION_MISSING" in record.getMessage()
    ]
    assert matching
    assert "reason_codes=ofi_reversal_holdoff" in matching[-1].getMessage()
    assert matching[-1].reason_codes == ["ofi_reversal_holdoff"]
    assert manager._last_no_signal_decision_by_symbol[_CE].blocked_at == (
        "context_contract"
    )


def test_cost_comparison_ranks_without_changing_live_primary(monkeypatch) -> None:
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    manager = _manager()
    original = _signal_evidence("VWAPPro")
    alternative_signal, alternative_evidence = _signal_evidence("ORBPro")
    alternative = (replace(alternative_signal, take_profit=145.0), alternative_evidence)
    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[original, alternative],
        indicators={
            **_live_indicators(),
            "ask": 110.0,
            "bid": 109.0,
            "regime": "TREND",
        },
    )
    assert result is not None
    assert result.metadata["strategy"] == "VWAPPro"
    assert result.metadata["primary_selection_policy"] == "first_eligible_trigger"
    assert result.metadata["shadow_economic_ranking_used_for_entry"] is False
    ranking = result.metadata["shadow_economic_comparison"]
    assert len(ranking) == 2
    assert ranking[0]["strategy"] == "ORBPro"
    assert ranking[0]["net_rr_proxy"] > ranking[1]["net_rr_proxy"]


def test_invalid_option_prices_never_create_shadow_economics() -> None:
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    context = _signal_evidence("OrderFlow", role="context")
    result = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, context],
        indicators={**_live_indicators(), "ask": 0, "bid": -1},
    )
    assert result is not None
    assert result.metadata["shadow_economic_comparison"] == []


def test_shadow_model_exception_does_not_block_live_trigger(monkeypatch) -> None:
    from nifty_scalper_bot.core import strategy_manager as module

    def broken_model(**kwargs):
        raise ValueError("invalid research cost assumptions")

    monkeypatch.setattr(module, "evaluate_net_reward_risk", broken_model)
    manager = _manager()
    trigger = _signal_evidence("VWAPPro")
    context = _signal_evidence("OrderFlow", role="context")
    approved = manager._combine_strategy_votes(
        symbol=_CE,
        signals=[trigger, context],
        indicators={**_live_indicators(), "ask": 110.0, "bid": 109.0},
    )
    assert approved is not None
    assert approved.metadata["shadow_economic_comparison"] == []


@pytest.mark.parametrize("elapsed", [4.55, 12.0, -1.0, float("nan"), None])
def test_orderflow_hold_schedules_only_remaining_time(monkeypatch, elapsed):
    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    manager = _manager()
    context = _signal_evidence("OrderFlow", role="context", aligned_context=False)
    context[1].metadata.update(
        effective_context_conflict=False,
        context_alignment_block_reason="ofi_reversal_holdoff",
        ofi_reversal_holdoff_active=True,
        ofi_sustained_confirmation=True,
        ofi_reversal_holdoff_seconds=15.0,
        ofi_reversal_holdoff_elapsed_seconds=elapsed,
    )
    assert (
        manager._combine_strategy_votes(
            symbol=_CE,
            signals=[_signal_evidence("VWAPPro"), context],
            indicators=_live_indicators("CE"),
        )
        is None
    )
    decision = manager.get_last_no_signal_decision(_CE)
    if elapsed is not None and 0 <= elapsed < 15:
        assert decision.flow_recheck_at == pytest.approx(115.0 - elapsed)
    else:
        assert decision.flow_recheck_at is None
