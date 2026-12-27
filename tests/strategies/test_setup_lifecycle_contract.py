# Canonical lifecycle is observability-only; native owners retain all trading decisions.
from __future__ import annotations

from nifty_scalper_bot.strategies.setup_lifecycle import (
    SetupLifecycleRegistry,
    SetupStage,
)


def test_setup_lifecycle_is_monotonic_and_terminal() -> None:
    registry = SetupLifecycleRegistry(limit=128)
    kwargs = {
        "strategy": "VWAPPro",
        "setup_id": "vwap:CE:anchor",
        "symbol": "NFO:NIFTY26SEP22650CE",
        "side": "CE",
    }
    registry.transition(SetupStage.ARMED, **kwargs)
    registry.transition(SetupStage.CONFIRMING, reason="waiting", **kwargs)
    registry.transition(SetupStage.TRIGGER_QUALIFIED, **kwargs)
    registry.transition(SetupStage.MANAGER_QUALIFIED, **kwargs)
    registry.transition(SetupStage.RUNNER_APPROVED, **kwargs)
    registry.transition(SetupStage.TRADE_PLAN, **kwargs)
    accepted = registry.transition(SetupStage.BROKER_ACCEPTED, reason="OID-1", **kwargs)
    after_terminal = registry.transition(SetupStage.CONFIRMING, reason="late", **kwargs)

    assert accepted is not None
    assert after_terminal is accepted
    assert accepted.stage == SetupStage.BROKER_ACCEPTED.value
    snapshot = registry.snapshot()
    assert snapshot["active_count"] == 0
    assert snapshot["terminal_counts"][SetupStage.BROKER_ACCEPTED.value] == 1


def test_setup_lifecycle_rejects_nonterminal_regression() -> None:
    registry = SetupLifecycleRegistry(limit=128)
    kwargs = {"strategy": "SMC", "setup_id": "smcv2:1", "side": "PE"}
    qualified = registry.transition(SetupStage.MANAGER_QUALIFIED, **kwargs)
    regressed = registry.transition(SetupStage.CONFIRMING, **kwargs)

    assert qualified is not None
    assert regressed is qualified
    assert regressed.stage == SetupStage.MANAGER_QUALIFIED.value


def test_setup_lifecycle_requires_structural_identity() -> None:
    registry = SetupLifecycleRegistry(limit=128)
    assert (
        registry.transition(
            SetupStage.ARMED,
            strategy="ORBPro",
            setup_id="",
            symbol="NFO:NIFTY26SEP22650CE",
            side="CE",
        )
        is None
    )


def test_setup_lifecycle_terminal_rejection_is_counted() -> None:
    registry = SetupLifecycleRegistry(limit=128)
    registry.transition(
        SetupStage.CONTRACT_REJECTED,
        strategy="VWAPPro",
        setup_id="vwap:PE:anchor",
        side="PE",
        reason="setup_contract_not_passed",
    )
    snapshot = registry.snapshot()
    assert snapshot["terminal_counts"][SetupStage.CONTRACT_REJECTED.value] == 1
    assert snapshot["transition_counts"][SetupStage.CONTRACT_REJECTED.value] == 1
    assert snapshot["retained_terminal_nonaccepted_counts_by_stage_reason"] == {
        "CONTRACT_REJECTED": {"setup_contract_not_passed": 1}
    }
    registry.transition(
        SetupStage.CONTRACT_REJECTED,
        strategy="VWAPPro",
        setup_id="vwap:PE:anchor",
        side="PE",
        reason="late_repeat",
    )
    assert registry.snapshot()[
        "retained_terminal_nonaccepted_counts_by_stage_reason"
    ] == {"CONTRACT_REJECTED": {"setup_contract_not_passed": 1}}


def test_native_strategy_sources_cover_direct_and_terminal_lifecycle_paths() -> None:
    from pathlib import Path

    root = Path("src/nifty_scalper_bot/strategies/elite_strategies")
    orb = (root / "orb_pro.py").read_text()
    vwap = (root / "vwap_pro.py").read_text()
    smc = (root / "smc_liquidity.py").read_text()

    # ORB momentum can trigger without a retest; it must still start at ARMED.
    momentum_idx = orb.index("if momentum_confirmed:")
    # Bound the contract to the branch itself; a fixed character window
    # breaks whenever harmless arguments are added before the terminal path.
    momentum_end = orb.index("return signal", momentum_idx)
    momentum = orb[momentum_idx - 700 : momentum_end]
    assert "SetupStage.ARMED" in momentum
    assert "SetupStage.CONFIRMING" in momentum
    assert "_reject_unemitted_signal" in momentum
    reject = orb[
        orb.index("def _reject_unemitted_signal") : orb.index(
            "def notify_entry_accepted"
        )
    ]
    assert "SetupStage.INVALIDATED" in reject
    assert "SetupStage.CONTRACT_REJECTED" in reject
    assert "SetupStage.CONTEXT_VETOED" in reject

    # A confirmed VWAP event must arm before confirmation and every failed
    # structural prerequisite must terminate the lifecycle explicitly.
    setup_idx = vwap.index("setup_lifecycle_id =")
    unconfirmed_idx = vwap.index("if not event_confirmed:", setup_idx)
    assert "SetupStage.ARMED" in vwap[setup_idx:unconfirmed_idx]
    rejected_idx = vwap.index("if structural_failures:", unconfirmed_idx)
    assert "SetupStage.CONTRACT_REJECTED" in vwap[rejected_idx : rejected_idx + 700]

    # SMC structural sweeps remain the native owner of setup formation.
    assert "SetupStage.ARMED" in smc
    assert "SetupStage.CONFIRMING" in smc


def test_option_rotation_expires_only_abandoned_active_option_setups() -> None:
    registry = SetupLifecycleRegistry()

    def arm(sid: str, symbol: str, side: str) -> None:
        registry.transition(
            SetupStage.TRIGGER_QUALIFIED,
            strategy="VWAPPro",
            setup_id=sid,
            symbol=symbol,
            side=side,
        )

    old_pe = "NFO:NIFTY26O1922950PE"
    new_ce = "NFO:NIFTY26O1923000CE"
    new_pe = "NFO:NIFTY26O1923000PE"
    arm("old-pe", old_pe, "PE")
    arm("new-ce", new_ce, "CE")
    arm("new-pe", new_pe, "PE")
    registry.transition(
        SetupStage.BROKER_ACCEPTED,
        strategy="SMC",
        setup_id="filled-old-ce",
        symbol="NFO:NIFTY26O1922950CE",
        side="CE",
    )

    assert registry.expire_unselected_option_setups(new_ce, "") == 0
    assert registry.snapshot()["active_count"] == 3
    assert (
        registry.expire_unselected_option_setups(
            new_ce, new_pe, active_option_symbols=(new_ce, new_pe)
        )
        == 1
    )
    assert (
        registry.expire_unselected_option_setups(
            new_ce, new_pe, active_option_symbols=(new_ce, new_pe)
        )
        == 0
    )
    status = registry.snapshot()
    assert status["active_count"] == 2
    assert {item["symbol"] for item in status["active"]} == {new_ce, new_pe}
    assert status["terminal_counts"][SetupStage.EXPIRED.value] == 1
    assert status["terminal_counts"][SetupStage.BROKER_ACCEPTED.value] == 1
    assert status["transition_counts"][SetupStage.EXPIRED.value] == 1
    assert status["retained_terminal_nonaccepted_counts_by_stage_reason"] == {
        "EXPIRED": {"selected_option_contract_rotated": 1}
    }


def test_option_rotation_retains_context_and_selected_lifecycle() -> None:
    registry = SetupLifecycleRegistry()
    registry.transition(
        SetupStage.CONFIRMING,
        strategy="SMC",
        setup_id="fut-context",
        symbol="NFO:NIFTY26OCTFUT",
        side="CE",
    )
    registry.transition(
        SetupStage.ARMED,
        strategy="VWAPPro",
        setup_id="new-selected",
        symbol="NFO:NIFTY26O1923000PE",
        side="PE",
    )
    assert (
        registry.expire_unselected_option_setups(
            "NFO:NIFTY26O1923000CE",
            "NFO:NIFTY26O1923000PE",
            active_option_symbols=(
                "NFO:NIFTY26O1923000CE",
                "NFO:NIFTY26O1923000PE",
            ),
        )
        == 0
    )
    assert registry.snapshot()["active_count"] == 2


def test_option_rotation_is_wired_only_after_committed_contract_change() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/core/app.py").read_text()
    committed = source.index("committed_ce, committed_pe =")
    expired = source.index("expire_unselected_option_setups(", committed)
    assert source.index("_commit_active_dynamic_basket(", committed) < expired
    rotation = source[committed : expired + 220]
    fields = ("committed_ce", "committed_pe", "latest_symbols", "active_option_symbols")
    assert all(name in rotation for name in fields)


def test_runner_terminalizes_setup_after_broker_acceptance() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/strategies/runner.py").read_text()
    acceptance = source.index("SetupStage.BROKER_ACCEPTED,")
    order_result = source.index("return SignalExecutionResult(", acceptance)
    assert '"order_submitted"' in source[order_result : order_result + 140]
    accepted_segment = source[acceptance:order_result]
    assert "reason=str(order_id)" in accepted_segment
    assert "except Exception as lifecycle_exc" in accepted_segment
    assert "SETUP_LIFECYCLE_BROKER_ACCEPTED_TELEMETRY_FAILED" in accepted_segment


def test_repeated_stage_observations_do_not_inflate_transition_metrics(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from nifty_scalper_bot.strategies import setup_lifecycle as lifecycle

    clock = iter([1000.0, 1010.0, 1020.0, 1030.0])
    monkeypatch.setattr(lifecycle, "time", SimpleNamespace(time=lambda: next(clock)))
    registry = SetupLifecycleRegistry(limit=128)
    kwargs = {
        "strategy": "SMC",
        "setup_id": "smcv2:stable:2026-10-16T07:44:00+00:00",
        "symbol": "NFO:NIFTY26O1923150CE",
        "side": "CE",
    }
    first = registry.transition(
        SetupStage.TRIGGER_QUALIFIED, reason="reclaim_confirmed", **kwargs
    )
    changed_reason = registry.transition(
        SetupStage.TRIGGER_QUALIFIED, reason="manager_confirmation_pending", **kwargs
    )
    repeated = registry.transition(
        SetupStage.TRIGGER_QUALIFIED, reason="manager_confirmation_pending", **kwargs
    )
    assert first is changed_reason is repeated
    assert repeated.transitions == 1
    assert repeated.reason == "manager_confirmation_pending"
    assert repeated.updated_ts == 1000.0
    assert repeated.last_observed_ts == 1020.0

    snapshot = registry.snapshot()
    assert snapshot["active_count"] == 1
    assert snapshot["transition_counts"]["TRIGGER_QUALIFIED"] == 1
    assert snapshot["last_transition_ts"]["TRIGGER_QUALIFIED"] == 1000.0
    assert snapshot["last_transition_age_sec"]["TRIGGER_QUALIFIED"] == 30.0
    assert snapshot["active"][0]["last_observed_ts"] == 1020.0


def test_repeated_stage_observations_preserve_terminal_transition() -> None:
    registry = SetupLifecycleRegistry()
    kwargs = {
        "strategy": "SMC",
        "setup_id": "smcv2:terminal",
        "symbol": "NFO:NIFTY26O1923150CE",
        "side": "CE",
    }
    registry.transition(SetupStage.TRIGGER_QUALIFIED, reason="a", **kwargs)
    registry.transition(SetupStage.TRIGGER_QUALIFIED, reason="b", **kwargs)
    registry.transition(SetupStage.MANAGER_QUALIFIED, reason="ok", **kwargs)
    terminal = registry.transition(SetupStage.BROKER_ACCEPTED, reason="oid", **kwargs)
    assert terminal is not None
    assert terminal.transitions == 3
    summary = registry.snapshot()
    assert summary["active_count"] == 0
    assert summary["terminal_counts"]["BROKER_ACCEPTED"] == 1
    assert summary["transition_counts"] == {
        "TRIGGER_QUALIFIED": 1,
        "MANAGER_QUALIFIED": 1,
        "BROKER_ACCEPTED": 1,
    }


def test_setup_lifecycle_exposes_exact_last_transition_age() -> None:
    registry = SetupLifecycleRegistry(limit=128)
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        strategy="SMC",
        setup_id="smcv2:age",
        symbol="NFO:NIFTY26O1923000CE",
        side="CE",
    )

    snapshot = registry.snapshot()

    stage = SetupStage.TRIGGER_QUALIFIED.value
    assert snapshot["last_transition_ts"][stage] > 0
    assert 0 <= snapshot["last_transition_age_sec"][stage] < 1


def test_smc_confirmation_wait_summary_counts_distinct_active_setups() -> None:
    """Repeated manager vetoes do not become additional SMC opportunities."""
    registry = SetupLifecycleRegistry(limit=128)
    ce = {
        "strategy": "SMC",
        "setup_id": "smcv2:NFO:NIFTYFUT:CE:2026-10-16T09:35",
        "symbol": "NFO:NIFTY26O1924100CE",
        "side": "CE",
    }
    pe = {
        "strategy": "SMC",
        "setup_id": "smcv2:NFO:NIFTYFUT:PE:2026-10-16T09:36",
        "symbol": "NFO:NIFTY26O1924100PE",
        "side": "PE",
    }
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        reason="smc_independent_confirmation_missing",
        **ce,
    )
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        reason="smc_independent_confirmation_missing",
        **{**ce, "symbol": "NFO:NIFTY26O1924050CE"},
    )
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        reason="capacity_retry_independent_confirmation_missing",
        **pe,
    )
    additional_smc = {
        **ce,
        "setup_id": "smcv2:NFO:NIFTYFUT:CE:2026-10-16T09:37",
    }
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        reason="independent_confirmation_missing",
        **additional_smc,
    )
    registry.transition(
        SetupStage.TRIGGER_QUALIFIED,
        strategy="ORBPro",
        setup_id="orb:independent",
        symbol="NFO:NIFTY26O1924100CE",
        side="CE",
        reason="smc_independent_confirmation_missing",
    )

    summary = registry.snapshot()["smc_confirmation_wait"]

    assert summary["unique_active_setups"] == 3
    assert summary["by_reason"] == {
        "capacity_retry_independent_confirmation_missing": 1,
        "independent_confirmation_missing": 1,
        "smc_independent_confirmation_missing": 1,
    }

    registry.transition(SetupStage.MANAGER_QUALIFIED, reason="approved", **ce)
    registry.transition(SetupStage.EXPIRED, reason="expired", **pe)
    registry.transition(
        SetupStage.MANAGER_QUALIFIED, reason="approved", **additional_smc
    )

    assert registry.snapshot()["smc_confirmation_wait"] == {
        "unique_active_setups": 0,
        "by_reason": {},
    }
