from __future__ import annotations

import pytest

from nifty_scalper_bot.core.underlying_direction import (
    UnderlyingDirectionObservation,
    UnderlyingDirectionState,
    arbitrate_underlying_direction,
)


def _obs(bias: str, *, source: str, age: float, confidence: float = 0.8):
    return UnderlyingDirectionObservation(
        bias=bias, confidence=confidence, age_seconds=age, source=source
    )


def test_agreement_uses_futures_as_price_discovery_authority() -> None:
    spot = _obs("PE", source="spot_context", age=2.4, confidence=0.84)
    futures = _obs("PE", source="futures_context", age=0.2, confidence=0.91)
    resolved = arbitrate_underlying_direction(spot, futures)
    assert resolved.conflict is False
    assert resolved.observation is futures
    assert resolved.state is UnderlyingDirectionState.CONFIRMED_BEAR
    assert resolved.confirming_source == "spot_context"
    assert resolved.context_age_seconds == 2.4
    assert resolved.observation.age_seconds == 0.2


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize(
    ("spot_age", "futures_age", "eligible"),
    [(2.4, 0.2, False), (0.2, 2.4, False), (2.0, 0.2, True), (0.2, 2.0, True)],
)
def test_directional_vwap_ages_both_quotes(
    monkeypatch, side, spot_age, futures_age, eligible
):
    from nifty_scalper_bot.config.strategy_taxonomy import strategy_regime_eligible

    monkeypatch.setenv("EXECUTION_MODE", "LIVE")
    monkeypatch.setenv("ENABLE_LIVE", "true")
    for key in (
        "PAPER_MODE",
        "PAPER__ENABLED",
        "SHADOW_MODE",
        "REPLAY_ISOLATED_PROCESS",
        "BROKER_SIMULATION",
    ):
        monkeypatch.setenv(key, "false")
    spot = _obs(side, source="spot_context", age=spot_age)
    futures = _obs(side, source="futures_context", age=futures_age, confidence=0.91)
    resolved = arbitrate_underlying_direction(spot, futures)
    assert resolved.observation is futures
    assert resolved.context_age_seconds == max(spot_age, futures_age)
    context = {
        "regime": "VOLATILE",
        "regime_stable": "VOLATILE",
        "regime_raw": "VOLATILE",
        "regime_gate_allowed": True,
        "regime_transition_pending": False,
        "regime_evidence_status": "manager_allowed",
        "context_fresh": True,
        "direction_transition": False,
        "direction_resolution_reason": resolved.reason,
        "underlying_direction_bias": resolved.executable_bias,
        "underlying_direction_state": resolved.state.value,
        "underlying_direction_confidence": resolved.observation.confidence,
        "context_age_seconds": resolved.context_age_seconds,
    }
    assert (
        strategy_regime_eligible(
            "VWAPPro", "VOLATILE", symbol=f"NFO:NIFTY26D1525850{side}", context=context
        )
        is eligible
    )


def test_any_fresh_spot_futures_disagreement_is_non_executable_transition() -> None:
    confidence_pairs = (
        (0.95, 0.58),
        (0.58, 0.95),
        (0.82, 0.74),
        (0.68, 0.45),
    )
    for spot_conf, fut_conf in confidence_pairs:
        resolved = arbitrate_underlying_direction(
            _obs("CE", source="spot_context", age=0.2, confidence=spot_conf),
            _obs("PE", source="futures_context", age=0.1, confidence=fut_conf),
        )
        assert resolved.conflict is True
        assert resolved.observation is None
        assert resolved.executable_bias is None
        assert resolved.state is UnderlyingDirectionState.TRANSITION
        assert resolved.reason == "fresh_spot_futures_disagreement"


def test_pending_reversal_overrides_even_agreed_old_direction() -> None:
    spot = _obs("CE", source="spot_context", age=0.2)
    futures = _obs("CE", source="futures_context", age=0.1)
    resolved = arbitrate_underlying_direction(spot, futures, pending_reversal=True)
    assert resolved.executable_bias is None
    assert resolved.state is UnderlyingDirectionState.TRANSITION
    assert resolved.reason == "underlying_reversal_pending"


def test_single_resolved_source_is_accepted_without_cross_source_age() -> None:
    futures = _obs("PE", source="futures_context", age=1.7, confidence=0.76)
    resolved = arbitrate_underlying_direction(None, futures)
    assert resolved.conflict is False
    assert resolved.observation is futures
    assert resolved.observation.age_seconds == 1.7
    assert resolved.context_age_seconds == 1.7


def test_direction_observation_rejects_non_directional_values() -> None:
    try:
        _obs("NEUTRAL", source="spot_context", age=0.1)
    except ValueError as exc:
        assert "invalid underlying direction" in str(exc)
    else:
        raise AssertionError("non-directional observation must fail closed")


def test_strategy_manager_documents_and_uses_underlying_only_authority() -> None:
    from pathlib import Path

    source = Path("src/nifty_scalper_bot/core/strategy_manager.py").read_text()
    assert "OPTION PREMIUM DATA MUST NEVER AUTHORIZE UNDERLYING DIRECTION" in source
    assert "arbitrate_underlying_direction" in source
    assert "DIRECTION_CONTEXT_TRANSITION" in source
    assert "context_snapshot_version_skew" in source


def test_20260928_losing_ce_replay_fails_closed_on_spot_futures_conflict() -> None:
    """Replay spot CE 0.95 versus futures PE disagreement seen before the live loss."""
    resolved = arbitrate_underlying_direction(
        _obs("CE", source="spot_context", age=0.2, confidence=0.95),
        _obs("PE", source="futures_context", age=0.1, confidence=0.59),
    )
    assert resolved.conflict is True
    assert resolved.executable_bias is None
    assert resolved.state is UnderlyingDirectionState.TRANSITION
    assert resolved.reason == "fresh_spot_futures_disagreement"


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["confidence", "age_seconds"])
def test_direction_observation_rejects_nonfinite_numeric_evidence(
    invalid, field
) -> None:
    kwargs = {
        "bias": "CE",
        "confidence": 0.8,
        "age_seconds": 0.2,
        "source": "futures_context",
    }
    kwargs[field] = invalid
    with pytest.raises(ValueError, match="finite"):
        UnderlyingDirectionObservation(**kwargs)


def test_direction_observation_retains_finite_clamping_and_zero_age() -> None:
    confident = _obs("PE", source="spot_context", age=0.0, confidence=1.8)
    assert confident.confidence == 1.0
    assert confident.age_seconds == 0.0
    cautious = _obs("PE", source="spot_context", age=0.3, confidence=-0.4)
    assert cautious.confidence == 0.0


@pytest.mark.parametrize("invalid", ["invalid", None])
def test_direction_observation_rejects_non_numeric_age(invalid) -> None:
    with pytest.raises(ValueError, match="numeric"):
        UnderlyingDirectionObservation(
            bias="CE", confidence=0.8, age_seconds=invalid, source="spot_context"
        )
