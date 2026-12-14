"""Purpose: Arbitrate underlying NIFTY direction from fresh market evidence.

Responsibilities:
- UnderlyingDirectionObservation binds source, age, confidence and direction.
- arbitrate_underlying_direction resolves spot/futures and pending reversals.
- UnderlyingDirectionResolution reports the oldest participating observation
  age separately from the selected direction source.

Boundaries: Option price momentum is setup evidence, never direction authority.
Safety: Missing, stale or conflicting fresh underlying views fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite

_VALID_DIRECTIONS = {"CE", "PE"}


class UnderlyingDirectionState(str, Enum):
    """Semantic underlying state; CE/PE remains the execution compatibility view."""

    CONFIRMED_BULL = "CONFIRMED_BULL"
    CONFIRMED_BEAR = "CONFIRMED_BEAR"
    NEUTRAL = "NEUTRAL"
    TRANSITION = "TRANSITION"
    UNAVAILABLE = "UNAVAILABLE"


def _state_for_bias(bias: str | None) -> UnderlyingDirectionState:
    if bias == "CE":
        return UnderlyingDirectionState.CONFIRMED_BULL
    if bias == "PE":
        return UnderlyingDirectionState.CONFIRMED_BEAR
    return UnderlyingDirectionState.UNAVAILABLE


@dataclass(frozen=True, slots=True)
class UnderlyingDirectionObservation:
    """Atomic direction evidence from one underlying market-data source."""

    bias: str
    confidence: float
    age_seconds: float
    source: str

    def __post_init__(self) -> None:
        bias = str(self.bias or "").upper()
        if bias not in _VALID_DIRECTIONS:
            raise ValueError(f"invalid underlying direction: {self.bias!r}")
        try:
            age = float(self.age_seconds)
            confidence = float(self.confidence)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid numeric direction observation") from exc
        if not isfinite(age) or age < 0:
            raise ValueError("direction observation age must be finite and nonnegative")
        if not isfinite(confidence):
            raise ValueError("direction observation confidence must be finite")
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "confidence", max(0.0, min(1.0, confidence)))
        object.__setattr__(self, "age_seconds", age)
        object.__setattr__(self, "source", str(self.source or "unknown"))


@dataclass(frozen=True, slots=True)
class UnderlyingDirectionResolution:
    """Result of reconciling fresh spot and futures direction observations."""

    observation: UnderlyingDirectionObservation | None
    conflict: bool = False
    confirming_source: str | None = None
    state: UnderlyingDirectionState = UnderlyingDirectionState.UNAVAILABLE
    reason: str = "unavailable"
    context_age_seconds: float | None = None

    @property
    def executable_bias(self) -> str | None:
        """Backward-compatible CE/PE expression of the resolved state."""
        return self.observation.bias if self.observation is not None else None


def arbitrate_underlying_direction(
    spot: UnderlyingDirectionObservation | None,
    futures: UnderlyingDirectionObservation | None,
    *,
    pending_reversal: bool = False,
) -> UnderlyingDirectionResolution:
    """Resolve direction while preserving atomic confidence/freshness provenance.

    Futures is primary only when both sources agree. This reflects its empirical
    price-discovery role without turning that prior into an unconditional
    override. Opposing credible observations are treated as a possible
    transition/reversal and fail closed.
    """

    if pending_reversal:
        return UnderlyingDirectionResolution(
            observation=None,
            state=UnderlyingDirectionState.TRANSITION,
            reason="underlying_reversal_pending",
        )

    if spot is not None and futures is not None:
        if spot.bias == futures.bias:
            return UnderlyingDirectionResolution(
                observation=futures,
                confirming_source=spot.source,
                state=_state_for_bias(futures.bias),
                reason="spot_futures_agree",
                context_age_seconds=max(spot.age_seconds, futures.age_seconds),
            )

        # Canonical execution invariant: two fresh underlying authorities that
        # disagree are a transition. Confidence dominance is diagnostic only;
        # it must never manufacture an executable CE/PE bias from conflict.
        return UnderlyingDirectionResolution(
            observation=None,
            conflict=True,
            state=UnderlyingDirectionState.TRANSITION,
            reason="fresh_spot_futures_disagreement",
        )

    observation = futures if futures is not None else spot
    return UnderlyingDirectionResolution(
        observation=observation,
        context_age_seconds=observation.age_seconds if observation else None,
        state=_state_for_bias(observation.bias if observation else None),
        reason=(
            "single_fresh_underlying_source"
            if observation
            else "no_fresh_underlying_source"
        ),
    )
