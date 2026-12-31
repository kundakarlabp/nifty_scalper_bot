"""Market regime detection and fan-out utilities for trading components.

Responsibilities: classify trend, range, high-volatility, event and low-activity
conditions from corroborated market inputs; publish timestamped snapshots
with completed-bar evidence identity and broad context when supplied by the
canonical manager. Canonical ADX is 0–100; legacy trend_score ratios are explicit.
Independent price-volatility hazard cannot be hidden by a directional score.
Volume corroborates activity but cannot establish a price-volatility hazard.
Intermediate ADX and directional-volatility multi-horizon structural candidates
can select the canonical regime under the production v2 policy or an isolated
replay comparison, preserving independent volatility protection; the isolated
local-center comparison tests a wider displacement boundary. A separate shadow
continuation diagnostic distinguishes incomplete evidence from structural ambiguity
without selecting a regime or authorizing an entry. Futures structure diagnostics
record missing evidence and failed predicates from the actual classification path.
Live futures-led classification
uses aligned rolling VWAP and structure; structural V3 allows earlier
25-bar trends and a bounded displacement/efficiency trade-off. A completed
inefficient, bounded, centre-crossing futures path is RANGE even when the
five-minute rolling VWAP drifts; missing VWAP or slope still fails closed.
V3 distinguishes a proven, traded quiet range with zero independent hazard
from LOW_ACTIVITY rather than using relative volume as a second regime veto.
Spot retains independent event, volatility and low-activity protection.
In futures-led mode a below-threshold volatility score cannot preempt
aligned structure or become a measured hazard reserve. Preserve its sizing
ceiling and independent veto, and
require positive structural evidence before directional or range admission.
Completed spot reference prices carry the existing normalized event threshold.
The lightweight runner classifier is diagnostic only, not a live entry authority.

Safety: missing evidence stays UNKNOWN, quiet volume alone never licenses
mean reversion, and caller-owned entry/risk guards remain authoritative.

Paired futures data readiness and hazard are recorded independently of labels.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, Mapping, Sequence, cast

import nifty_scalper_bot.config.settings as app_settings
from nifty_scalper_bot.config.regime_ontology import MarketRegime
from nifty_scalper_bot.config.strategy_taxonomy import (
    futures_opening_25_replay_enabled,
    futures_quiet_range_enabled,
    futures_regime_enabled,
    futures_structure_v3_enabled,
    range_vwap_local_replay_enabled,
)
from nifty_scalper_bot.infra.metrics import METRICS
from nifty_scalper_bot.risk.regime_sizing import RegimeSizer, RegimeType
from nifty_scalper_bot.utils.logging import get_logger

LOGGER = get_logger(__name__)


def _runner_regime_float(value: object) -> float:
    """Coerce a runner regime input to float without raising."""
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _runner_regime_adx(value: object) -> float | None:
    """Return a finite ADX percentage in the canonical 0-100 domain."""
    if isinstance(value, (int, float)):
        resolved = float(value)
        if 0.0 <= resolved <= 100.0:
            return resolved
    return None


def classify_runner_regime(
    indicators: Mapping[str, float | int | None],
) -> MarketRegime:
    """Legacy diagnostic classifier for replay/tests; not live regime authority.

    This is the canonical owner of the lightweight runner gate that previously
    lived in the strategies market-regime helper. Thresholds are intentionally
    unchanged so canonicalization cannot silently alter live admission.
    """
    adx = _runner_regime_adx(indicators.get("adx"))
    atr = _runner_regime_float(indicators.get("atr"))
    atr_average = max(_runner_regime_float(indicators.get("atr_average")), 1e-6)
    vwap_slope = _runner_regime_float(indicators.get("vwap_slope"))
    volume_expansion = _runner_regime_float(indicators.get("volume_expansion"))

    if adx is None:
        return MarketRegime.UNKNOWN
    if adx > 25.0 and abs(vwap_slope) > 0.01:
        return MarketRegime.TREND
    if atr > 1.8 * atr_average:
        return MarketRegime.VOLATILE
    if adx < 15.0:
        return MarketRegime.RANGE
    if volume_expansion < 0.7:
        return MarketRegime.LOW_ACTIVITY
    return MarketRegime.UNKNOWN


@dataclass(slots=True)
class RegimeSnapshot:
    """Point-in-time regime snapshot produced by the detector."""

    symbol: str
    regime: str
    confidence: float
    reason: str
    updated_at: float
    adjustments: Dict[str, object] = field(default_factory=dict)


RegimeListener = Callable[[RegimeSnapshot], None]
RegimeQueue = queue.SimpleQueue[RegimeSnapshot]


@dataclass(slots=True)
class RegimeParameters:
    """Thresholds controlling how market regimes are classified."""

    trend_score_trend: float = 0.6
    trend_score_range: float = 0.2
    ema_ratio_trend: float = 0.0015
    ema_ratio_flat: float = 0.0004
    atr_range_threshold: float = 12.0
    atr_volatile_threshold: float = 22.0
    atr_event_threshold: float = 35.0
    volume_trend_multiple: float = 1.15
    volume_event_multiple: float = 1.8
    calm_volume_multiple: float = 0.75
    iv_event_rank: float = 75.0
    price_momentum_trend: float = 0.004
    price_momentum_range: float = 0.0015
    realized_vol_volatile_threshold: float = 30.0
    realized_vol_calm_threshold: float = 15.0
    iv_realized_gap_event: float = 25.0
    adx_trend_threshold: float = 25.0
    adx_chop_threshold: float = 15.0
    price_momentum_volatile: float = 0.0045
    price_momentum_event: float = 0.007
    event_signal_threshold: float = 0.6
    realized_vol_event_threshold: float = 45.0
    # Preserve positional compatibility and the original point-based floor.
    atr_reference_index_level: float = 25000.0


class MarketRegimeDetector:
    """Classify and broadcast market regimes for downstream consumers."""

    def __init__(
        self,
        parameters: RegimeParameters | None = None,
        *,
        history_limit: int = 200,
        structural_research: bool = False,
        structural_selection: bool = False,
    ) -> None:
        """Initialise the detector with optional parameter overrides.

        Args:
            parameters: Optional custom threshold configuration.
            history_limit: Maximum number of snapshots retained in history.
            structural_research: Select v2 only in an isolated broker-free replay.
            structural_selection: Enable the production v2 classification policy.

        Returns:
            None.

        Raises:
            None.
        """

        if structural_research and (
            os.getenv("REPLAY_ISOLATED_PROCESS") != "true"
            or os.getenv("EXECUTION_MODE") != "LIVE_SIMULATION"
            or os.getenv("ALLOW_REAL_BROKER") != "false"
            or os.getenv("ALLOW_NETWORK") != "false"
        ):
            raise ValueError("replay_structural_regime_requires_isolation")
        if structural_research and structural_selection:
            raise ValueError("conflicting_structural_regime_profiles")
        self._structural_policy = (
            "structural_v2"
            if structural_research
            else "production_v2" if structural_selection else "baseline"
        )
        self._logger = LOGGER
        self._params = parameters or RegimeParameters()
        self._history: Deque[RegimeSnapshot] = deque(maxlen=max(10, history_limit))
        self._listeners: set[RegimeListener] = set()
        self._queues: weakref.WeakSet[RegimeQueue] = weakref.WeakSet()
        self._lock = threading.RLock()
        self._state: dict[str, RegimeSnapshot] = {}

    def subscribe(self, listener: RegimeListener) -> None:
        """Register *listener* to receive regime change notifications.

        Args:
            listener: Callback invoked when the regime changes.

        Returns:
            None.

        Raises:
            Exception: Propagated if registration fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.subscribe",
            extra={"event": "regime_subscribe"},
        )
        try:
            with self._lock:
                self._listeners.add(listener)
            self._logger.info(
                "Condition met: regime_listener_registered",
                extra={"event": "regime_listener_registered"},
            )
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.subscribe: %s",
                exc,
                extra={"event": "regime_subscribe_error"},
            )
            raise

    def unsubscribe(self, listener: RegimeListener) -> None:
        """Remove *listener* from the registry.

        Args:
            listener: Previously registered callback to detach.

        Returns:
            None.

        Raises:
            Exception: Propagated if unregistration fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.unsubscribe",
            extra={"event": "regime_unsubscribe"},
        )
        try:
            with self._lock:
                self._listeners.discard(listener)
            self._logger.info(
                "Condition met: regime_listener_removed",
                extra={"event": "regime_listener_removed"},
            )
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.unsubscribe: %s",
                exc,
                extra={"event": "regime_unsubscribe_error"},
            )
            raise

    def register_queue(self) -> RegimeQueue:
        """Return a thread-safe queue receiving regime change events.

        Args:
            None.

        Returns:
            Queue delivering :class:`RegimeSnapshot` entries.

        Raises:
            Exception: Propagated if queue registration fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.register_queue",
            extra={"event": "regime_register_queue"},
        )
        try:
            queue_ref: RegimeQueue = queue.SimpleQueue()
            with self._lock:
                self._queues.add(queue_ref)
            self._logger.info(
                "Condition met: regime_queue_registered",
                extra={"event": "regime_queue_registered"},
            )
            return queue_ref
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.register_queue: %s",
                exc,
                extra={"event": "regime_register_queue_error"},
            )
            raise

    def unregister_queue(self, queue_ref: RegimeQueue) -> None:
        """Stop delivering regime events to *queue_ref*.

        Args:
            queue_ref: Queue previously returned by :meth:`register_queue`.

        Returns:
            None.

        Raises:
            Exception: Propagated if deregistration fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.unregister_queue",
            extra={"event": "regime_unregister_queue"},
        )
        try:
            with self._lock:
                self._queues.discard(queue_ref)
            self._logger.info(
                "Condition met: regime_queue_removed",
                extra={"event": "regime_queue_removed"},
            )
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.unregister_queue: %s",
                exc,
                extra={"event": "regime_unregister_queue_error"},
            )
            raise

    def latest(self, limit: int = 5) -> list[RegimeSnapshot]:
        """Return the most recent regime snapshots up to *limit*.

        Args:
            limit: Maximum number of entries to fetch.

        Returns:
            List containing up to *limit* snapshots ordered oldest to newest.

        Raises:
            Exception: Propagated if retrieval fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.latest",
            extra={"event": "regime_latest"},
        )
        try:
            if limit <= 0:
                self._logger.info(
                    "Condition met: regime_latest_empty",
                    extra={"event": "regime_latest_empty"},
                )
                return []
            with self._lock:
                snapshots = list(self._history)[-limit:]
            self._logger.info(
                "Condition met: regime_latest_returned",
                extra={"event": "regime_latest_returned", "count": len(snapshots)},
            )
            return snapshots
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.latest: %s",
                exc,
                extra={"event": "regime_latest_error"},
            )
            raise

    def evaluate(
        self,
        symbol: str,
        indicators: Mapping[str, float | Sequence[float] | None],
        snapshot: Mapping[str, float | Sequence[float]] | None = None,
    ) -> RegimeSnapshot:
        """Evaluate the current regime for *symbol* using *indicators*.

        Args:
            symbol: Instrument identifier under evaluation.
            indicators: Indicator payload including price, volatility, ADX, and volume.
            snapshot: Optional fallback with cached price/volatility indicators.

        Returns:
            Fresh :class:`RegimeSnapshot` describing detected state.

        Raises:
            Exception: Propagated if evaluation fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.evaluate",
            extra={"event": "regime_evaluate_enter", "symbol": symbol},
        )
        try:
            params = self._params
            ema_fast = self._extract_float(indicators, ("ema_fast", "ema_12"))
            ema_slow = self._extract_float(indicators, ("ema_slow", "ema_26"))
            trend_score = self._extract_float(indicators, ("adx",))
            if trend_score is None:
                legacy_score = self._extract_float(indicators, ("trend_score",))
                if legacy_score is not None:
                    trend_score = (
                        legacy_score * 100.0 if 0 <= legacy_score <= 1 else legacy_score
                    )
            atr = self._extract_float(indicators, ("atr", "atr_14"))
            volume_ratio = self._extract_float(indicators, ("volume_ratio",))
            iv_rank = self._extract_float(indicators, ("iv_rank", "iv_percentile"))
            realized_vol = self._extract_float(
                indicators,
                (
                    "realized_volatility",
                    "historical_volatility",
                    "realized_vol",
                    "rv",
                ),
            )
            price = self._extract_float(indicators, ("price", "close", "ltp"))
            price_series = self._extract_series(
                indicators,
                (
                    "price_series",
                    "close_series",
                    "price_history",
                    "close_history",
                ),
            )
            event_signal = self._extract_float(
                indicators, ("event_score", "event_flag")
            )
            if snapshot is not None:
                if ema_fast is None:
                    ema_fast = self._snapshot_float(
                        snapshot,
                        ("ema_fast", "ema_12", "fast_ema"),
                    )
                if ema_slow is None:
                    ema_slow = self._snapshot_float(
                        snapshot,
                        ("ema_slow", "ema_26", "slow_ema"),
                    )
                if trend_score is None:
                    trend_score = self._snapshot_float(snapshot, ("adx",))
                    if trend_score is None:
                        legacy_score = self._snapshot_float(
                            snapshot, ("trend_score", "trend_strength")
                        )
                        if legacy_score is not None:
                            trend_score = (
                                legacy_score * 100.0
                                if 0 <= legacy_score <= 1
                                else legacy_score
                            )
                if volume_ratio is None:
                    volume_ratio = self._snapshot_float(
                        snapshot,
                        ("volume_ratio", "volume_zscore", "vol_ratio"),
                    )
                if atr is None:
                    atr = self._snapshot_float(snapshot, ("atr", "atr_14", "atr_21"))
                if iv_rank is None:
                    iv_rank = self._snapshot_float(
                        snapshot,
                        ("iv_rank", "iv_percentile", "ivr"),
                    )
                if realized_vol is None:
                    realized_vol = self._snapshot_float(
                        snapshot,
                        (
                            "realized_volatility",
                            "historical_volatility",
                            "realized_vol",
                            "rv",
                        ),
                    )
                if price is None:
                    price = self._snapshot_float(
                        snapshot,
                        ("price", "close", "ltp"),
                    )
                if not price_series:
                    price_series = self._snapshot_series(
                        snapshot,
                        (
                            "price_series",
                            "close_series",
                            "price_history",
                            "close_history",
                        ),
                    )
                if event_signal is None:
                    event_signal = self._snapshot_float(
                        snapshot,
                        ("event_score", "event_flag", "event_signal"),
                    )
            # Invalid physical values cannot become quiet-range evidence.
            atr = atr if atr is not None and atr > 0 else None
            price = price if price is not None and price > 0 else None
            ema_fast = ema_fast if ema_fast is not None and ema_fast > 0 else None
            ema_slow = ema_slow if ema_slow is not None and ema_slow > 0 else None
            volume_ratio = (
                volume_ratio if volume_ratio is not None and volume_ratio >= 0 else None
            )
            event_signal = (
                event_signal
                if event_signal is not None and 0 <= event_signal <= 1
                else None
            )
            effective_atr = atr
            verified_bars = self._extract_float(
                indicators, ("verified_completed_bars",)
            )
            evidence_at = self._extract_float(indicators, ("completed_bar_timestamp",))
            if (
                verified_bars is not None
                and verified_bars >= 6
                and evidence_at is not None
                and evidence_at > 0
                and atr is not None
                and price is not None
                and math.isfinite(params.atr_reference_index_level)
                and params.atr_reference_index_level > 0
            ):
                # Never weaken the existing point-based volatility protection.
                effective_atr = max(atr, atr * params.atr_reference_index_level / price)
            price_momentum = self._price_momentum(price, price_series)
            regime, confidence, reason, volatility_risk = self._classify(
                params,
                ema_fast=ema_fast,
                ema_slow=ema_slow,
                trend_score=trend_score,
                atr=effective_atr,
                volume_ratio=volume_ratio,
                iv_rank=iv_rank,
                event_signal=event_signal,
                price_momentum=price_momentum,
                realized_vol=realized_vol,
            )
            futures_policy = (
                futures_regime_enabled()
                and indicators.get("futures_regime_requested") == 1.0
            )
            adjustments = self._build_adjustments(regime)
            adjustments["volatility_risk_confidence"] = volatility_risk
            adjustments["effective_atr_reference_points"] = effective_atr
            adjustments["completed_reference_price"] = price
            adjustments["intrabar_event_move_points"] = (
                min(
                    params.atr_event_threshold,
                    params.atr_event_threshold
                    * price
                    / params.atr_reference_index_level,
                )
                if price is not None and params.atr_reference_index_level > 0
                else params.atr_event_threshold
            )
            # Derive the structural candidate from completed 30-bar evidence.
            # Admission remains the canonical manager's responsibility.
            efficiency = self._extract_float(
                indicators, ("local_30bar_directional_efficiency",)
            )
            displacement = self._extract_float(
                indicators, ("local_30bar_displacement_atr",)
            )
            crossings = self._extract_float(
                indicators, ("local_30bar_center_crossings",)
            )
            adx = self._normalise_adx(trend_score)
            candidate = None
            broader_candidate = None
            broad_efficiency = self._extract_float(
                indicators, ("broader_60bar_directional_efficiency",)
            )
            broad_displacement = self._extract_float(
                indicators, ("broader_60bar_displacement_atr",)
            )
            broader_side = None
            # Exploratory structural prior, matching the existing range
            # research's 0.35 efficiency and 1.5 ATR broad-trend boundaries.
            # This is separate from the local regime and grants no entry permission.
            if (
                verified_bars is not None
                and verified_bars >= 60
                and evidence_at is not None
                and evidence_at > 0
                and broad_efficiency is not None
                and 0.35 < broad_efficiency <= 1
                and broad_displacement is not None
                and abs(broad_displacement) >= 1.5
            ):
                broader_side = "CE" if broad_displacement > 0 else "PE"
            # Preserve the v1 intermediate-ADX diagnostic. V2 additionally
            # separates directional structure from the VOLATILE risk overlay.
            if (
                regime in {"unknown", "volatile"}
                and verified_bars is not None
                and verified_bars >= 30
                and evidence_at is not None
                and evidence_at > 0
                and adx is not None
                and effective_atr is not None
                and (
                    (
                        regime == "unknown"
                        and params.adx_chop_threshold < adx < params.adx_trend_threshold
                        and effective_atr < params.atr_volatile_threshold
                    )
                    or (
                        regime == "volatile"
                        and adx > params.adx_chop_threshold
                        and 0 < effective_atr < params.atr_event_threshold
                    )
                )
                and efficiency is not None
                and 0 <= efficiency <= 1
                and displacement is not None
                and crossings is not None
            ):
                if (
                    regime == "unknown"
                    and efficiency <= 0.25
                    and abs(displacement)
                    <= (
                        3.0
                        if self._structural_policy != "baseline"
                        and range_vwap_local_replay_enabled()
                        else 1.5
                    )
                    and crossings >= 3
                ):
                    candidate = "RANGE"
                elif (
                    efficiency >= 0.60
                    and abs(displacement) >= 2.0
                    and ema_fast is not None
                    and ema_slow is not None
                    and (ema_fast - ema_slow) * displacement > 0
                ):
                    candidate = "TREND"
                broader_candidate = candidate
                if regime == "volatile":
                    candidate = None
                # V2 retains the original local candidates, adding only a
                # distinct research hypothesis for aligned broader/local trends.
                # A local range remains RANGE even inside a broader trend.
                if (
                    broader_candidate is None
                    and broader_side is not None
                    and broad_displacement is not None
                    and efficiency >= 0.35
                    and abs(displacement) >= 1.0
                    and displacement * broad_displacement > 0
                    and ema_fast is not None
                    and ema_slow is not None
                    and (ema_fast - ema_slow) * displacement > 0
                ):
                    broader_candidate = "TREND"
            adjustments["shadow_transition_candidate"] = candidate
            adjustments["shadow_transition_candidate_v2"] = broader_candidate
            adjustments["shadow_broader_trend_side"] = broader_side
            adjustments["structural_selection_policy"] = self._structural_policy
            # The manager still requires adjacent completed observations
            # and rechecks the independent risk veto before any entry.
            if (
                not futures_policy
                and self._structural_policy != "baseline"
                and broader_candidate in {"TREND", "RANGE"}
                and evidence_at is not None
                and evidence_at % 60 == 0
                and 60 <= time.time() - evidence_at <= 180
            ):
                baseline_regime = regime
                baseline_confidence = confidence
                baseline_size = cast(float, adjustments["sizing_multiplier"])
                baseline_blocks = cast(list[str], adjustments["blocklist"])
                if baseline_regime == "volatile":
                    # Preserve even a low configured raw-volatility veto.
                    volatility_risk = max(volatility_risk, baseline_confidence)
                regime = broader_candidate.lower()
                # One unit of structural evidence on the existing score scale;
                # this is a rule confidence, not a calibrated probability.
                confidence = max(confidence, 0.72 if regime == "trend" else 0.63)
                reason = (
                    "structural_live_v2"
                    if self._structural_policy == "production_v2"
                    else "structural_research_v2"
                )
                selected = self._build_adjustments(regime)
                selected["sizing_multiplier"] = min(
                    baseline_size, cast(float, selected["sizing_multiplier"])
                )
                selected["blocklist"] = sorted(
                    set(baseline_blocks) | set(cast(list[str], selected["blocklist"]))
                )
                adjustments.update(selected)
                adjustments["volatility_risk_confidence"] = volatility_risk
                adjustments["research_baseline_regime"] = baseline_regime
                adjustments["research_baseline_confidence"] = baseline_confidence
            if futures_policy:
                adjustments["structural_selection_policy"] = "futures_led"
                adjustments["spot_baseline_regime"] = regime
                # A relative score can win against weak alternatives without
                # a measured hazard. Keep its sizing ceiling, not its label
                # confidence as a fabricated independent volatility reserve.
                spot_below_threshold = self._below_volatility_threshold(
                    regime, volatility_risk, price_momentum, params
                )
                if spot_below_threshold or regime not in {
                    "event",
                    "volatile",
                    "low_activity",
                }:
                    spot_size = cast(float, adjustments["sizing_multiplier"])
                    if price is None or effective_atr is None:
                        adjustments["futures_structure_status"] = (
                            "spot_reference_missing"
                        )
                        regime, confidence, reason, future_risk, side = (
                            "unknown",
                            0.0,
                            "spot_safety_reference_unavailable",
                            0.0,
                            None,
                        )
                    else:
                        regime, confidence, reason, future_risk, side = (
                            self._classify_futures(
                                indicators,
                                params,
                                evidence_at,
                                require_structure=spot_below_threshold,
                                allow_quiet_range=(
                                    volatility_risk == 0.0 and not spot_below_threshold
                                ),
                                diagnostics=adjustments,
                            )
                        )
                    if regime == "volatile":
                        confidence = max(confidence, volatility_risk)
                    selected = self._build_adjustments(regime)
                    if (
                        future_risk > 0
                        or adjustments.get("futures_relative_volatility") is True
                    ) and reason == "futures_vwap_structure":
                        cap = self._build_adjustments("volatile")
                        spot_size = min(
                            spot_size, cast(float, cap["sizing_multiplier"])
                        )
                    selected["sizing_multiplier"] = min(
                        spot_size, cast(float, selected["sizing_multiplier"])
                    )
                    adjustments.update(selected)
                    adjustments["volatility_risk_confidence"] = max(
                        volatility_risk, future_risk
                    )
                    adjustments["futures_structure_side"] = side
                elif (
                    regime == "low_activity"
                    and price is not None
                    and effective_atr is not None
                ):
                    # Keep the existing descriptive spot label. Independently
                    # check paired futures data and hazards rather than treat
                    # a quiet spot label as a missing-market-data veto.
                    _, future_confidence, _, future_risk, _ = self._classify_futures(
                        indicators,
                        params,
                        evidence_at,
                        diagnostics=adjustments,
                        allow_quiet_range=False,
                    )
                    if adjustments.get("futures_context_hazard") is True:
                        adjustments["volatility_risk_confidence"] = max(
                            volatility_risk, future_risk, future_confidence
                        )
                for key in (
                    "regime_vwap",
                    "regime_vwap_slope_atr",
                    "verified_completed_bars",
                    "local_25bar_directional_efficiency",
                    "local_25bar_displacement_atr",
                    "local_25bar_center_crossings",
                    "local_30bar_directional_efficiency",
                    "local_30bar_displacement_atr",
                    "local_30bar_center_crossings",
                ):
                    adjustments[f"future_{key}"] = self._extract_float(
                        indicators, (f"future_{key}",)
                    )
            # Research-only: large displacement can compensate for moderate
            # efficiency, but cannot override direction or safety evidence.
            if regime == "unknown":
                continuation_side = None
                if (
                    adx is None
                    or effective_atr is None
                    or price is None
                    or ema_fast is None
                    or ema_slow is None
                ):
                    continuation_status = "insufficient_regime_features"
                elif (
                    verified_bars is None
                    or verified_bars < 30
                    or evidence_at is None
                    or evidence_at % 60 != 0
                    or not 60 <= time.time() - evidence_at <= 180
                    or efficiency is None
                    or not 0 <= efficiency <= 1
                    or displacement is None
                    or crossings is None
                    or crossings < 0
                    or snapshot is not None
                ):
                    continuation_status = "structural_evidence_incomplete"
                elif (
                    reason != "range_evidence_unverified"
                    or not params.adx_chop_threshold < adx < params.adx_trend_threshold
                    or effective_atr >= params.atr_volatile_threshold
                    or volatility_risk > 0
                    or efficiency < 0.35
                    or abs(displacement) < 3.0
                    or crossings > 2
                ):
                    continuation_status = "directional_structure_ambiguous"
                elif (ema_fast - ema_slow) * displacement <= 0:
                    continuation_status = "structural_direction_conflict"
                else:
                    continuation_status = "structural_continuation_candidate"
                    continuation_side = "CE" if displacement > 0 else "PE"
                adjustments["shadow_continuation_status"] = continuation_status
                adjustments["shadow_continuation_side"] = continuation_side
            # Evaluation time is not the identity of the underlying evidence.
            for key in (
                "completed_bar_timestamp",
                "verified_completed_bars",
                "opening_adx_warmup_bars",
                "volume_ratio",
                "atr_bps",
                "broader_60bar_displacement_bps",
                "broader_60bar_displacement_atr",
                "broader_60bar_directional_efficiency",
                "local_30bar_directional_efficiency",
                "local_30bar_displacement_atr",
                "local_30bar_center_crossings",
            ):
                if key in indicators:
                    adjustments[key] = self._extract_float(indicators, (key,))
            display_regime = adjustments.get("display_regime")
            snapshot_obj = RegimeSnapshot(
                symbol=symbol,
                regime=regime,
                confidence=confidence,
                reason=reason,
                updated_at=time.time(),
                adjustments=adjustments,
            )
            self._logger.debug(
                "Computed regime features",
                extra={
                    "event": "regime_features",
                    "symbol": symbol,
                    "regime": regime,
                    "display_regime": display_regime,
                    "confidence": confidence,
                    "trend_score": trend_score,
                    "atr": atr,
                    "volume_ratio": volume_ratio,
                    "iv_rank": iv_rank,
                    "realized_vol": realized_vol,
                    "price_momentum": price_momentum,
                },
            )
            previous = self._record_snapshot(snapshot_obj)
            if previous is None or previous.regime != regime:
                self._logger.info(
                    "Condition met: regime_changed",
                    extra={
                        "event": "regime_changed",
                        "symbol": symbol,
                        "from": getattr(previous, "regime", "none"),
                        "to": regime,
                        "display_regime": display_regime,
                        "confidence": confidence,
                    },
                )
            else:
                self._logger.debug(
                    "Condition met: regime_unchanged",
                    extra={
                        "event": "regime_unchanged",
                        "symbol": symbol,
                        "regime": regime,
                        "display_regime": display_regime,
                    },
                )
            return snapshot_obj
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.evaluate: %s",
                exc,
                extra={"event": "regime_evaluate_error", "symbol": symbol},
            )
            raise

    def get_snapshot(self, symbol: str) -> RegimeSnapshot | None:
        """Return cached regime snapshot for *symbol*.

        Args: symbol. Returns: snapshot. Raises: None.
        """
        self._logger.debug(
            "Entered MarketRegimeDetector.get_snapshot",
            extra={"event": "regime_get_snapshot", "symbol": symbol},
        )
        try:
            with self._lock:
                return self._state.get(symbol)
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.get_snapshot: %s",
                exc,
                extra={"event": "regime_get_snapshot_error", "symbol": symbol},
                exc_info=exc,
            )
            return None

    def get_latest_snapshot(self) -> RegimeSnapshot | None:
        """Args: none; Returns: latest regime snapshot; Raises: none."""
        try:
            with self._lock:
                if not self._history:
                    return None
                return self._history[-1]
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in MarketRegimeDetector.get_latest_snapshot: %s", exc
            )
            return None

    def ingest_tick(self, tick: Mapping[str, object]) -> RegimeSnapshot | None:
        """Process *tick* payloads and emit regime snapshots when available.

        Args:
            tick: Market data update containing either direct regime values or
                indicator fields required for evaluation.

        Returns:
            RegimeSnapshot | None: Snapshot emitted after processing or ``None``
            when insufficient data is provided.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector.ingest_tick",
            extra={"event": "regime_ingest_tick"},
        )
        try:
            symbol = self._tick_symbol(tick)
            if not symbol:
                self._logger.debug(
                    "Condition met: regime_tick_missing_symbol",
                    extra={"event": "regime_tick_missing_symbol"},
                )
                return None

            snapshot_payload = tick.get("regime_snapshot")
            if isinstance(snapshot_payload, Mapping):
                snapshot = self._snapshot_from_payload(symbol, snapshot_payload)
                if snapshot is None:
                    return None
                self._record_snapshot(snapshot)
                return snapshot

            direct_snapshot = self._snapshot_from_payload(symbol, tick)
            if direct_snapshot is not None:
                self._record_snapshot(direct_snapshot)
                return direct_snapshot

            indicators = self._extract_indicators_from_tick(tick)
            if not indicators:
                self._logger.debug(
                    "Condition met: regime_tick_insufficient_features",
                    extra={
                        "event": "regime_tick_insufficient_features",
                        "symbol": symbol,
                    },
                )
                return None
            # Price-only quote ticks do not establish a market regime. Treating
            # them as range evidence can overwrite a genuine trend and suppress
            # breakout setups while the price feed itself remains healthy.
            regime_keys = (
                "trend_score",
                "adx",
                "atr",
                "volume_ratio",
                "event_score",
                "event_flag",
                "realized_volatility",
                "historical_volatility",
                "price_series",
                "close_series",
            )
            if not any(indicators.get(key) is not None for key in regime_keys):
                self._logger.debug(
                    "REGIME_TICK_INSUFFICIENT_EVIDENCE symbol=%s", symbol
                )
                return None
            previous = self.get_snapshot(symbol)
            reference: Dict[str, float | Sequence[float]] | None = None
            if previous is not None and isinstance(previous.adjustments, Mapping):
                reference_candidates: Dict[str, float | Sequence[float]] = {}
                for key in ("price", "close", "ltp"):
                    raw_value = previous.adjustments.get(key)
                    if raw_value is None:
                        continue
                    coerced = self._coerce_indicator_value(raw_value)
                    if coerced is not None:
                        reference_candidates[key] = coerced
                if reference_candidates:
                    reference = reference_candidates
            snapshot = self.evaluate(symbol, indicators, snapshot=reference)
            return snapshot
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector.ingest_tick: %s",
                exc,
                extra={"event": "regime_ingest_tick_error"},
                exc_info=exc,
            )
            return None

    def _snapshot_from_payload(
        self, symbol: str, payload: Mapping[str, object]
    ) -> RegimeSnapshot | None:
        """Return snapshot parsed from *payload* when regime data exists.

        Args:
            symbol: Symbol identifier extracted from the tick.
            payload: Mapping containing potential regime fields.

        Returns:
            RegimeSnapshot | None: Parsed snapshot or ``None`` when missing.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector._snapshot_from_payload",
            extra={"event": "regime_snapshot_from_payload", "symbol": symbol},
        )
        try:
            regime = payload.get("regime")
            confidence_value = payload.get("confidence")
            if not isinstance(regime, str) or not regime:
                return None
            confidence = MarketRegimeDetector._coerce_float(confidence_value)
            if confidence is None:
                return None
            reason = str(payload.get("reason") or "tick_update")
            updated_raw = payload.get("updated_at")
            updated_at = time.time()
            coerced_updated = MarketRegimeDetector._coerce_float(updated_raw)
            if updated_raw is not None:
                if coerced_updated is None:
                    return None
                updated_at = coerced_updated
            adjustments: Dict[str, object] = {}
            raw_adjustments = payload.get("adjustments")
            if isinstance(raw_adjustments, Mapping):
                adjustments = dict(raw_adjustments)
            snapshot = RegimeSnapshot(
                symbol=symbol,
                regime=regime,
                confidence=confidence,
                reason=reason,
                updated_at=updated_at,
                adjustments=adjustments,
            )
            self._logger.debug(
                "Condition met: regime_snapshot_from_tick",
                extra={
                    "event": "regime_snapshot_from_tick",
                    "symbol": symbol,
                    "regime": regime,
                    "confidence": confidence,
                },
            )
            return snapshot
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector._snapshot_from_payload: %s",
                exc,
                extra={"event": "regime_snapshot_from_payload_error", "symbol": symbol},
                exc_info=exc,
            )
            return None

    def _extract_indicators_from_tick(
        self, tick: Mapping[str, object]
    ) -> Dict[str, float | Sequence[float] | None]:
        """Extract indicator fields from raw *tick* payloads.

        Args:
            tick: Raw market data update.

        Returns:
            Dict[str, float | Sequence[float] | None]: Indicator payload passed to
            :meth:`evaluate` or an empty mapping when unavailable.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector._extract_indicators_from_tick",
            extra={"event": "regime_extract_indicators"},
        )
        indicators: Dict[str, float | Sequence[float] | None] = {}
        try:
            indicator_keys = (
                "trend_score",
                "adx",
                "atr",
                "volume_ratio",
                "iv_rank",
                "event_score",
                "event_flag",
                "realized_volatility",
                "historical_volatility",
                "price",
                "close",
                "ltp",
                "price_series",
                "close_series",
            )
            for key in indicator_keys:
                if key not in tick:
                    continue
                value = tick.get(key)
                if value is None:
                    indicators[key] = None
                    continue
                if isinstance(value, bool) and key != "event_flag":
                    continue
                coerced = self._coerce_indicator_value(value)
                if coerced is not None:
                    indicators[key] = coerced
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector._extract_indicators_from_tick: %s",
                exc,
                extra={"event": "regime_extract_indicators_error"},
                exc_info=exc,
            )
            return {}
        return indicators

    @staticmethod
    def _coerce_indicator_value(
        value: object,
    ) -> float | tuple[float, ...] | None:
        """Normalise *value* into scalar or sequence indicator payloads.

        Args:
            value: Raw indicator value extracted from ticks or snapshots.

        Returns:
            Either a ``float`` or tuple of ``float`` values when conversion is
            successful. ``None`` is returned when coercion is not possible.

        Raises:
            None.
        """

        if value is None:
            return None
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            return float(value) if math.isfinite(value) else None
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            normalised: list[float] = []
            for item in value:
                if isinstance(item, bool):
                    return None
                number = MarketRegimeDetector._coerce_float(item)
                if number is None:
                    return None
                normalised.append(number)
            return tuple(normalised)
        return MarketRegimeDetector._coerce_float(value)

    @staticmethod
    def _tick_symbol(tick: Mapping[str, object]) -> str:
        """Return symbol identifier from *tick* payload.

        Args:
            tick: Raw market data update.

        Returns:
            str: Normalised symbol string or an empty string when absent.

        Raises:
            None.
        """

        try:
            symbol_candidate = tick.get("symbol") or tick.get("tradingsymbol")
            if symbol_candidate is None:
                return ""
            return str(symbol_candidate).strip()
        except Exception:
            return ""

    def _record_snapshot(self, snapshot: RegimeSnapshot) -> RegimeSnapshot | None:
        """Persist *snapshot* and broadcast when regime changes.

        Args:
            snapshot: Snapshot to persist and fan-out.

        Returns:
            Previously stored snapshot for the same symbol when present.

        Raises:
            Exception: Propagated if persistence fails.
        """

        self._logger.debug(
            "Entered MarketRegimeDetector._record_snapshot",
            extra={"event": "regime_record_enter", "symbol": snapshot.symbol},
        )
        previous: RegimeSnapshot | None = None
        try:
            with self._lock:
                previous = self._state.get(snapshot.symbol)
                self._state[snapshot.symbol] = snapshot
                self._history.append(snapshot)
                listeners = list(self._listeners)
                queues = list(self._queues)
            regime_changed = previous is None or previous.regime != snapshot.regime
            try:
                METRICS.update_regime_confidence(
                    regime=snapshot.regime,
                    confidence=snapshot.confidence,
                    now=snapshot.updated_at,
                )
            except Exception as exc:  # noqa: BLE001 - metrics safety
                self._logger.error(
                    "Failure in regime confidence metric publish: %s",
                    exc,
                    extra={"event": "regime_confidence_metric_error"},
                )
            if regime_changed:
                try:
                    METRICS.record_regime_change(
                        regime=snapshot.regime,
                        confidence=snapshot.confidence,
                        event_id=f"{snapshot.symbol}:{snapshot.updated_at:.6f}",
                        now=snapshot.updated_at,
                    )
                except Exception as exc:  # noqa: BLE001 - metrics safety
                    self._logger.error(
                        "Failure in regime metrics publish: %s",
                        exc,
                        extra={"event": "regime_metric_failure"},
                    )
            for listener in listeners:
                try:
                    listener(snapshot)
                except Exception as exc:  # noqa: BLE001 - defensive
                    self._logger.error(
                        "Failure in regime listener: %s",
                        exc,
                        extra={
                            "event": "regime_listener_failure",
                            "symbol": snapshot.symbol,
                            "listener": getattr(listener, "__name__", str(listener)),
                        },
                    )
            for queue_ref in queues:
                try:
                    queue_ref.put(snapshot)
                except Exception as exc:  # noqa: BLE001 - defensive
                    self._logger.error(
                        "Failure in regime queue delivery: %s",
                        exc,
                        extra={
                            "event": "regime_queue_failure",
                            "symbol": snapshot.symbol,
                        },
                    )
            return previous
        except Exception as exc:  # noqa: BLE001 - defensive
            self._logger.error(
                "Failure in MarketRegimeDetector._record_snapshot: %s",
                exc,
                extra={"event": "regime_record_error", "symbol": snapshot.symbol},
            )
            raise

    @staticmethod
    def _aggregate_components(
        components: Sequence[tuple[float, str]],
        *,
        default_reason: str,
    ) -> tuple[float, str]:
        """Return aggregate score and dominant reason for *components*.

        Args:
            components: Sequence of ``(score, reason)`` tuples to aggregate.
            default_reason: Fallback reason when no component has signal.

        Returns:
            Tuple of ``(score, reason)`` for downstream classification logic.

        Raises:
            None.
        """

        if not components:
            return 0.0, default_reason
        positive_scores = [max(0.0, value) for value, _ in components]
        score = sum(positive_scores) / len(components)
        top_value, top_reason = max(components, key=lambda item: item[0])
        if top_value <= 0.0:
            top_reason = default_reason
        return max(0.0, score), top_reason

    def _compute_feature_scores(
        self,
        params: RegimeParameters,
        *,
        adx: float | None,
        realized_vol: float | None,
        volume_ratio: float | None,
        price_momentum: float | None,
        event_signal: float | None,
    ) -> tuple[Dict[str, float], Dict[str, str]]:
        """Return weighted scores describing the likelihood of each regime.

        Args:
            params: Tunable thresholds guiding the classification logic.
            adx: Average directional index or normalised trend score.
            realized_vol: Realised volatility expressed as percent or ratio.
            volume_ratio: Relative volume metric compared to average activity.
            price_momentum: Normalised price momentum derived from prices.
            event_signal: Optional external event score between 0 and 1.

        Returns:
            Tuple containing score and reason mappings keyed by regime label.

        Raises:
            None.
        """

        adx_norm = self._normalise_adx(adx)
        realized_pct = self._normalise_vol(realized_vol)
        volume = float(volume_ratio) if volume_ratio is not None else None
        momentum = abs(price_momentum) if price_momentum is not None else None

        event_components: list[tuple[float, str]] = []
        if event_signal is not None:
            strength = max(0.0, float(event_signal) - params.event_signal_threshold)
            if strength > 0.0:
                event_components.append((0.8 + strength, "event_signal"))
        if (
            momentum is not None
            and volume is not None
            and realized_pct is not None
            and (
                momentum >= params.price_momentum_event
                or realized_pct >= params.realized_vol_event_threshold
            )
        ):
            momentum_ratio = momentum / max(params.price_momentum_event, 1e-6)
            volume_ratio_norm = min(
                1.0, volume / max(params.volume_event_multiple, 1e-6)
            )
            realized_ratio = realized_pct / max(
                params.realized_vol_event_threshold, 1e-6
            )
            combo = (
                0.45 * momentum_ratio + 0.3 * volume_ratio_norm + 0.25 * realized_ratio
            )
            if combo > 0.0:
                event_components.append((combo, "momentum_volume_realized"))
        event_score, event_reason = self._aggregate_components(
            event_components, default_reason="insufficient_event_features"
        )

        volatile_components: list[tuple[float, str]] = []
        if realized_pct is not None:
            volatile_components.append(
                (
                    realized_pct / max(params.realized_vol_volatile_threshold, 1e-6),
                    "realized_vol_high",
                )
            )
        if momentum is not None:
            volatile_components.append(
                (
                    momentum
                    / max(
                        params.price_momentum_volatile,
                        params.price_momentum_trend,
                        1e-6,
                    ),
                    "momentum_spike",
                )
            )
        # Participation is not price volatility. Only price-based features
        # contribute to the independent volatility score.
        volatile_score, volatile_reason = self._aggregate_components(
            volatile_components, default_reason="insufficient_volatility_features"
        )

        trend_components: list[tuple[float, str]] = []
        if adx_norm is not None:
            spread = max(params.adx_trend_threshold - params.adx_chop_threshold, 1.0)
            trend_components.append(
                (
                    max(0.0, (adx_norm - params.adx_chop_threshold) / spread),
                    "adx_trending",
                )
            )
        if momentum is not None:
            trend_components.append(
                (
                    momentum / max(params.price_momentum_trend, 1e-6),
                    "momentum_trending",
                )
            )
        if volume is not None and volume >= 1.0:
            trend_components.append(
                (
                    volume / max(params.volume_trend_multiple, 1e-6),
                    "volume_confirmation",
                )
            )
        trend_score, trend_reason = self._aggregate_components(
            trend_components, default_reason="insufficient_trend_features"
        )

        range_components: list[tuple[float, str]] = []
        if adx_norm is not None and params.adx_trend_threshold > 0:
            range_components.append(
                (
                    max(
                        0.0,
                        (params.adx_trend_threshold - adx_norm)
                        / max(params.adx_trend_threshold, 1e-6),
                    ),
                    "adx_low",
                )
            )
        if realized_pct is not None and params.realized_vol_calm_threshold > 0:
            range_components.append(
                (
                    max(
                        0.0,
                        (params.realized_vol_calm_threshold - realized_pct)
                        / max(params.realized_vol_calm_threshold, 1e-6),
                    ),
                    "realized_vol_calm",
                )
            )
        if momentum is not None and params.price_momentum_range > 0:
            range_components.append(
                (
                    max(
                        0.0,
                        (params.price_momentum_range - momentum)
                        / max(params.price_momentum_range, 1e-6),
                    ),
                    "momentum_flat",
                )
            )
        if volume is not None:
            calm_multiple = max(params.calm_volume_multiple, 0.1)
            range_components.append(
                (
                    max(0.0, (calm_multiple - volume) / calm_multiple),
                    "volume_calm",
                )
            )
        range_score, range_reason = self._aggregate_components(
            range_components, default_reason="insufficient_range_features"
        )

        scores = {
            "event": max(0.0, event_score),
            "volatile": max(0.0, volatile_score),
            "trend": max(0.0, trend_score),
            "range": max(0.0, range_score),
        }
        reasons = {
            "event": event_reason,
            "volatile": volatile_reason,
            "trend": trend_reason,
            "range": range_reason,
        }
        return scores, reasons

    @staticmethod
    def _below_volatility_threshold(
        regime: str,
        risk: float,
        momentum: float | None,
        params: RegimeParameters,
    ) -> bool:
        """Distinguish a relative winner from a verified price hazard."""
        # ATR and realized volatility independently set risk when breached.
        # Check momentum directly too, since a quiet realized-volatility
        # component can dilute its score in the feature average.
        return (
            regime == "volatile"
            and risk == 0.0
            and momentum is not None
            and abs(momentum) < params.price_momentum_volatile
        )

    def _classify_futures(
        self,
        indicators: Mapping[str, float | Sequence[float] | None],
        params: RegimeParameters,
        evidence_at: float | None,
        *,
        diagnostics: Dict[str, object],
        require_structure: bool = False,
        allow_quiet_range: bool = False,
    ) -> tuple[str, float, str, float, str | None]:
        """Classify aligned futures, keeping its own independent hazard veto."""
        price = self._extract_float(indicators, ("future_price",))
        atr = self._extract_float(indicators, ("future_atr",))
        bars = self._extract_float(indicators, ("future_verified_completed_bars",))
        fast = self._extract_float(indicators, ("future_ema_fast",))
        slow = self._extract_float(indicators, ("future_ema_slow",))
        volume = self._extract_float(indicators, ("volume_ratio",))
        history = self._extract_series(indicators, ("future_price_series",))
        if (
            evidence_at is None
            or evidence_at % 60 != 0
            or not 60 <= time.time() - evidence_at <= 180
            or self._extract_float(indicators, ("future_completed_bar_timestamp",))
            != evidence_at
            or bars is None
            or bars < 15
            or price is None
            or price <= 0
            or atr is None
            or atr <= 0
            or len(history) < 2
            or volume is None
            or volume < 0
        ):
            diagnostics["futures_structure_status"] = "paired_evidence_unavailable"
            return "unknown", 0.0, "futures_evidence_unavailable", 0.0, None
        momentum = self._price_momentum(price, history)
        diagnostics["futures_context_data_ready"] = bool(
            volume > 0 and momentum is not None and math.isfinite(momentum)
        )
        effective_atr = max(atr, atr * params.atr_reference_index_level / price)
        regime, confidence, reason, risk = self._classify(
            params,
            ema_fast=fast if fast is not None and fast > 0 else None,
            ema_slow=slow if slow is not None and slow > 0 else None,
            trend_score=self._extract_float(indicators, ("future_adx",)),
            atr=effective_atr,
            volume_ratio=volume,
            iv_rank=None,
            event_signal=None,
            price_momentum=momentum,
            realized_vol=None,
        )
        relative_volatility = self._below_volatility_threshold(
            regime, risk, momentum, params
        )
        diagnostics["futures_relative_volatility"] = relative_volatility
        # Record an independent hazard assessment even when the eventual
        # context classification is ambiguous or quiet. Event risk can be
        # encoded by the event reason with a zero volatility reserve.
        diagnostics["futures_context_hazard"] = bool(
            regime == "event"
            or (regime == "volatile" and not relative_volatility)
            or risk > 0
            or momentum is None
            or not math.isfinite(momentum)
            or not math.isfinite(effective_atr)
            or not math.isfinite(risk)
            or effective_atr >= params.atr_volatile_threshold
            or abs(momentum) >= params.price_momentum_volatile
        )
        if relative_volatility:
            require_structure = True
        elif regime in {"event", "volatile", "low_activity"} or risk > 0:
            diagnostics["futures_structure_status"] = "safety_regime_preempts_structure"
            if require_structure and risk > 0 and regime in {"trend", "range"}:
                # A stronger directional score must not mask a real futures
                # hazard while resolving an inconclusive spot observation.
                return "volatile", risk, "futures_price_hazard", risk, None
            return regime, confidence, f"futures_{reason}", risk, None
        # _classify already resolves genuinely LOW_ACTIVITY and price hazards.
        # In V3, a positive traded-volume observation with a fully proven range
        # and zero independent spot/futures reserve is a RANGE, even when its
        # relative volume is below the calm floor. The classification is not
        # entry permission: strategy-local reclaim volume, liquidity, risk and
        # completed-bar confirmation still apply. Legacy policy and any
        # reserved hazard keep the previous participation floor.
        candidate = self._futures_structure_candidate(
            indicators,
            params,
            evidence_at,
            diagnostics,
        )
        quiet_range = (
            candidate is not None
            and candidate[0] == "range"
            and futures_quiet_range_enabled()
            and allow_quiet_range
            and risk == 0.0
            and not relative_volatility
            and 0 < volume < params.calm_volume_multiple
        )
        if candidate is not None and (
            candidate[0] == "trend"
            or volume >= params.calm_volume_multiple
            or quiet_range
        ):
            regime, side = candidate
            confidence = 0.72 if regime == "trend" else 0.63
            if quiet_range:
                diagnostics["futures_structure_status"] = "range_quiet_traded"
            return regime, confidence, "futures_vwap_structure", risk, side
        if candidate is not None and candidate[0] == "range":
            diagnostics["futures_structure_status"] = "range_volume_below_floor"
        if require_structure:
            return "unknown", 0.0, "futures_structure_unconfirmed", risk, None
        return regime, confidence, f"futures_{reason}", risk, None

    def _futures_structure_candidate(
        self,
        indicators: Mapping[str, float | Sequence[float] | None],
        params: RegimeParameters,
        evidence_at: float,
        diagnostics: Dict[str, object],
    ) -> tuple[str, str | None] | None:
        """Test a causal futures VWAP/structure hypothesis, not an ADX cutoff."""

        def feature(key: str) -> float | None:
            return self._extract_float(indicators, (f"future_{key}",))

        bars = feature("verified_completed_bars")
        atr = feature("atr")
        price = feature("price")
        fast = feature("ema_fast")
        slow = feature("ema_slow")
        structural_v3 = futures_structure_v3_enabled()
        opening_25 = structural_v3 or futures_opening_25_replay_enabled()
        window = 25 if bars is not None and bars < 30 and opening_25 else 30
        efficiency = feature(f"local_{window}bar_directional_efficiency")
        displacement = feature(f"local_{window}bar_displacement_atr")
        crossings = feature(f"local_{window}bar_center_crossings")
        vwap = feature("regime_vwap")
        slope = feature("regime_vwap_slope_atr")
        momentum = self._price_momentum(
            price, self._extract_series(indicators, ("future_price_series",))
        )
        if (
            feature("completed_bar_timestamp") != evidence_at
            or bars is None
            or bars < window
            or price is None
            or price <= 0
            or atr is None
            or atr <= 0
            or momentum is None
            or fast is None
            or slow is None
            or min(fast, slow) <= 0
            or efficiency is None
            or not 0 <= efficiency <= 1
            or displacement is None
            or crossings is None
            or crossings < 0
            or vwap is None
            or vwap <= 0
            or slope is None
        ):
            diagnostics["futures_structure_status"] = "structure_evidence_unavailable"
            return None
        if (
            atr >= params.atr_volatile_threshold
            or atr * params.atr_reference_index_level / price
            >= params.atr_volatile_threshold
            or abs(momentum) >= params.price_momentum_volatile
        ):
            diagnostics["futures_structure_status"] = "structure_price_hazard"
            return None
        # Coherent directional structure is the admission evidence. Center
        # crossings and absolute slope size are descriptive: requiring both
        # adds arbitrary vetoes to an otherwise confirmed trend.
        # VWAP direction and price location corroborate the same trend.
        # A pullback can briefly reverse either observation; require one
        # VWAP corroboration, not both, after structure and EMA agree.
        # A larger normalized move can compensate for modest path noise,
        # but not for weak displacement, opposing direction or missing evidence.
        min_efficiency = 0.30 if structural_v3 and abs(displacement) >= 3.0 else 0.35
        trend_checks = (
            ("efficiency", efficiency >= min_efficiency),
            ("displacement", abs(displacement) >= 2.0),
            (
                "vwap_direction",
                slope * displacement > 0 or (price - vwap) * displacement > 0,
            ),
            ("ema_direction", (fast - slow) * displacement > 0),
        )
        # Rolling VWAP slope corroborates TREND direction. A completed range
        # path is already proven by low efficiency, bounded displacement and
        # repeated centre crossings; requiring a nearly flat five-minute VWAP
        # collapsed those sessions to UNKNOWN / range_evidence_unverified.
        # Missing VWAP or slope still fails closed above.
        range_checks = (
            ("window", window == 30),
            ("efficiency", efficiency <= 0.25),
            ("displacement", abs(displacement) <= 3.0),
            ("center_crossings", crossings >= 3),
        )
        trend_failures = tuple(name for name, passed in trend_checks if not passed)
        range_failures = tuple(name for name, passed in range_checks if not passed)
        diagnostics["futures_trend_failures"] = trend_failures
        diagnostics["futures_range_failures"] = range_failures
        # Confirmed TREND wins first. Historical centre crossings cannot keep
        # RANGE after a directional breakout or the price-hazard veto above.
        if not trend_failures:
            diagnostics["futures_structure_status"] = "trend"
            return "trend", "CE" if displacement > 0 else "PE"
        if not range_failures:
            diagnostics["futures_structure_status"] = "range"
            return "range", None
        diagnostics["futures_structure_status"] = "structure_ambiguous"
        return None

    def _classify(
        self,
        params: RegimeParameters,
        *,
        ema_fast: float | None,
        ema_slow: float | None,
        trend_score: float | None,
        atr: float | None,
        volume_ratio: float | None,
        iv_rank: float | None,
        event_signal: float | None,
        price_momentum: float | None,
        realized_vol: float | None,
    ) -> tuple[str, float, str, float]:
        """Return the regime and independent volatility hazard confidence.

        Args:
            params: Tunable thresholds guiding the classification logic.
            ema_fast: Fast EMA value when available.
            ema_slow: Slow EMA value when available.
            trend_score: Trend or momentum indicator score (e.g. ADX).
            atr: Average true range value for volatility measurement.
            volume_ratio: Relative volume metric compared to average.
            iv_rank: Implied volatility rank or percentile.
            event_signal: Optional event score normalised between 0 and 1.
            price_momentum: Normalised price momentum derived from recent data.
            realized_vol: Realised volatility expressed as a percentage.

        Returns:
            Tuple describing the detected regime, its confidence, and reason.

        Raises:
            None.
        """

        # A missing observation is not evidence of a sideways market. Keep
        # UNKNOWN fail-closed rather than manufacturing a RANGE classification.
        if (
            trend_score is None
            and (ema_fast is None or ema_slow is None)
            and atr is None
            and volume_ratio is None
            and event_signal is None
            and price_momentum is None
            and realized_vol is None
        ):
            return "unknown", 0.0, "insufficient_regime_features", 0.0

        scores, reasons = self._compute_feature_scores(
            params,
            adx=trend_score,
            realized_vol=realized_vol,
            volume_ratio=volume_ratio,
            price_momentum=price_momentum,
            event_signal=event_signal,
        )
        realized_pct = self._normalise_vol(realized_vol)
        adx_norm = self._normalise_adx(trend_score)
        volume = float(volume_ratio) if volume_ratio is not None else None
        momentum = abs(price_momentum) if price_momentum is not None else None

        if (
            iv_rank is not None
            and realized_pct is not None
            and (iv_rank - realized_pct) >= params.iv_realized_gap_event
        ):
            confidence = min(1.0, 0.75 + (iv_rank - realized_pct) / 120.0)
            return "event", round(confidence, 4), "iv_realized_gap", 0.0

        if event_signal is not None and event_signal >= params.event_signal_threshold:
            confidence = min(
                1.0,
                0.75 + (event_signal - params.event_signal_threshold) * 0.25,
            )
            return "event", round(confidence, 4), "event_signal_triggered", 0.0

        if atr is not None and atr >= params.atr_event_threshold:
            confidence = min(1.0, 0.75 + (atr - params.atr_event_threshold) / 60.0)
            return "event", round(confidence, 4), "atr_event_threshold", 0.0

        if (
            (volume is not None and volume >= params.volume_event_multiple)
            and momentum is not None
            and realized_pct is not None
            and (
                momentum >= params.price_momentum_event
                or realized_pct >= params.realized_vol_event_threshold
            )
        ):
            confidence = min(
                1.0,
                0.72
                + min(
                    scores.get("event", 0.0)
                    + momentum / max(params.price_momentum_event, 1e-6),
                    2.5,
                )
                * 0.12,
            )
            return "event", round(confidence, 4), "volume_price_spike", 0.0

        if scores.get("event", 0.0) >= 1.0:
            confidence = min(1.0, 0.72 + min(scores["event"], 2.5) * 0.12)
            return "event", round(confidence, 4), reasons["event"], 0.0

        volatile_score = scores.get("volatile", 0.0)
        if atr is not None and atr >= params.atr_volatile_threshold:
            boost = 1.0 + max(0.0, atr - params.atr_volatile_threshold) / max(
                params.atr_volatile_threshold, 1.0
            )
            volatile_score = max(volatile_score, boost)
            reasons["volatile"] = "atr_above_volatile"
        elif (
            realized_pct is not None
            and realized_pct >= params.realized_vol_volatile_threshold
        ):
            volatile_score = max(
                volatile_score,
                realized_pct / max(params.realized_vol_volatile_threshold, 1e-6),
            )
            reasons["volatile"] = "realized_vol_high"

        trend_score_value = scores.get("trend", 0.0)
        if (
            adx_norm is not None
            and adx_norm >= params.adx_trend_threshold
            and momentum is not None
            and momentum >= params.price_momentum_range
        ):
            trend_score_value = max(
                trend_score_value,
                (adx_norm / max(params.adx_trend_threshold, 1e-6))
                + momentum / max(params.price_momentum_trend, 1e-6),
            )
            reasons["trend"] = "adx_momentum_alignment"
        elif (
            ema_fast is not None
            and ema_slow is not None
            and ema_slow != 0.0
            and abs((ema_fast - ema_slow) / abs(ema_slow)) >= params.ema_ratio_trend
        ):
            trend_score_value = max(
                trend_score_value,
                abs((ema_fast - ema_slow) / abs(ema_slow))
                / max(params.ema_ratio_trend, 1e-6),
            )
            reasons["trend"] = "ema_divergence"

        # Volume is corroboration, not evidence of directional movement.
        trend_proven = bool(
            (adx_norm is not None and adx_norm >= params.adx_trend_threshold)
            or (momentum is not None and momentum >= params.price_momentum_trend)
            or (
                ema_fast is not None
                and ema_slow is not None
                and ema_slow > 0
                and abs(ema_fast - ema_slow) / ema_slow >= params.ema_ratio_trend
            )
        )
        if not trend_proven:
            trend_score_value = 0.0

        range_score_value = scores.get("range", 0.0)
        if (
            atr is not None
            and atr <= params.atr_range_threshold
            and adx_norm is not None
            and adx_norm <= params.adx_chop_threshold
        ):
            range_score_value = max(range_score_value, 1.0)
            reasons["range"] = "atr_within_range"

        # Quiet tape is not automatically a tradeable mean-reverting range.
        # Require contemporaneous volume, trend and momentum corroboration.
        if (
            volume is not None
            and 0.0 <= volume < params.calm_volume_multiple
            and adx_norm is not None
            and adx_norm <= params.adx_chop_threshold
            and momentum is not None
            and momentum < params.price_momentum_range
            and volatile_score < 1.0
            and trend_score_value < 1.0
            and (
                realized_pct is None
                or realized_pct < params.realized_vol_calm_threshold
            )
        ):
            return "low_activity", 0.65, "low_volume_flat_trend_confirmed", 0.0

        scored = {
            "volatile": volatile_score,
            "trend": trend_score_value,
            "range": max(range_score_value, 0.3),
        }
        regime = max(scored, key=lambda name: scored.get(name, 0.0))
        # Absolute ATR and quiet volume alone never prove a tradeable range.
        # Demand low ADX plus independent flat price history or converged EMAs;
        # an unproven range must not suppress trend-entry strategies.
        ema_flat = bool(
            ema_fast is not None
            and ema_slow is not None
            and ema_slow != 0
            and abs((ema_fast - ema_slow) / abs(ema_slow)) < params.ema_ratio_flat
        )
        range_proven = bool(
            adx_norm is not None
            and adx_norm <= params.adx_chop_threshold
            and (
                (momentum is not None and momentum < params.price_momentum_range)
                or ema_flat
            )
        )
        if regime == "range" and not range_proven:
            return "unknown", 0.0, "range_evidence_unverified", 0.0
        reason = reasons.get(regime, "insufficient_features")

        base_confidence = {"volatile": 0.62, "trend": 0.6, "range": 0.55}
        multiplier = {"volatile": 0.12, "trend": 0.12, "range": 0.08}
        intensity = min(max(scored.get(regime, 0.0), 0.0), 3.0)
        confidence = base_confidence[regime] + intensity * multiplier[regime]
        confidence = min(1.0, confidence)
        volatility_risk = (
            round(min(1.0, 0.62 + 0.12 * min(volatile_score, 3.0)), 4)
            if volatile_score >= 1.0
            else 0.0
        )
        return regime, round(confidence, 4), reason, volatility_risk

    @staticmethod
    def _extract_float(
        indicators: Mapping[str, float | Sequence[float] | None],
        keys: Iterable[str],
    ) -> float | None:
        """Return the first numeric indicator among *keys* if present.

        Args:
            indicators: Mapping of indicator names to numeric payloads.
            keys: Ordered sequence of keys inspected for numeric values.

        Returns:
            Optional float extracted from the indicators.

        Raises:
            None.
        """

        for key in keys:
            value = indicators.get(key)
            if isinstance(value, bool):
                if key == "event_flag":
                    return float(value)
                continue
            if isinstance(value, (int, float)) and math.isfinite(value):
                return float(value)
            if isinstance(value, Sequence) and value:
                head = value[0]
                if (
                    isinstance(head, (int, float))
                    and not isinstance(head, bool)
                    and math.isfinite(head)
                ):
                    return float(head)
        return None

    @staticmethod
    def _extract_series(
        indicators: Mapping[str, float | Sequence[float] | None],
        keys: Iterable[str],
    ) -> list[float]:
        """Return numeric series from *indicators* for the first matching key.

        Args:
            indicators: Mapping of indicator names to numeric payloads.
            keys: Ordered sequence of keys inspected for series data.

        Returns:
            List of floats extracted from the indicators.

        Raises:
            None.
        """

        for key in keys:
            value = indicators.get(key)
            if isinstance(value, Sequence):
                if value and all(
                    isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    and math.isfinite(item)
                    and item > 0
                    for item in value
                ):
                    return [float(item) for item in value]
        return []

    @staticmethod
    def _coerce_float(value: object | None) -> float | None:
        """Return ``float(value)`` when *value* is numeric.

        Args:
            value: Potential numeric value.

        Returns:
            Optional float produced from *value*.

        Raises:
            None.
        """

        if value is None:
            return None
        if isinstance(value, bool):
            return None
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _snapshot_float(
        snapshot: Mapping[str, object],
        keys: Iterable[str],
    ) -> float | None:
        """Extract optional float from *snapshot* using ordered *keys*.

        Args:
            snapshot: Mapping containing cached numeric values.
            keys: Sequence of candidate keys inspected for numeric payloads.

        Returns:
            Optional float parsed from the snapshot mapping.

        Raises:
            None.
        """

        for key in keys:
            value = snapshot.get(key)
            if value is None:
                continue
            coerced = MarketRegimeDetector._coerce_float(cast(object, value))
            if coerced is not None:
                return coerced
        return None

    @staticmethod
    def _snapshot_series(
        snapshot: Mapping[str, object],
        keys: Iterable[str],
    ) -> list[float]:
        """Extract numeric series from *snapshot* when available.

        Args:
            snapshot: Mapping containing cached numeric values.
            keys: Candidate keys referencing list-like payloads.

        Returns:
            List of floats extracted from the snapshot or empty list when missing.

        Raises:
            None.
        """

        for key in keys:
            value = snapshot.get(key)
            if isinstance(value, Sequence):
                if value and all(
                    isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    and math.isfinite(item)
                    and item > 0
                    for item in value
                ):
                    return [float(item) for item in value]
        return []

    @staticmethod
    def _price_momentum(price: float | None, history: Sequence[float]) -> float | None:
        """Return normalised price momentum using *history* and optional *price*.

        Args:
            price: Latest traded price when available.
            history: Sequence of recent prices ordered oldest to newest.

        Returns:
            Optional float representing percentage change (0.0 == flat).

        Raises:
            None.
        """

        data = [float(value) for value in history if isinstance(value, (int, float))]
        if price is not None:
            data.append(float(price))
        if len(data) < 2:
            return None
        start = data[0]
        end = data[-1]
        if start == 0:
            return None
        return (end - start) / abs(start)

    @staticmethod
    def _normalise_adx(value: float | None) -> float | None:
        """Validate ADX in its canonical 0-100 domain.

        Args:
            value: Canonical ADX measurement on a 0-100 scale.

        Returns:
            Normalised ADX value on a 0-100 scale or ``None`` when invalid.

        Raises:
            None.
        """

        if value is None:
            return None
        adx_value = float(value)
        return adx_value if math.isfinite(adx_value) and 0 <= adx_value <= 100 else None

    @staticmethod
    def _normalise_vol(value: float | None) -> float | None:
        """Return volatility in percentage terms regardless of the input scale.

        Args:
            value: Raw volatility metric (e.g. 0.25 or 25).

        Returns:
            Float in percentage terms suitable for comparisons or ``None``.

        Raises:
            None.
        """

        if value is None:
            return None
        vol = float(value)
        if not math.isfinite(vol) or vol < 0:
            return None
        if vol <= 1.0:
            return vol * 100.0
        return vol

    def _build_adjustments(self, regime: str) -> Dict[str, object]:
        """Return sizing and bias adjustments for *regime*.

        Args:
            regime: Regime label returned by :meth:`evaluate`.

        Returns:
            Mapping with sizing multiplier, bias, and blocklist guidance.

        Raises:
            None.
        """

        sizer = RegimeSizer(
            trend_mult=app_settings.REGIME_TREND_SIZING_MULT,
            range_mult=app_settings.REGIME_RANGE_SIZING_MULT,
            volatile_mult=app_settings.REGIME_VOLATILE_SIZING_MULT,
            event_mult=app_settings.REGIME_EVENT_SIZING_MULT,
        )
        multipliers = {
            RegimeType.TREND: sizer.apply_regime_adjustment(1.0, RegimeType.TREND),
            RegimeType.RANGE: sizer.apply_regime_adjustment(1.0, RegimeType.RANGE),
            RegimeType.VOLATILE: sizer.apply_regime_adjustment(
                1.0, RegimeType.VOLATILE
            ),
            RegimeType.EVENT: sizer.apply_regime_adjustment(1.0, RegimeType.EVENT),
            RegimeType.UNKNOWN: sizer.apply_regime_adjustment(1.0, RegimeType.UNKNOWN),
        }
        mapping: Dict[str, Dict[str, object]] = {
            "trend": {
                "bias": "trend",
                "sizing_multiplier": multipliers[RegimeType.TREND],
                "blocklist": ["mean_reversion"],
                "display_regime": "trending",
            },
            "range": {
                "bias": "neutral",
                "sizing_multiplier": multipliers[RegimeType.RANGE],
                "blocklist": ["breakout"],
                "display_regime": "ranging",
            },
            "low_activity": {
                "bias": "protect",
                "sizing_multiplier": min(
                    multipliers[RegimeType.RANGE],
                    multipliers[RegimeType.VOLATILE],
                ),
                "blocklist": ["breakout", "mean_reversion", "scalper"],
                "display_regime": "low activity",
            },
            "volatile": {
                "bias": "volatility",
                "sizing_multiplier": multipliers[RegimeType.VOLATILE],
                "blocklist": ["mean_reversion", "scalper"],
                "display_regime": "volatile",
            },
            "event": {
                "bias": "protect",
                "sizing_multiplier": multipliers[RegimeType.EVENT],
                "blocklist": ["trend_follow", "mean_reversion"],
                "display_regime": "event-driven",
            },
        }
        base = mapping.get(
            regime,
            {
                "bias": "neutral",
                "sizing_multiplier": multipliers[RegimeType.UNKNOWN],
                "blocklist": [],
                "display_regime": "unknown",
            },
        )
        return dict(base)


__all__ = [
    "MarketRegimeDetector",
    "RegimeParameters",
    "RegimeSnapshot",
    "classify_runner_regime",
]
