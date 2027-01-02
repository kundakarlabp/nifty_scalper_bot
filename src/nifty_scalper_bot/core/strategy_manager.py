# fmt: off
# ruff: noqa: E501,I001,F841,E701,E702
# mypy: ignore-errors
"""Strategy arbitration and performance telemetry manager.

Runtime role:
- Publish recheck deadlines for temporary OrderFlow holds and pending SMC proof.
  A deadline conveys no approval. Every evaluation must earn fresh confirmation.
- Evaluates strategies using prepared DataHub/ActiveContractBasket context.
- Propagates selected option/futures context to strategy code.
- Must not select contracts or call broker instruments.
- Raw regime safety denials block option signals even in adaptive mode;
  adaptive weighting is applied only after the canonical regime gate passes.
  Preserve one gate decision's raw/stable evidence through final admission.
  Pass that context to the guarded directional VOLATILE VWAP route.
  Broker-free guarded UNKNOWN evaluation is scoped to VWAPPro retest proof;
  context votes, canonical raw labels and the final execution recheck survive.
  Valid paired safety context allows native strategy evaluation independent of labels.
  Context-only VWAP uses its own strong directional and executable native proof.
  Age joint direction evidence by the older participating quote.
  Preserve the runner book for denied research without a quote pull. Freeze
  the same cached option book separately for range-breakout research.
  Share shadow metadata extraction across allowed and denied contexts.
  Preserve atomic gate denials and simultaneous routing checks in research-only
  observations, with unevaluated stages explicit; never synthesize permission.
  Forward canonical context-only denial and independent intrabar safety status.
  Preserve paired futures readiness/hazard and decision-time bar age for audits.
  Evaluate a local premium watch during raw TREND confirmation without order permission.
  Preserve a separately labelled same-horizon direction watch when the
  session location conflicts; it never authorizes an executable bias.
  Read-only range observations share one selected-basket path across
  canonical and strategy-level regime denials. Persist early canonical veto
  decisions for trace-matched runner attribution without changing admission.
  Supply SMC with the live decision time before it emits a trigger vote.
Preserve per-strategy rejection evidence through the combiner and sample
  pre-invocation regime/direction denials through the same bounded no-vote path.
- pop_pending_futures_gap_reasons drains coalesced strategy gap observations
  for runner-owned history recovery, including when another strategy emits.
- get_regime_hard_block_count exposes the existing cumulative option-evaluation
  safety vetoes for accurate, read-only runner interval summaries.
- can_evaluate_verified_reversal exposes an opt-in evaluation-only capability;
  actual reversal admission remains owned by the verified range vote contract
  in either the guarded live pilot or the isolated research replay.
- Release a fresh Range VWAP reservation only when this evaluation proves
  it did not forward that setup to the runner.
- _derive_context_direction applies an ATR-scaled floor to EMA spreads and
  records cumulative session VWAP slope as session_bias, separate from
  EMA9/21 current_structure. Reliable horizon disagreement is not missing
  data and is not an automatic TRANSITION; LIVE stays fail-closed unless an
  isolated replay research candidate is explicitly enabled. Unavailable EMA
  structure is not a new hard blocker when location and session bias agree.
- Context snapshots retain actual same-contract market time and quote VWAP.
  Log the source evidence and unresolved reasons on direction state changes.
  Attach the same arbitration pair to sampled research rejections.

Direction-authority invariant:
- OPTION PREMIUM DATA MUST NEVER AUTHORIZE UNDERLYING DIRECTION.
- Only fresh NIFTY spot/futures context may authorize CE/PE direction.
- _context_snapshot_fresh rejects non-finite or future-dated underlying ticks;
  direction observations reject non-finite source confidence and age;
  the same bounded freshness rule is used before arbitrating spot/futures.
- Direction, freshness age and source are one atomic observation.
  Expose source freshness independently of executable directional availability;
  discard option-local confidence aliases before reconstructing underlying proof.
  Never reclassify a source's explicit unresolved decision from a reduced snapshot.
  Reversal persistence counts distinct increasing market timestamps; only fresh
  source candidates can assert an underlying reversal transition.
- Fresh spot/futures disagreement fails closed; source order never breaks ties.
- The final option combiner gate independently revalidates direction alignment.
- SMC-only independent confirmation cannot veto a separately confirmed VWAP
  trigger on the same underlying side; opposing context still fails closed.
- Trend VWAP may stand on its verified completed retest/rebreak and executable
  ask proof only when fresh OrderFlow explicitly confirms non-opposition. Missing, stale, unready, or held OrderFlow
  remains fail-closed, and fresh opposing flow still vetoes. SMC and ORB
  keep their independent-confirmation contracts. reclaim_structure taxonomy
  is unchanged.
- A verified range reversal may stand alone when other same-side triggers
  cannot satisfy the underlying direction contract. Carry explicit neutral-range
  provenance to the runner without inventing an underlying directional bias.
- Bounded research parity and sampled no-vote telemetry never authorize entry.
- Install the existing live-safety guard only after this module defines its
  complete manager class, independent of package import order."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import typing as t
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite, sqrt
from statistics import mean, pstdev

from nifty_scalper_bot.config import settings as app_settings
from nifty_scalper_bot.config.env_utils import parse_float_env
from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.strategy_taxonomy import (
    canonical_signal_family,
    canonical_strategy_role,
    normalize_strategy_name,
    horizon_disagreement_research_enabled,
    range_vwap_entry_enabled,
    strategy_regime_eligible,
    guarded_vwap_pilot_policy_enabled,
    regime_context_only_live_enabled,
)
from nifty_scalper_bot.core.active_basket import active_contract_selection_from_basket
from nifty_scalper_bot.core.adaptive_calibration import (
    AdaptiveParameterStore,
    WalkForwardOptimizer,
)
from nifty_scalper_bot.core.market_regime import RegimeSnapshot
from nifty_scalper_bot.core.market_regime_manager import MarketRegimeManager, RegimeDecision
from nifty_scalper_bot.core.option_volume_diagnostics import describe_option_volume_evidence
from nifty_scalper_bot.core.research_observability import (
    project_range_watch_quote,
    record_early_trend_setup_watch,
    record_regime_denial_sample,
    structural_ambiguity_watch_eligible,
    record_strategy_rejection_sample,
)
from nifty_scalper_bot.core.strategy_live_safety import apply_patches as _apply_strategy_live_safety
from nifty_scalper_bot.core.strategy_vote_policy import (
    independent_same_side_confirmation,
    partition_votes,
    range_legacy_context_mismatch_only,
    verified_range_vwap_reversal,
)
from nifty_scalper_bot.core.smc_flow_confirmation import SustainedSMCFlow
from nifty_scalper_bot.core.underlying_direction import (
    UnderlyingDirectionObservation,
    UnderlyingDirectionState,
    arbitrate_underlying_direction,
)
from nifty_scalper_bot.infra.metrics import METRICS
from nifty_scalper_bot.risk.cost_model import evaluate_net_reward_risk
from nifty_scalper_bot.instruments.active_contracts import canonical_nifty_future_symbol
from nifty_scalper_bot.strategies.elite_strategies.base_elite import EliteStrategy
from nifty_scalper_bot.strategies.elite_strategies.range_vwap_reclaim import (
    has_ist_session_anchor,
)
from nifty_scalper_bot.strategies.entry_evidence import infer_option_side
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage, transition_setup
from nifty_scalper_bot.core.strategy_context_builder import (
    build_strategy_history_context,
)
from nifty_scalper_bot.core.strategy_context_fast_path import (
    CONTEXT_SKIP_LOG_INTERVAL_SECONDS,
    _generate_context_only,
)
from nifty_scalper_bot.strategies.signal_generator import Signal
from nifty_scalper_bot.strategies.signal_generator import (
    StrategyManager as _BaseStrategyManager,
)
from nifty_scalper_bot.utils.logging import get_logger, log_state_change, log_throttled
from nifty_scalper_bot.utils.symbols import normalize_symbol
from nifty_scalper_bot.execution.readiness import HistoryReadinessPolicy, quote_timestamp_quality_allows_hard_readiness
from nifty_scalper_bot.execution.quote_readiness import resolve_tick_age_seconds

log = get_logger(__name__)


def classify_symbol_role(symbol: str) -> str:
    """Classify symbols for strategy routing."""
    s = normalize_symbol(str(symbol or ""))
    u = s.upper()
    if u in {"NSE:NIFTY", "NIFTY", "NSE:NIFTY50", "NIFTY50"}:
        return "spot_context"
    if u.startswith("NFO:NIFTY") and u.endswith("FUT"):
        return "futures_context"
    if u.startswith("NFO:NIFTY") and (u.endswith("CE") or u.endswith("PE")):
        return "tradable_option"
    return "unknown"


def _safe_float_value(value: t.Any) -> float | None:
    try:
        if value is None:
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _context_snapshot_fresh(
    ctx: t.Mapping[str, t.Any], *, max_age_seconds: float, now_ts: float
) -> bool:
    """Only valid non-future underlying timestamps may prove freshness."""
    if ctx.get("context_market_time_valid") is False:
        return False
    raw_tick_ts_ms = ctx.get("last_tick_ts_ms")
    if raw_tick_ts_ms not in (None, "", 0, 0.0):
        try:
            tick_ts_ms = float(raw_tick_ts_ms)
        except (TypeError, ValueError, OverflowError):
            return False
        # A future real tick cannot be rescued by cached quote-age or a
        # different fallback timestamp.
        if not isfinite(tick_ts_ms) or tick_ts_ms <= 0 or tick_ts_ms > now_ts * 1000.0:
            return False
        if tick_ts_ms > 10_000_000_000:
            return now_ts - tick_ts_ms / 1000.0 <= max_age_seconds
    age_seconds = resolve_tick_age_seconds(ctx)
    if age_seconds is not None:
        return isfinite(age_seconds) and 0.0 <= age_seconds <= max_age_seconds
    try:
        ts = float(ctx.get("timestamp") or ctx.get("context_timestamp_epoch") or 0.0)
    except (TypeError, ValueError, OverflowError):
        return False
    return isfinite(ts) and ts > 0 and 0.0 <= now_ts - ts <= max_age_seconds


def _normalise_ohlcv_bars(bars: t.Any) -> list[dict[str, float]]:
    normalised: list[dict[str, float]] = []
    rows: t.Iterable[t.Any]
    if bars is None:
        rows = []
    elif hasattr(bars, "tail") and hasattr(bars, "to_dict"):
        try:
            rows = bars.tail(100).to_dict("records")
        except Exception as exc:  # noqa: BLE001 - malformed provider data is non-fatal
            log.debug(
                "SMC_OHLCV_NORMALISE_DATAFRAME_FAILED error=%s",
                exc,
                extra={"event": "SMC_OHLCV_NORMALISE_DATAFRAME_FAILED", "error": str(exc)},
            )
            rows = []
    elif isinstance(bars, (list, tuple, deque)):
        rows = bars
    else:
        rows = []
    if not isinstance(rows, (list, tuple, deque)):
        rows = []
    for bar in rows:
        if not isinstance(bar, t.Mapping):
            continue
        if (
            bar.get("is_complete") is False
            or bar.get("is_provisional") is True
            or bar.get("provisional") is True
        ):
            continue
        raw_open = bar.get("open") if bar.get("open") is not None else bar.get("o")
        raw_high = bar.get("high") if bar.get("high") is not None else bar.get("h")
        raw_low = bar.get("low") if bar.get("low") is not None else bar.get("l")
        raw_close = bar.get("close") if bar.get("close") is not None else bar.get("c")
        raw_volume = bar.get("volume") if bar.get("volume") is not None else bar.get("v")
        open_v = _safe_float_value(raw_open)
        high_v = _safe_float_value(raw_high)
        low_v = _safe_float_value(raw_low)
        close_v = _safe_float_value(raw_close)
        volume_v = _safe_float_value(raw_volume)
        if open_v is None or high_v is None or low_v is None or close_v is None:
            continue
        if not all(isfinite(value) for value in (open_v, high_v, low_v, close_v)):
            continue
        if volume_v is not None and not isfinite(volume_v):
            continue
        result = {"open": open_v, "high": high_v, "low": low_v, "close": close_v, "volume": float(volume_v if volume_v is not None else 0.0)}
        # Preserve canonical completed-bar timestamps through both normalising
        # passes; OHLC alone cannot prove a structure feature follows its sweep.
        raw_ts = bar.get("bar_ts_epoch")
        if raw_ts is None:
            raw_ts = bar.get("timestamp") or bar.get("date")
        if isinstance(raw_ts, datetime):
            raw_ts = raw_ts.timestamp() if raw_ts.tzinfo is not None else None
        elif isinstance(raw_ts, str):
            try:
                parsed = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                raw_ts = parsed.timestamp() if parsed.tzinfo is not None else None
            except ValueError:
                raw_ts = None
        epoch = _safe_float_value(raw_ts)
        if epoch is not None and isfinite(epoch) and epoch > 1_000_000_000:
            result["bar_ts_epoch"] = epoch / 1000.0 if epoch > 1e12 else epoch
        normalised.append(result)
    return normalised


def _extract_option_strike(symbol: str) -> int | None:
    match = re.search(r"(\d{4,6})(CE|PE)$", str(symbol or "").strip().upper())
    return int(match.group(1)) if match else None


def _enrich_option_candidate_metadata(symbol: str, indicators: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    enriched = dict(indicators or {})
    symbol_norm = str(symbol or "").strip().upper()
    selected_ce = str(enriched.get("selected_ce") or "").strip().upper()
    selected_pe = str(enriched.get("selected_pe") or "").strip().upper()
    selected_same_side = selected_ce if symbol_norm.endswith("CE") else selected_pe if symbol_norm.endswith("PE") else ""
    selected_symbols = {selected_ce, selected_pe}
    selected_symbols.discard("")
    if enriched.get("is_selected_option") is None:
        enriched["is_selected_option"] = bool(symbol_norm in selected_symbols) if selected_symbols else False
    if enriched.get("strike_distance_from_atm") is None:
        symbol_strike = _extract_option_strike(symbol_norm)
        atm_strike = _safe_float_value(enriched.get("atm_strike"))
        if symbol_strike is not None and atm_strike is not None:
            enriched["strike_distance_from_atm"] = abs(float(symbol_strike) - atm_strike)
        else:
            selected_strike = _extract_option_strike(selected_same_side)
            if symbol_strike is not None and selected_strike is not None:
                enriched["strike_distance_from_atm"] = abs(float(symbol_strike) - float(selected_strike))
    return enriched


def resolve_canonical_vwap(indicators: t.Mapping[str, t.Any] | None) -> float | None:
    """Single VWAP authority for every strategy-layer consumer.

    Precedence is exchange/session cumulative VWAP first, then the rolling
    proxy. Direction gating, SMC enrichment and VWAPPro previously resolved in
    different orders and could classify the same snapshot in opposite
    directions. Returns None when no VWAP evidence exists — never the current
    price, which manufactures a reclaim out of nothing.
    """
    payload = indicators or {}
    for key in ("exchange_vwap", "session_vwap", "vwap"):
        value = _safe_float_value(payload.get(key))
        if value is not None and isfinite(value) and value > 0:
            return value
    return None


def _enrich_smc_pre_strategy(
    symbol: str,
    indicators: t.Mapping[str, t.Any],
    bars: t.Sequence[t.Mapping[str, t.Any]],
) -> dict[str, t.Any]:
    enriched = dict(indicators or {})
    ohlcv = _normalise_ohlcv_bars(bars)
    bar_count = len(ohlcv)
    if bar_count < 20:
        enriched.setdefault("smc_enrichment_bars", bar_count)
        return enriched

    window = 5
    scan_start = max(0, bar_count - 100)
    latest_high: float | None = None
    latest_low: float | None = None
    for idx in range(bar_count - 1 - window, scan_start - 1, -1):
        left = max(0, idx - window)
        right = min(bar_count, idx + window + 1)
        segment = ohlcv[left:right]
        candidate_high = ohlcv[idx]["high"]
        candidate_low = ohlcv[idx]["low"]
        if latest_high is None and candidate_high == max(item["high"] for item in segment):
            latest_high = candidate_high
        if latest_low is None and candidate_low == min(item["low"] for item in segment):
            latest_low = candidate_low
        if latest_high is not None and latest_low is not None:
            break

    latest = ohlcv[-1]
    previous = ohlcv[-2]
    recent_window = ohlcv[-5:]
    closes = [bar["close"] for bar in recent_window]
    def _latest_timestamp(matching: t.Iterable[dict[str, float]]) -> float | None:
        return max((bar["bar_ts_epoch"] for bar in matching if "bar_ts_epoch" in bar), default=None)
    symbol_side = "CE" if str(symbol).upper().endswith("CE") else "PE" if str(symbol).upper().endswith("PE") else ""
    direction_bias = str(enriched.get("direction_bias") or enriched.get("underlying_direction_bias") or "").upper()
    side = symbol_side if symbol_side in {"CE", "PE"} else direction_bias if direction_bias in {"CE", "PE"} else ""

    bos_side: str | None = None
    bos_ts_epoch: float | None = None
    bos_confirmed = False
    if latest_high is not None and any(close > latest_high for close in closes):
        if side in {"", "CE"}:
            bos_confirmed = True
            bos_side = "CE"
            bos_ts_epoch = _latest_timestamp(bar for bar in recent_window if bar["close"] > latest_high)
    if latest_low is not None and any(close < latest_low for close in closes):
        if side in {"", "PE"}:
            bos_confirmed = True
            bos_side = "PE"
            bos_ts_epoch = _latest_timestamp(bar for bar in recent_window if bar["close"] < latest_low)

    choch_side: str | None = None
    choch_ts_epoch: float | None = None
    choch_confirmed = False
    if direction_bias == "CE" and latest_low is not None and any(close < latest_low for close in closes):
        choch_confirmed = True
        choch_side = "PE"
        choch_ts_epoch = _latest_timestamp(bar for bar in recent_window if bar["close"] < latest_low)
    elif direction_bias == "PE" and latest_high is not None and any(close > latest_high for close in closes):
        choch_confirmed = True
        choch_side = "CE"
        choch_ts_epoch = _latest_timestamp(bar for bar in recent_window if bar["close"] > latest_high)

    premium_current = latest["close"]
    fallback_price = _safe_float_value(enriched.get("current_price") or enriched.get("ltp") or enriched.get("price"))
    if premium_current <= 0 and fallback_price is not None:
        premium_current = fallback_price
    premium_prev_close = previous["close"]
    premium_vwap = resolve_canonical_vwap(enriched)
    if premium_vwap is None:
        # The rolling proxy must not combine previous-session options with
        # today's VWAP. Missing bar timestamps cannot prove session isolation.
        same_session_bars: list[dict[str, float]] = []
        if all("bar_ts_epoch" in bar for bar in ohlcv):
            session_date = datetime.fromtimestamp(
                latest["bar_ts_epoch"], timezone.utc
            ).date()
            same_session_bars = [
                bar for bar in ohlcv
                if datetime.fromtimestamp(
                    bar["bar_ts_epoch"], timezone.utc
                ).date() == session_date
            ]
        if len(same_session_bars) >= 2:
            volume_sum = sum(max(0.0, bar["volume"]) for bar in same_session_bars)
            if volume_sum > 0:
                premium_vwap = sum(
                    ((bar["high"] + bar["low"] + bar["close"]) / 3.0)
                    * max(0.0, bar["volume"])
                    for bar in same_session_bars
                ) / volume_sum
        # No verified session-volume VWAP exists; never manufacture a reclaim.

    tolerance = max(abs(premium_current) * 0.003, 0.05)
    recent_bars = ohlcv[-5:]
    retest_matches: list[dict[str, float]] = []
    if latest_high is not None and side in {"", "CE"}:
        retest_matches = [bar for bar in recent_bars if abs(bar["low"] - latest_high) <= tolerance or abs(bar["close"] - latest_high) <= tolerance]
    if not retest_matches and latest_low is not None and side in {"", "PE"}:
        retest_matches = [bar for bar in recent_bars if abs(bar["high"] - latest_low) <= tolerance or abs(bar["close"] - latest_low) <= tolerance]
    if not retest_matches and premium_vwap is not None:
        retest_matches = [bar for bar in recent_bars if bar["low"] - tolerance <= premium_vwap <= bar["high"] + tolerance]
    retest_confirmed = bool(retest_matches)
    retest_ts_epoch = _latest_timestamp(retest_matches)

    current_body = abs(latest["close"] - latest["open"])
    previous_body = abs(previous["close"] - previous["open"])
    body_floor = max(current_body, 0.05)
    lower_wick = min(latest["open"], latest["close"]) - latest["low"]
    upper_wick = latest["high"] - max(latest["open"], latest["close"])
    bullish_reversal = bool(latest["close"] > latest["open"] and current_body >= previous_body and lower_wick >= 0.3 * body_floor)
    bearish_reversal = bool(latest["close"] < latest["open"] and current_body >= previous_body and upper_wick >= 0.3 * body_floor)
    premium_reclaim = bool(premium_vwap is not None and premium_prev_close < premium_vwap and premium_current >= premium_vwap)

    derived: dict[str, t.Any] = {
        "swing_high": latest_high,
        "swing_low": latest_low,
        "bos_confirmed": bos_confirmed,
        "bos_side": bos_side,
        "bos_ts_epoch": bos_ts_epoch,
        "choch_confirmed": choch_confirmed,
        "choch_side": choch_side,
        "choch_ts_epoch": choch_ts_epoch,
        "retest_confirmed": retest_confirmed,
        "retest_ts_epoch": retest_ts_epoch,
        "premium_current": premium_current,
        "premium_prev_close": premium_prev_close,
        "premium_vwap": premium_vwap,
        "premium_reclaim": premium_reclaim,
        "premium_reclaim_ts_epoch": latest.get("bar_ts_epoch") if premium_reclaim else None,
        "bullish_reversal": bullish_reversal,
        "bearish_reversal": bearish_reversal,
        "smc_enrichment_source": "strategy_manager_pre_strategy",
        # The manager generates option-OHLC BOS/CHOCH only when the provider
        # did not already supply a feature. Never overwrite its provenance.
        "smc_bos_source_domain": (
            "prepared_indicator_unverified"
            if indicators.get("bos_confirmed") is not None
            else "option_premium"
        ),
        "smc_choch_source_domain": (
            "prepared_indicator_unverified"
            if indicators.get("choch_confirmed") is not None
            else "option_premium"
        ),
        "smc_enrichment_bars": bar_count,
        "smc_enrichment_lookahead_safe": True,
    }
    # Upstream booleans may be from a different timeframe/provider; never
    # attach our derived bar timestamp to somebody else's event claim.
    timestamp_parent = {
        "bos_ts_epoch": "bos_confirmed",
        "choch_ts_epoch": "choch_confirmed",
        "retest_ts_epoch": "retest_confirmed",
        "premium_reclaim_ts_epoch": "premium_reclaim",
    }
    for key, value in derived.items():
        parent = timestamp_parent.get(key)
        if parent and indicators.get(parent) is not None:
            continue
        if enriched.get(key) is None:
            enriched[key] = value

    required = ("premium_reclaim", "bullish_reversal", "choch_confirmed", "bos_confirmed", "retest_confirmed")
    presence_ratio = sum(1 for name in required if enriched.get(name) is not None) / float(len(required))
    positive_features = [name for name in required if enriched.get(name) is True]
    positive_feature_count = len(positive_features)
    if enriched.get("feature_completeness") is None:
        enriched["feature_completeness"] = presence_ratio
    enriched["smc_feature_presence_ratio"] = presence_ratio
    enriched["smc_positive_feature_count"] = positive_feature_count
    enriched["smc_positive_features"] = positive_features
    log_throttled(
        log,
        f"smc_feature_enriched:{symbol}",
        "SMC_FEATURE_ENRICHED symbol=%s feature_completeness=%.3f presence_ratio=%.3f positive_feature_count=%s positive_features=%s swing_high=%s swing_low=%s premium_current=%s premium_vwap=%s premium_reclaim=%s bos_confirmed=%s choch_confirmed=%s retest_confirmed=%s",
        symbol,
        presence_ratio,
        presence_ratio,
        positive_feature_count,
        positive_features,
        enriched.get("swing_high"),
        enriched.get("swing_low"),
        enriched.get("premium_current"),
        enriched.get("premium_vwap"),
        enriched.get("premium_reclaim"),
        enriched.get("bos_confirmed"),
        enriched.get("choch_confirmed"),
        enriched.get("retest_confirmed"),
        interval_sec=30.0,
        level=logging.INFO,
        extra={"event": "SMC_FEATURE_ENRICHED", "symbol": symbol, "feature_completeness": presence_ratio, "presence_ratio": presence_ratio, "positive_feature_count": positive_feature_count, "positive_features": positive_features},
    )
    return enriched


@dataclass(frozen=True)
class StrategyNoSignalDecision:
    symbol: str
    eval_id: str | None
    final_block_reason: str | None
    category: str
    reason: str
    blocked_at: str
    no_vote_reason_counts: dict[str, int]
    strategy_reasons: dict[str, str]
    direction_bias: str | None
    underlying_direction_bias: str | None
    context_age_seconds: float | None
    trigger_vote_count: int
    context_vote_count: int
    selected_ce: str | None
    selected_pe: str | None
    trace_id: str | None = None
    created_ts: float = field(default_factory=time.time)
    flow_recheck_at: float | None = None


class StrategyInterface(ABC):
    """Define the standardised contract expected from all strategies."""

    name: str

    @abstractmethod
    def should_trade(self, market_state: t.Mapping[str, t.Any]) -> bool:
        """Decide whether the strategy should trade the current *market_state*.

        Args:
            market_state: Mapping describing the evaluated market environment.

        Returns:
            bool: ``True`` if the strategy wants to participate in the cycle.

        Raises:
            NotImplementedError: Raised when subclasses omit the override.
        """

        try:
            raise NotImplementedError("Concrete strategies must implement should_trade")
        except Exception as exc:  # noqa: BLE001 - intentional propagation
            log.error(
                "Failure in StrategyInterface.should_trade: %s",
                exc,
                exc_info=exc,
            )
            raise

    @abstractmethod
    def generate_signals(self, market_data: t.Mapping[str, t.Any]) -> list[Signal]:
        """Produce a list of signals for the provided *market_data* snapshot.

        Args:
            market_data: Mapping containing enriched indicator and price data.

        Returns:
            list[Signal]: Collection of generated trading signals.

        Raises:
            NotImplementedError: Raised when subclasses omit the override.
        """

        try:
            raise NotImplementedError(
                "Concrete strategies must implement generate_signals"
            )
        except Exception as exc:  # noqa: BLE001 - intentional propagation
            log.error(
                "Failure in StrategyInterface.generate_signals: %s",
                exc,
                exc_info=exc,
            )
            raise

    @abstractmethod
    def performance_metrics(
        self, trade_history: t.Sequence[t.Mapping[str, t.Any]]
    ) -> dict[str, float]:
        """Summarize strategy performance from *trade_history* metrics.

        Args:
            trade_history: Ordered trade snapshots with realised PnL values.

        Returns:
            dict[str, float]: Dictionary containing PnL, hit rate, Sharpe, drawdown.

        Raises:
            NotImplementedError: Raised when subclasses omit the override.
        """

        try:
            raise NotImplementedError(
                "Concrete strategies must implement performance_metrics"
            )
        except Exception as exc:  # noqa: BLE001 - intentional propagation
            log.error(
                "Failure in StrategyInterface.performance_metrics: %s",
                exc,
                exc_info=exc,
            )
            raise


class StrategyAdapter(StrategyInterface):
    """Bridge legacy strategy implementations to the registry contract."""

    def __init__(self, strategy: t.Any) -> None:
        """Initialise the adapter with the provided *strategy* instance.

        Args:
            strategy: Concrete strategy instance to bridge into the registry.

        Returns:
            None.

        Raises:
            ValueError: Raised when *strategy* is ``None``.
        """

        log.debug("Entered StrategyAdapter.__init__")
        try:
            if strategy is None:
                raise ValueError("StrategyAdapter requires a strategy instance")
            self._strategy = strategy
            self.name = getattr(strategy, "name", strategy.__class__.__name__)
        except Exception as exc:  # noqa: BLE001 - defensive logging
            log.error("Failure in StrategyAdapter.__init__: %s", exc, exc_info=exc)
            raise

    def should_trade(self, market_state: t.Mapping[str, t.Any]) -> bool:
        """Return readiness to trade using optional underlying hook.

        Args:
            market_state: Mapping describing the evaluated market environment.

        Returns:
            bool: ``True`` when the underlying strategy approves trading.

        Raises:
            None.
        """

        log.debug("Entered StrategyAdapter.should_trade")
        try:
            hook = getattr(self._strategy, "should_trade", None)
            if callable(hook):
                return bool(hook(market_state))
            return True
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error("Failure in StrategyAdapter.should_trade: %s", exc, exc_info=exc)
            return False

    def generate_signals(self, market_data: t.Mapping[str, t.Any]) -> list[Signal]:
        """Generate signals using either bulk or single-signal hooks.

        Args:
            market_data: Mapping containing enriched indicator and price data.

        Returns:
            list[Signal]: Generated signals filtered for validity.

        Raises:
            None.
        """

        log.debug("Entered StrategyAdapter.generate_signals")
        signals: list[Signal] = []
        try:
            multi_hook = getattr(self._strategy, "generate_signals", None)
            if callable(multi_hook):
                generated = multi_hook(market_data)
                if isinstance(generated, list):
                    return [
                        signal for signal in generated if isinstance(signal, Signal)
                    ]
            single_hook = getattr(self._strategy, "generate_signal", None)
            if callable(single_hook) and isinstance(market_data, t.Mapping):
                symbol_raw = market_data.get("symbol", "")
                symbol = str(symbol_raw) if symbol_raw is not None else ""
                indicators_raw = market_data.get("indicators", {})
                if isinstance(indicators_raw, t.Mapping):
                    indicators = dict(indicators_raw)
                else:
                    indicators = {}
                current_price_raw = market_data.get("current_price", 0.0)
                try:
                    current_price = float(current_price_raw)
                except Exception as price_exc:  # noqa: BLE001 - defensive cast
                    log.error(
                        "Failure casting current_price in "
                        "StrategyAdapter.generate_signals: %s",
                        price_exc,
                        exc_info=price_exc,
                    )
                    current_price = 0.0
                position = market_data.get("position")
                signal = single_hook(symbol, indicators, current_price, position)
                if isinstance(signal, Signal):
                    signals.append(signal)
            return signals
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error(
                "Failure in StrategyAdapter.generate_signals: %s",
                exc,
                exc_info=exc,
            )
            return []

    def performance_metrics(
        self, trade_history: t.Sequence[t.Mapping[str, t.Any]]
    ) -> dict[str, float]:
        """Return standardised performance metrics for *trade_history*.

        Args:
            trade_history: Sequence of trade metadata dictionaries.

        Returns:
            dict[str, float]: Dictionary with pnl, hit_rate, sharpe, drawdown.

        Raises:
            None.
        """

        log.debug("Entered StrategyAdapter.performance_metrics")
        try:
            hook = getattr(self._strategy, "performance_metrics", None)
            if callable(hook):
                result = hook(trade_history)
                if isinstance(result, dict):
                    return result
        except Exception as exc:  # noqa: BLE001 - continue with fallback
            log.error(
                "Failure in StrategyAdapter performance hook: %s",
                exc,
                exc_info=exc,
            )
        performance = StrategyPerformance()
        try:
            for trade in trade_history:
                pnl_raw = trade.get("pnl", 0.0)
                pnl = float(pnl_raw)
                performance.record(pnl)
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error(
                "Failure in StrategyAdapter.performance_metrics: %s", exc, exc_info=exc
            )
        return {
            "pnl": performance.total_pnl,
            "hit_rate": performance.hit_rate(),
            "sharpe": performance.sharpe_ratio(),
            "drawdown": performance.max_drawdown(),
        }


StrategyFactory = t.Callable[..., StrategyInterface | t.Any]


@dataclass(slots=True)
class StrategyEvidence:
    """One strategy's structural evidence; no numeric vote or confidence."""

    strategy: str
    side: str
    reasons: list[str]
    metadata: dict[str, t.Any]


def signal_to_evidence(signal: Signal, strategy_name: str) -> StrategyEvidence:
    """Normalize a strategy signal into explicit structural evidence."""
    metadata = dict(signal.metadata or {})
    symbol_side = infer_option_side(signal.symbol, metadata)
    metadata_side = str(
        metadata.get("trade_side") or metadata.get("side") or ""
    ).upper()
    if symbol_side in {"CE", "PE"}:
        if metadata_side in {"CE", "PE"} and metadata_side != symbol_side:
            metadata["side_conflict"] = True
            metadata["side_from_metadata"] = metadata_side
            metadata["no_vote_reason"] = "strategy_contract_side_conflict"
        side = symbol_side
    else:
        side = metadata_side or symbol_side
    if signal.action == "HOLD" and side not in {"CE", "PE"}:
        side = "NO_TRADE"

    reason = str(signal.reason or "").strip()
    reason_list = list(
        metadata.get("evidence_reasons")
        or metadata.get("setup_reasons")
        or metadata.get("reasons")
        or []
    )
    if reason and reason not in reason_list:
        reason_list.append(reason)

    strategy_key = normalize_strategy_name(strategy_name)
    metadata["strategy"] = strategy_name
    metadata["strategy_key"] = strategy_key
    metadata["strategy_role"] = canonical_strategy_role(strategy_key)
    metadata["signal_family"] = canonical_signal_family(strategy_key)
    setup_name = str(
        metadata.get("setup_name")
        or metadata.get("setup_type")
        or metadata.get("feature")
        or signal.reason
        or strategy_key
    ).strip()
    metadata["setup_name"] = setup_name or strategy_key
    metadata.setdefault("required_data_present", True)
    metadata["evidence_reasons"] = reason_list
    return StrategyEvidence(
        strategy=strategy_name,
        side=side if side in {"CE", "PE", "NO_TRADE"} else "UNKNOWN",
        reasons=reason_list,
        metadata=metadata,
    )


@dataclass(slots=True)
class StrategyRegistry:
    """Maintain a registry of available strategy factories."""

    _factories: dict[str, StrategyFactory] = field(default_factory=dict)

    def register(self, name: str, factory: StrategyFactory) -> None:
        """Register *factory* under the provided *name*.

        Args:
            name: Human readable identifier for the strategy.
            factory: Callable returning a strategy instance.

        Returns:
            None.

        Raises:
            ValueError: Raised when *name* or *factory* is invalid.
        """

        log.debug(
            "Entered StrategyRegistry.register",
            extra={"event": "registry_register", "strategy_name": name},
        )
        try:
            if not name:
                raise ValueError("Strategy name must be provided")
            if factory is None:
                raise ValueError("Strategy factory must not be None")
            self._factories[name] = factory
            log.info(
                "Condition met: strategy_registered",
                extra={"event": "strategy_registered", "strategy": name},
            )
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error("Failure in StrategyRegistry.register: %s", exc, exc_info=exc)
            raise

    def create(self, name: str, **kwargs: t.Any) -> StrategyInterface:
        """Instantiate the strategy named *name* using *kwargs*.

        Args:
            name: Registered strategy identifier.
            **kwargs: Keyword arguments forwarded to the factory.

        Returns:
            StrategyInterface: Instantiated strategy complying with the contract.

        Raises:
            KeyError: Raised when no factory is registered for *name*.
            Exception: Propagated when the factory fails to instantiate.
        """

        log.debug(
            "Entered StrategyRegistry.create",
            extra={
                "event": "registry_create",
                "strategy_name": name,
                "kwargs": list(kwargs.keys()),
            },
        )
        try:
            factory = self._factories[name]
        except KeyError as exc:
            log.error("Failure in StrategyRegistry.create: %s", exc, exc_info=exc)
            raise
        try:
            instance = factory(**kwargs)
            if isinstance(instance, StrategyInterface):
                return instance
            return StrategyAdapter(instance)
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error(
                "Failure in StrategyRegistry.create factory: %s", exc, exc_info=exc
            )
            raise

    def get_factories(self) -> dict[str, StrategyFactory]:
        """Return a shallow copy of the registered factories.

        Args:
            None.

        Returns:
            dict[str, StrategyFactory]: Mapping of strategy names to factories.

        Raises:
            None.
        """

        log.debug("Entered StrategyRegistry.get_factories")
        try:
            return dict(self._factories)
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error(
                "Failure in StrategyRegistry.get_factories: %s", exc, exc_info=exc
            )
            raise

    def available_strategies(self) -> list[str]:
        """Return the list of registered strategy names.

        Args:
            None.

        Returns:
            list[str]: Sorted list of registered strategy identifiers.

        Raises:
            None.
        """

        log.debug("Entered StrategyRegistry.available_strategies")
        try:
            return sorted(self._factories.keys())
        except Exception as exc:  # noqa: BLE001 - defensive
            log.error(
                "Failure in StrategyRegistry.available_strategies: %s",
                exc,
                exc_info=exc,
            )
            raise


STRATEGY_REGISTRY = StrategyRegistry()


def register_strategy(name: str, factory: StrategyFactory) -> None:
    """Helper to register *factory* under *name* on the global registry.

    Args:
        name: Strategy identifier registered on the global registry.
        factory: Callable returning the strategy instance.

    Returns:
        None.

    Raises:
        Exception: Propagated when registration fails.
    """

    log.debug(
        "Entered register_strategy",
        extra={"event": "register_strategy", "strategy_name": name},
    )
    try:
        STRATEGY_REGISTRY.register(name, factory)
    except Exception as exc:  # noqa: BLE001 - defensive
        log.error("Failure in register_strategy: %s", exc, exc_info=exc)
        raise


def instantiate_strategy(name: str, **kwargs: t.Any) -> StrategyInterface:
    """Instantiate registered strategy *name* with *kwargs*.

    Args:
        name: Strategy identifier.
        **kwargs: Keyword arguments forwarded to the factory.

    Returns:
        StrategyInterface: Instantiated strategy complying with the interface.

    Raises:
        Exception: Propagated from the registry when instantiation fails.
    """

    log.debug(
        "Entered instantiate_strategy",
        extra={
            "event": "instantiate_strategy",
            "strategy_name": name,
            "kwargs": list(kwargs.keys()),
        },
    )
    try:
        return STRATEGY_REGISTRY.create(name, **kwargs)
    except Exception as exc:  # noqa: BLE001 - defensive
        log.error("Failure in instantiate_strategy: %s", exc, exc_info=exc)
        raise


@dataclass(slots=True)
class StrategyPerformance:
    """Rolling performance snapshot for a strategy."""

    total_pnl: float = 0.0
    wins: int = 0
    losses: int = 0
    trades: int = 0
    trade_returns: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    regime_buckets: dict[str, "RegimePerformanceBucket"] = field(default_factory=dict)

    def record(self, pnl: float, regime: str | None = None) -> None:
        """Update the performance snapshot with realised *pnl*.

        Args:
            pnl: Realised profit or loss for the completed trade.
            regime: Optional market regime associated with the trade.

        Returns:
            None.

        Raises:
            None.
        """

        try:
            self.total_pnl += pnl
            self.trades += 1
            if pnl > 0:
                self.wins += 1
            elif pnl < 0:
                self.losses += 1
            self.trade_returns.append(pnl)
            bucket_key = "unknown"
            if isinstance(regime, str) and regime.strip():
                bucket_key = regime.strip().lower()
            bucket = self.regime_buckets.setdefault(
                bucket_key, RegimePerformanceBucket()
            )
            bucket.record(pnl)
            self.last_updated = datetime.now(timezone.utc)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.record: %s",
                exc,
                exc_info=exc,
            )

    def rolling_pnl(self) -> float:
        """Return rolling realised PnL over the tracked trade window.

        Args:
            None.

        Returns:
            float: Rolling profit or loss from recorded trades.

        Raises:
            None.
        """

        cumulative = 0.0
        try:
            cumulative = sum(self.trade_returns)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.rolling_pnl: %s",
                exc,
                exc_info=exc,
            )
        return cumulative

    def snapshot(self) -> dict[str, float]:
        """Return aggregate statistics for the performance window.

        Args:
            None.

        Returns:
            dict[str, float]: Mapping of metric names to values.

        Raises:
            None.
        """

        try:
            trade_count = float(self.trades)
            rolling_value = float(self.rolling_pnl())
            win_rate_value = float(self.win_rate())
            sharpe_value = float(self.sharpe_ratio())
            drawdown_value = float(self.max_drawdown())
            return {
                "pnl": float(self.total_pnl),
                "rolling_pnl": rolling_value,
                "win_rate": win_rate_value,
                "hit_rate": win_rate_value,
                "sharpe": sharpe_value,
                "drawdown": drawdown_value,
                "trades": trade_count,
                "wins": float(self.wins),
                "losses": float(self.losses),
            }
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.snapshot: %s",
                exc,
                exc_info=exc,
            )
            return {
                "pnl": 0.0,
                "rolling_pnl": 0.0,
                "win_rate": 0.0,
                "hit_rate": 0.0,
                "sharpe": 0.0,
                "drawdown": 0.0,
                "trades": 0.0,
                "wins": 0.0,
                "losses": 0.0,
            }

    def win_rate(self) -> float:
        """Return historical win rate computed from wins/losses.

        Args:
            None.

        Returns:
            float: Historical win rate expressed as 0.0–1.0 fraction.

        Raises:
            None.
        """

        if self.trades == 0:
            return 0.0
        return self.wins / self.trades

    def win_loss_ratio(self) -> float:
        """Return win-to-loss ratio for recorded trades.

        Args:
            None.

        Returns:
            float: Ratio of wins to losses using defensive divisor.

        Raises:
            None.
        """

        try:
            if self.wins == 0 and self.losses == 0:
                return 0.0
            return self.wins / max(1, self.losses)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.win_loss_ratio: %s",
                exc,
                exc_info=exc,
            )
            return 0.0

    def hit_rate(self) -> float:
        """Return alias for win rate aiding external performance reports.

        Args:
            None.

        Returns:
            float: Alias for ``win_rate`` reflecting trade hit ratio.

        Raises:
            None.
        """

        try:
            return self.win_rate()
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.hit_rate: %s",
                exc,
                exc_info=exc,
            )
            return 0.0

    def sharpe_ratio(self) -> float:
        """Return a simple Sharpe ratio approximation for the strategy.

        Args:
            None.

        Returns:
            float: Sharpe-like performance ratio derived from recorded returns.

        Raises:
            None.
        """

        samples = list(self.trade_returns)
        if len(samples) < 2:
            return 0.0
        avg = mean(samples)
        std_dev = pstdev(samples)
        if std_dev == 0:
            return 0.0
        return (avg / std_dev) * sqrt(len(samples))

    def max_drawdown(self) -> float:
        """Return maximum drawdown computed from rolling equity curve.

        Args:
            None.

        Returns:
            float: Maximum drawdown magnitude observed in the window.

        Raises:
            None.
        """

        equity = 0.0
        peak = 0.0
        max_drawdown = 0.0
        try:
            for pnl in self.trade_returns:
                equity += pnl
                if equity > peak:
                    peak = equity
                drawdown = peak - equity
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyPerformance.max_drawdown: %s",
                exc,
                exc_info=exc,
            )
            return 0.0
        return max_drawdown


@dataclass(slots=True)
class RegimePerformanceBucket:
    """Rolling performance snapshot limited to a specific regime."""

    total_pnl: float = 0.0
    wins: int = 0
    losses: int = 0
    trades: int = 0
    trade_returns: deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def record(self, pnl: float) -> None:
        """Record a trade outcome for the regime bucket.

        Args:
            pnl: Realised profit or loss attributed to the regime.

        Returns:
            None.

        Raises:
            None.
        """

        try:
            self.total_pnl += pnl
            self.trades += 1
            if pnl > 0:
                self.wins += 1
            elif pnl < 0:
                self.losses += 1
            self.trade_returns.append(pnl)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in RegimePerformanceBucket.record: %s",
                exc,
                exc_info=exc,
            )

    def snapshot(self) -> dict[str, float]:
        """Return aggregate statistics for the regime bucket.

        Args:
            None.

        Returns:
            dict[str, float]: Summary containing pnl, win rate, Sharpe, and drawdown.

        Raises:
            None.
        """

        try:
            returns = list(self.trade_returns)
            win_rate = self.wins / max(1, self.trades)
            sharpe = 0.0
            if len(returns) >= 2:
                std_dev = pstdev(returns)
                if std_dev > 0:
                    sharpe = (mean(returns) / std_dev) * sqrt(len(returns))
            drawdown = 0.0
            equity = 0.0
            peak = 0.0
            for value in returns:
                equity += value
                peak = max(peak, equity)
                drawdown = max(drawdown, peak - equity)
            return {
                "pnl": float(self.total_pnl),
                "win_rate": float(win_rate),
                "hit_rate": float(win_rate),
                "sharpe": float(sharpe),
                "drawdown": float(drawdown),
                "trades": float(self.trades),
            }
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in RegimePerformanceBucket.snapshot: %s",
                exc,
                exc_info=exc,
            )
            return {
                "pnl": 0.0,
                "win_rate": 0.0,
                "hit_rate": 0.0,
                "sharpe": 0.0,
                "drawdown": 0.0,
                "trades": float(self.trades),
            }


def _regime_breakdown(performance: StrategyPerformance) -> dict[str, dict[str, float]]:
    """Return per-regime statistics for *performance*.

    Args:
        performance: Strategy performance tracker containing buckets.

    Returns:
        dict[str, dict[str, float]]: Mapping of regime name to snapshot metrics.

    Raises:
        None.
    """

    log.debug(
        "Entered _regime_breakdown",
        extra={"event": "strategy_regime_breakdown"},
    )
    summary: dict[str, dict[str, float]] = {}
    try:
        for regime, bucket in performance.regime_buckets.items():
            summary[regime] = bucket.snapshot()
    except Exception as exc:  # noqa: BLE001
        log.error(
            "Failure in _regime_breakdown: %s",
            exc,
            exc_info=exc,
        )
    return summary


@dataclass(slots=True)
class RegimeState:
    """Track current market regime information."""

    regime: str | None = None
    confidence: float = 0.0
    updated_at: datetime | None = None


class StrategyManager(_BaseStrategyManager):
    """Augment the base manager with structural arbitration and performance telemetry."""

    _context_only_fast_path_native = True

    def __init__(
        self,
        strategies: list[t.Any],
        indicator_engine: t.Any,
        position_manager: t.Any,
        data_hub: t.Any | None = None,
        orchestrator: t.Any | None = None,
        futures_symbol: str | None = None,
        *,
        regime_signal_getter: (
            t.Callable[[], t.Mapping[str, t.Any] | None] | None
        ) = None,
        regime_bias_map: t.Mapping[str, t.Mapping[str, float]] | None = None,
        market_regime_manager: MarketRegimeManager | None = None,
    ) -> None:
        """Initialise the structural strategy manager.

        Args:
            strategies: Strategy instances producing signals.
            indicator_engine: Indicator engine shared across strategies.
            position_manager: Position manager used for exposure checks.
            data_hub: Optional data hub providing futures context.
            orchestrator: Optional orchestrator enforcing allocations.
            futures_symbol: Futures symbol used for futures metrics.
            regime_signal_getter: Callable returning regime snapshots.
            regime_bias_map: Optional per-regime weighting overrides.
            market_regime_manager: Optional central regime manager used for
                gating decisions.

        Returns:
            None.

        Raises:
            None.
        """

        log.debug("Entered StrategyManager.__init__")
        log.info(
            "RUNTIME_STRATEGY_MANAGER_CLASS strategy_manager_module=%s strategy_manager_class=%s strategy_manager_id=%s",
            self.__class__.__module__,
            self.__class__.__name__,
            id(self),
            extra={
                "event": "RUNTIME_STRATEGY_MANAGER_CLASS",
                "strategy_manager_module": self.__class__.__module__,
                "strategy_manager_class": self.__class__.__name__,
                "strategy_manager_id": id(self),
            },
        )
        super().__init__(
            strategies,
            indicator_engine,
            position_manager,
            data_hub=data_hub,
            orchestrator=orchestrator,
            futures_symbol=futures_symbol,
        )
        # Same PositionManager risk snapshot that already survives restarts.
        # No alternative journal or broker idempotency owner is introduced.
        for strategy in strategies:
            if getattr(strategy, "name", "") == "RangeVWAPReclaim":
                attach = getattr(strategy, "attach_persistent_guard", None)
                if callable(attach):
                    attach(position_manager)
        self._regime_signal_getter = regime_signal_getter
        self._regime_manager = market_regime_manager
        self._performance: dict[str, StrategyPerformance] = {}
        self._manual_allocations: dict[str, float] = {}
        self._disabled_strategies: set[str] = set()
        self._regime_state = RegimeState()
        self._last_no_signal_decision_by_symbol: dict[str, StrategyNoSignalDecision] = {}
        self._regime_last_key: str | None = None
        self._last_regime_gate: tuple[bool, tuple[str, ...], str | None] | None = None
        self._last_regime_gate_at: float = 0.0
        self._regime_gate_cooldown = 10.0
        self._use_regime_adaptive = bool(app_settings.USE_REGIME_ADAPTIVE)
        self._observability_counters: dict[str, int] = {
            "signals_blocked_by_regime": 0,
            "regime_gate_denials_observed": 0,
            "regime_adaptive_fallback_evaluations": 0,
            "signals_blocked_by_risk": 0,
            "orders_submitted": 0,
        }
        self._signal_observability_lock = threading.RLock()
        self._strategy_eval_counts_window: dict[str, int] = {}
        self._strategy_eval_counts_total: dict[str, int] = {}
        self._strategy_no_vote_counts_window: dict[str, dict[str, int]] = {}
        self._strategy_no_vote_counts_total: dict[str, dict[str, int]] = {}
        self._adaptive_store = AdaptiveParameterStore(
            window_trades=app_settings.ADAPTIVE_WINDOW_TRADES
        )
        self._optimizer = WalkForwardOptimizer(
            recalibrate_every=app_settings.ADAPTIVE_RECALIBRATE_EVERY
        )
        self._regime_fallback_scale = float(app_settings.REGIME_FALLBACK_SCALE)
        self._market_open_since_ts: float | None = None
        self._last_zero_signal_check_ts = 0.0
        self._no_signal_summary: dict[str, int] = {
            "total": 0,
            "missing_indicators": 0,
            "volume_zero": 0,
            "avg_volume_zero": 0,
            "error_strategies": 0,
        }
        self._no_signal_missing: dict[str, int] = {}
        self._no_signal_last_summary_ts = time.time()
        self._symbol_invalid_counts: dict[str, int] = {}
        self._symbol_temporarily_ineligible: dict[str, str] = {}
        self._symbol_invalid_threshold = 10  # ✅ FIX #2a: Raised from 3→10; options have legitimate data gaps at open/reconnect
        self._required_indicators: set[str] = {"volume", "avg_volume", "minutes_since_open", "minutes_until_close"}
        self._strategy_required_indicators: dict[str, set[str]] = {
            getattr(strategy, "name", strategy.__class__.__name__): set(strategy.get_required_indicators())
            for strategy in strategies
        }

    def get_last_no_signal_decision(
        self, symbol: str
    ) -> StrategyNoSignalDecision | None:
        """Return the latest fail-closed decision for *symbol*, if present."""
        symbol_norm = str(normalize_symbol(symbol) or symbol or "").strip().upper()
        return self._last_no_signal_decision_by_symbol.get(symbol_norm)

    def _record_strategy_evaluation_observability(self, strategy_name: str) -> None:
        """Count one completed strategy invocation without changing admission."""
        key = str(strategy_name or "unknown")
        with self._signal_observability_lock:
            self._strategy_eval_counts_window[key] = (
                self._strategy_eval_counts_window.get(key, 0) + 1
            )
            self._strategy_eval_counts_total[key] = (
                self._strategy_eval_counts_total.get(key, 0) + 1
            )

    def _record_strategy_no_vote_observability(
        self, strategy_name: str, reason: str, *,
        symbol: str | None = None,
        indicators: t.Mapping[str, t.Any] | None = None,
    ) -> None:
        """Count one no-vote and sample available decision-time context."""
        key = str(strategy_name or "unknown")
        reason_key = str(reason or "none")
        with self._signal_observability_lock:
            bucket = self._strategy_no_vote_counts_window.setdefault(key, {})
            bucket[reason_key] = bucket.get(reason_key, 0) + 1
            total_bucket = self._strategy_no_vote_counts_total.setdefault(key, {})
            total_bucket[reason_key] = total_bucket.get(reason_key, 0) + 1
            if reason_key in {
                "orb_post_range_data_gap",
                "futures_history_gap",
                "session_open_anchor_missing",
                "underlying_orb_not_ready",
            }:
                pending = getattr(self, "_pending_futures_gap_reasons", None)
                if not isinstance(pending, set):
                    pending = set()
                    self._pending_futures_gap_reasons = pending
                future = str((indicators or {}).get("active_futures_symbol") or "")
                if future:
                    pending.add((future, reason_key))
        if symbol is not None and indicators is not None:
            try:
                record_strategy_rejection_sample(
                    self, strategy=key, symbol=symbol,
                    reason=reason_key, indicators=indicators,
                )
            except Exception:  # noqa: BLE001
                pass  # Research recording is never an entry gate.

    def pop_pending_futures_gap_reasons(self) -> frozenset[tuple[str, str]]:
        """Drain contract-scoped futures-gap no-votes even when another strategy emitted."""
        with self._signal_observability_lock:
            pending = getattr(self, "_pending_futures_gap_reasons", None)
            if not isinstance(pending, set) or not pending:
                return frozenset()
            drained = frozenset(pending)
            pending.clear()
            return drained

    def get_signal_observability_snapshot(
        self, *, reset_window: bool = False
    ) -> dict[str, t.Any]:
        """Return completed per-strategy evaluations and no-vote reasons."""
        with self._signal_observability_lock:
            snapshot = {
                "completed_strategy_evaluations_window": dict(
                    self._strategy_eval_counts_window
                ),
                "completed_strategy_evaluations_total": dict(
                    self._strategy_eval_counts_total
                ),
                "no_vote_reason_counts_by_strategy_window": {
                    strategy: dict(reasons)
                    for strategy, reasons in self._strategy_no_vote_counts_window.items()
                },
                "no_vote_reason_counts_by_strategy_total": {
                    strategy: dict(reasons)
                    for strategy, reasons in self._strategy_no_vote_counts_total.items()
                },
            }
            if reset_window:
                self._strategy_eval_counts_window.clear()
                self._strategy_no_vote_counts_window.clear()
        return snapshot

    @staticmethod
    def _canonical_no_signal_root_cause(
        indicators: t.Mapping[str, t.Any],
    ) -> tuple[str, str] | None:
        """Return an explicit upstream structural no-trade cause when present."""
        if (
            bool(indicators.get("direction_transition"))
            and str(indicators.get("direction_resolution_reason") or "")
            in {"fresh_spot_futures_disagreement", "underlying_reversal_pending"}
        ):
            return (
                "context_direction_transition",
                "underlying_direction_transition",
            )
        return None

    def _record_no_signal_decision(
        self,
        *,
        symbol: str,
        category: str,
        reason: str,
        blocked_at: str,
        indicators: t.Mapping[str, t.Any],
        no_vote_reason_counts: t.Mapping[str, int] | None = None,
        strategy_reasons: t.Mapping[str, str] | None = None,
        trigger_vote_count: int = 0,
        context_vote_count: int = 0,
        trace_id: str | None = None,
        eval_id: str | None = None,
        final_block_reason: str | None = None,
    ) -> None:
        """Persist one canonical fail-closed strategy decision."""
        symbol_norm = str(normalize_symbol(symbol) or symbol or "").strip().upper()
        self._last_no_signal_decision_by_symbol[symbol_norm] = StrategyNoSignalDecision(
            symbol=symbol_norm,
            eval_id=eval_id,
            final_block_reason=final_block_reason,
            category=category,
            reason=reason,
            blocked_at=blocked_at,
            no_vote_reason_counts=dict(no_vote_reason_counts or {}),
            strategy_reasons=dict(strategy_reasons or {}),
            direction_bias=str(indicators.get("direction_bias") or "").upper() or None,
            underlying_direction_bias=(
                str(indicators.get("underlying_direction_bias") or "").upper() or None
            ),
            context_age_seconds=(
                float(indicators.get("context_age_seconds"))
                if indicators.get("context_age_seconds") is not None
                else None
            ),
            trigger_vote_count=trigger_vote_count,
            context_vote_count=context_vote_count,
            selected_ce=str(indicators.get("selected_ce") or "") or None,
            selected_pe=str(indicators.get("selected_pe") or "") or None,
            trace_id=trace_id,
        )

    def get_strategy_mode_profile(self) -> dict[str, t.Any]:
        """Return the structural admission profile for the effective mode."""
        raw_mode = str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
        live_effective = self._is_live_mode()
        execution_mode = "LIVE" if live_effective else raw_mode
        if execution_mode not in {
            "LIVE",
            "LIVE_SIMULATION",
            "PAPER",
            "SHADOW",
            "SIMULATION",
        }:
            execution_mode = "SHADOW"
        return {
            "mode": execution_mode,
            "raw_mode": raw_mode,
            "live_effective": live_effective,
            "context_promotion": False,
            "single_trigger_requires_confirmation": True,
            "countertrend_requires_reversal_contract": True,
        }

    def record_trade_result(
        self,
        strategy_name: str,
        pnl: float,
        *,
        metadata: t.Mapping[str, t.Any] | None = None,
    ) -> None:
        """Record realised *pnl* for *strategy_name*.

        Args:
            strategy_name: Strategy identifier whose metrics update.
            pnl: Realised profit or loss for the trade.
            metadata: Optional metadata associated with the trade.

        Returns:
            None.

        Raises:
            None.
        """

        log.debug(
            "Entered StrategyManager.record_trade_result",
            extra={"event": "strategy_record_trade", "strategy": strategy_name},
        )
        resolved_pnl = float(pnl)
        if not isfinite(resolved_pnl):
            raise ValueError("pnl must be finite")
        regime_label: str | None = None
        if metadata is not None:
            try:
                candidate = metadata.get("regime")
                if isinstance(candidate, str):
                    regime_label = candidate
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failure in StrategyManager.record_trade_result metadata parse: %s",
                    exc,
                    exc_info=exc,
                )
        if regime_label is None:
            regime_label = self._regime_state.regime
        self._record_performance_observation(
            strategy_name,
            resolved_pnl,
            regime_label=regime_label,
        )
        if metadata:
            log.info(
                "Condition met: strategy_trade_recorded",
                extra={
                    "event": "strategy_trade_recorded",
                    "strategy": strategy_name,
                    "pnl": resolved_pnl,
                    "metadata": dict(metadata),
                },
            )

    def _record_performance_observation(
        self,
        strategy_name: str,
        pnl: float,
        *,
        regime_label: str | None,
    ) -> None:
        perf = self._performance.setdefault(strategy_name, StrategyPerformance())
        perf.record(pnl, regime=regime_label)
        self._adaptive_store.record_trade(strategy_name, pnl)

    def restore_performance_history(
        self,
        outcomes: t.Sequence[t.Mapping[str, t.Any]],
    ) -> int:
        """Restore bounded completed-trade history before live feedback begins."""

        if any(performance.trades > 0 for performance in self._performance.values()):
            raise RuntimeError("performance history already initialised")

        restored = 0
        for outcome in outcomes:
            strategy_name = str(outcome.get("strategy") or "").strip()
            if not strategy_name:
                continue
            try:
                resolved_pnl = float(outcome.get("net_pnl"))
            except (TypeError, ValueError):
                continue
            if not isfinite(resolved_pnl):
                continue
            candidate_regime = outcome.get("regime")
            regime_label = (
                str(candidate_regime).strip()
                if isinstance(candidate_regime, str) and candidate_regime.strip()
                else None
            )
            self._record_performance_observation(
                strategy_name,
                resolved_pnl,
                regime_label=regime_label,
            )
            restored += 1

        log.info(
            "STRATEGY_PERFORMANCE_HISTORY_RESTORED trades=%d strategies=%d",
            restored,
            len(self._performance),
            extra={
                "event": "strategy_performance_history_restored",
                "trades": restored,
                "strategies": len(self._performance),
            },
        )
        return restored

    def notify_entry_accepted(
        self,
        strategy_name: str,
        side: str,
        *,
        setup_id: str | None = None,
    ) -> None:
        """Notify the originating strategy after an entry order is accepted."""
        resolved_name = str(strategy_name or "").strip()
        if not resolved_name:
            return
        for strategy in self._strategies:
            if str(getattr(strategy, "name", "") or "") != resolved_name:
                continue
            hook = getattr(strategy, "notify_entry_accepted", None)
            if not callable(hook):
                return
            try:
                hook(side, setup_id=setup_id)
            except Exception as exc:  # noqa: BLE001 - order is already accepted
                log.error(
                    "Failure in strategy entry-accepted hook: %s",
                    exc,
                    exc_info=exc,
                    extra={
                        "event": "strategy_entry_accepted_hook_error",
                        "strategy": resolved_name,
                        "side": side,
                    },
                )
            return

    def notify_entry_rejected(
        self,
        strategy_name: str,
        side: str,
        *,
        setup_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Notify the originating strategy after deterministic pre-broker rejection."""
        resolved_name = str(strategy_name or "").strip()
        if not resolved_name:
            return
        for strategy in self._strategies:
            if str(getattr(strategy, "name", "") or "") != resolved_name:
                continue
            hook = getattr(strategy, "notify_entry_rejected", None)
            if not callable(hook):
                return
            try:
                hook(side, setup_id=setup_id, reason=reason)
            except Exception as exc:  # noqa: BLE001 - rejection already decided
                log.error(
                    "Failure in strategy entry-rejected hook: %s",
                    exc,
                    exc_info=exc,
                    extra={
                        "event": "strategy_entry_rejected_hook_error",
                        "strategy": resolved_name,
                        "side": side,
                        "reason": reason,
                    },
                )
            return

    def get_allocation_snapshot(self) -> dict[str, float]:
        """Return deterministic manual/equal allocation across enabled strategies.

        Allocation is not inferred from signal quality or historical performance.
        Explicit manual fractions are honored and remaining capacity is shared
        equally among enabled strategies without an override.
        """
        active = [
            str(strategy.name)
            for strategy in self._strategies
            if str(strategy.name) not in self._disabled_strategies
        ]
        if not active:
            return {}
        manual = {
            name: max(0.0, float(self._manual_allocations.get(name, 0.0)))
            for name in active
            if name in self._manual_allocations
        }
        manual_total = sum(manual.values())
        if manual_total >= 1.0 and manual_total > 0.0:
            return {name: manual.get(name, 0.0) / manual_total for name in active}
        unspecified = [name for name in active if name not in manual]
        remaining = max(0.0, 1.0 - manual_total)
        equal = remaining / len(unspecified) if unspecified else 0.0
        return {name: manual.get(name, equal) for name in active}

    def set_manual_allocation(self, strategy_name: str, fraction: float | None) -> None:
        """Set manual capital *fraction* override for *strategy_name*.

        Args:
            strategy_name: Strategy whose allocation override changes.
            fraction: Desired capital fraction or ``None`` to clear.

        Returns:
            None.

        Raises:
            ValueError: If ``fraction`` is negative.
        """

        log.debug(
            "Entered StrategyManager.set_manual_allocation",
            extra={
                "event": "strategy_manual_alloc",
                "strategy": strategy_name,
                "fraction": fraction,
            },
        )
        if fraction is None:
            self._manual_allocations.pop(strategy_name, None)
            return
        if fraction < 0:
            raise ValueError("Manual allocation fraction must be non-negative")
        self._manual_allocations[strategy_name] = fraction

    def disable_strategy(self, strategy_name: str) -> bool:
        """Disable strategy execution for *strategy_name*.

        Args:
            strategy_name: Strategy identifier to disable.

        Returns:
            bool: ``True`` when the strategy transitioned to disabled.

        Raises:
            None.
        """

        log.debug(
            "Entered StrategyManager.disable_strategy",
            extra={
                "event": "strategy_disable_request",
                "strategy": strategy_name,
            },
        )
        try:
            resolved = str(strategy_name)
            registered = {strategy.name for strategy in self._strategies}
            if resolved not in registered:
                return False
            if resolved in self._disabled_strategies:
                return False
            self._disabled_strategies.add(resolved)
            log.info(
                "Condition met: strategy_disabled",
                extra={
                    "event": "strategy_disabled",
                    "strategy": resolved,
                },
            )
            return True
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager.disable_strategy: %s",
                exc,
                exc_info=exc,
            )
            return False

    def enable_strategy(self, strategy_name: str) -> bool:
        """Enable strategy execution for *strategy_name*.

        Args:
            strategy_name: Strategy identifier to enable.

        Returns:
            bool: ``True`` when the strategy transitioned to enabled.

        Raises:
            None.
        """

        log.debug(
            "Entered StrategyManager.enable_strategy",
            extra={
                "event": "strategy_enable_request",
                "strategy": strategy_name,
            },
        )
        try:
            resolved = str(strategy_name)
            registered = {strategy.name for strategy in self._strategies}
            if resolved not in registered:
                return False
            if resolved not in self._disabled_strategies:
                return False
            self._disabled_strategies.discard(resolved)
            log.info(
                "Condition met: strategy_enabled",
                extra={
                    "event": "strategy_enabled",
                    "strategy": resolved,
                },
            )
            return True
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager.enable_strategy: %s",
                exc,
                exc_info=exc,
            )
            return False

    def disabled_strategies(self) -> tuple[str, ...]:
        """Return tuple of strategies currently disabled.

        Args:
            None.

        Returns:
            tuple[str, ...]: Sorted strategy names that are disabled.

        Raises:
            None.
        """

        try:
            return tuple(sorted(self._disabled_strategies))
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager.disabled_strategies: %s",
                exc,
                exc_info=exc,
            )
            return tuple()

    def get_elite_strategy_stats(self) -> list[dict[str, t.Any]]:
        """Return diagnostic stats for elite strategies.

        Args:
            None.

        Returns:
            list[dict[str, t.Any]]: Snapshot dictionaries for elite strategies.

        Raises:
            None.
        """

        log.debug(
            "Entered StrategyManager.get_elite_strategy_stats",
            extra={"event": "elite_stats_collect"},
        )
        stats: list[dict[str, t.Any]] = []
        for strategy in self._strategies:
            if not isinstance(strategy, EliteStrategy):
                continue
            getter = getattr(strategy, "get_stats", None)
            if not callable(getter):
                continue
            try:
                snapshot = getter()
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failure collecting elite stats for %s: %s",
                    strategy.name,
                    exc,
                    exc_info=exc,
                    extra={
                        "event": "elite_stats_error",
                        "strategy": strategy.name,
                    },
                )
                continue
            if isinstance(snapshot, dict):
                stats.append(snapshot)
        log.info(
            "Condition met: elite_stats_collected",
            extra={"event": "elite_stats_collected", "count": len(stats)},
        )
        return stats

    def is_strategy_enabled(self, strategy_name: str) -> bool:
        """Return ``True`` when *strategy_name* is currently enabled.

        Args:
            strategy_name: Strategy identifier to inspect.

        Returns:
            bool: ``True`` if enabled else ``False``.

        Raises:
            None.
        """

        try:
            resolved = str(strategy_name)
            return resolved not in self._disabled_strategies
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager.is_strategy_enabled: %s",
                exc,
                exc_info=exc,
            )
            return False

    def refresh_regime_state(self) -> RegimeState:
        """Refresh and return cached regime information.

        Args:
            None.

        Returns:
            RegimeState: Updated regime snapshot containing metadata.

        Raises:
            None.
        """

        log.debug("Entered StrategyManager.refresh_regime_state")
        getter = self._regime_signal_getter
        if getter is None:
            return self._regime_state
        try:
            snapshot = getter()
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager.refresh_regime_state: %s",
                exc,
                exc_info=exc,
            )
            return self._regime_state

        if snapshot is None:
            return self._regime_state

        # [FIX] Robust Normalization: Handle Dict, Object, or String inputs
        regime_raw = None
        confidence_raw = 0.0

        # Case 1: It's a Dictionary (e.g. from JSON/API)
        if isinstance(snapshot, dict):
            regime_raw = snapshot.get("regime")
            confidence_raw = snapshot.get("confidence", 0.0)

        # Case 2: It's a Raw String (e.g. "TRENDING")
        elif isinstance(snapshot, str):
            regime_raw = snapshot
            confidence_raw = 0.0  # Strings carry no confidence data

        # Case 3: It's an Object (RegimeSnapshot)
        elif hasattr(snapshot, "regime"):
            regime_raw = snapshot.regime
            confidence_raw = getattr(snapshot, "confidence", 0.0)

        # Case 4: Fallback
        else:
            regime_raw = str(snapshot)

        # Handle Enum objects if present
        if hasattr(regime_raw, "value"):
            regime_raw = regime_raw.value

        # Final cleaning through the canonical regime ontology.
        canonical_regime = normalize_regime(regime_raw)
        regime = canonical_regime.value.lower()
        try:
            confidence = float(confidence_raw or 0.0)
        except (ValueError, TypeError):
            confidence = 0.0

        self._regime_state = RegimeState(
            regime=regime,
            confidence=max(0.0, min(confidence, 1.0)),
            updated_at=datetime.now(timezone.utc),
        )

        # Logging & Metrics (Kept from your original code)
        payload = {
            "event": "regime_state_refreshed",
            "regime": self._regime_state.regime,
            "confidence": self._regime_state.confidence,
        }
        change_payload = dict(payload)
        emitted_change = log_state_change(
            log,
            key="strategy_manager.regime_state",
            value=(self._regime_state.regime, self._regime_state.confidence),
            msg="Condition met: regime_state_refreshed",
            extra=change_payload,
        )
        if not emitted_change:
            log_throttled(
                log,
                key="strategy_manager.regime_state_refreshed",
                msg="Condition met: regime_state_refreshed",
                interval_sec=10.0,
                extra=dict(payload),
            )
        try:
            METRICS.update_regime_confidence(
                regime=self._regime_state.regime,
                confidence=self._regime_state.confidence,
            )
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager regime metrics: %s",
                exc,
                exc_info=exc,
                extra={"event": "strategy_regime_metric_error"},
            )
        return self._regime_state

    def _record_no_signal_summary(
        self,
        *,
        symbol: str,
        missing: list[str],
        indicators: t.Mapping[str, t.Any],
        error_strategies: list[str],
    ) -> None:
        """Args: symbol, missing, indicators, error_strategies. Returns: None. Raises: Exception."""
        log.debug(
            "Entered StrategyManager._record_no_signal_summary",
            extra={"event": "strategy_no_signal_summary_enter", "symbol": symbol},
        )
        try:
            self._no_signal_summary["total"] += 1
            if missing:
                self._no_signal_summary["missing_indicators"] += len(missing)
                for name in missing:
                    self._no_signal_missing[name] = (
                        self._no_signal_missing.get(name, 0) + 1
                    )
            volume = indicators.get("volume")
            avg_volume = indicators.get("avg_volume")
            try:
                if volume is None or float(volume) <= 0.0:
                    self._no_signal_summary["volume_zero"] += 1
            except (TypeError, ValueError) as exc:
                log.debug(
                    "Failure in volume coercion: %s",
                    exc,
                    extra={
                        "event": "strategy_no_signal_volume_error",
                        "symbol": symbol,
                    },
                )
                self._no_signal_summary["volume_zero"] += 1
            try:
                if avg_volume is None or float(avg_volume) <= 0.0:
                    self._no_signal_summary["avg_volume_zero"] += 1
            except (TypeError, ValueError) as exc:
                log.debug(
                    "Failure in avg_volume coercion: %s",
                    exc,
                    extra={
                        "event": "strategy_no_signal_avg_volume_error",
                        "symbol": symbol,
                    },
                )
                self._no_signal_summary["avg_volume_zero"] += 1
            if error_strategies:
                self._no_signal_summary["error_strategies"] += len(error_strategies)
            now_ts = time.time()
            if now_ts - self._no_signal_last_summary_ts >= 60.0:
                top_missing = sorted(
                    self._no_signal_missing.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:5]
                log.debug(
                    "Condition met: strategy_manager_no_signal_summary",
                    extra={
                        "event": "strategy_manager_no_signal_summary",
                        "symbol": symbol,
                        "total": self._no_signal_summary["total"],
                        "missing_indicators": self._no_signal_summary[
                            "missing_indicators"
                        ],
                        "volume_zero": self._no_signal_summary["volume_zero"],
                        "avg_volume_zero": self._no_signal_summary["avg_volume_zero"],
                        "error_strategies": self._no_signal_summary["error_strategies"],
                        "top_missing": top_missing,
                    },
                )
                self._no_signal_last_summary_ts = now_ts
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Failure in StrategyManager no-signal summary: %s",
                exc,
                exc_info=exc,
                extra={"event": "strategy_no_signal_summary_error", "symbol": symbol},
            )

    def _emit_smc_history_no_vote_summary(
        self,
        *,
        summary: dict[str, t.Any],
        indicators: t.Mapping[str, t.Any],
        window_seconds: float,
    ) -> None:
        total_no_votes = int(summary.get("total_no_votes", 0) or 0)
        if total_no_votes <= 0:
            return
        symbols = summary.get("symbols")
        symbol_count = len(symbols) if isinstance(symbols, set) else 0
        symbol_counts = summary.get("symbol_counts", {})
        top_symbols = sorted(symbol_counts.items(), key=lambda item: item[1], reverse=True)[:5]
        log.info(
            "SMC_HISTORY_NO_VOTE_SUMMARY window_seconds=%s symbol_count=%s total_no_votes=%s reason_counts=%s",
            int(window_seconds),
            symbol_count,
            total_no_votes,
            summary.get("reason_counts", {}),
            extra={
                "event": "SMC_HISTORY_NO_VOTE_SUMMARY",
                "window_seconds": int(window_seconds),
                "symbol_count": symbol_count,
                "total_no_votes": total_no_votes,
                "reason_counts": dict(summary.get("reason_counts", {})),
                "history_domain_used_counts": dict(summary.get("domain_counts", {})),
                "top_symbols": top_symbols,
                "min_bars": int(os.getenv("SMC_MIN_BARS_REQUIRED", "30") or "30"),
                "live_mode": str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper() == "LIVE",
                "data_phase": indicators.get("data_phase"),
            },
        )


    def _update_context_snapshot(
        self,
        *,
        symbol: str,
        indicators: t.Mapping[str, t.Any],
        role: str,
    ) -> None:
        """Store latest spot/futures context snapshots for option strategies."""
        if not hasattr(self, "_latest_context_snapshots"):
            self._latest_context_snapshots: dict[str, dict[str, t.Any]] = {}
        def _num(*keys: str) -> float | None:
            for key in keys:
                value = indicators.get(key)
                if value is None:
                    continue
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
            return None

        def _history_ema(period: int) -> float | None:
            # Spot and futures are co-equal underlying-direction authorities.
            # Both must receive the same history-backed EMA evidence when the
            # fast-path indicator payload omits precomputed EMA fields.
            if role not in {"spot_context", "futures_context"}:
                return None
            getter = getattr(getattr(self, "_indicator_engine", None), "get_ema", None)
            if not callable(getter):
                return None
            try:
                value = getter(symbol, period=period)
            except TypeError:
                value = getter(symbol, period)
            except Exception as exc:  # noqa: BLE001 - context remains fail-closed
                log.debug(
                    "FUTURES_CONTEXT_EMA_FALLBACK_FAILED symbol=%s period=%s error=%s",
                    symbol,
                    period,
                    exc,
                )
                return None
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        def _history_vwap_slope() -> float | None:
            # Preserve evidence symmetry across the two underlying sources;
            # option-premium history remains excluded from direction authority.
            if role not in {"spot_context", "futures_context"}:
                return None
            getter = getattr(
                getattr(self, "_indicator_engine", None),
                "get_session_vwap_slope",
                None,
            )
            if not callable(getter):
                return None
            try:
                value = getter(symbol, lookback=3)
            except Exception as exc:  # noqa: BLE001 - context remains fail-closed
                log.debug(
                    "FUTURES_CONTEXT_VWAP_SLOPE_FALLBACK_FAILED symbol=%s error=%s",
                    symbol,
                    exc,
                )
                return None
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        context_kind = (
            "price_direction"
            if role == "spot_context"
            else "volume_flow"
            if role == "futures_context"
            else "unknown"
        )
        current_volume = _num("volume")
        current_avg_volume = _num("avg_volume")
        futures_volume_ratio = _num("futures_volume_ratio")
        futures_volume_ratio_source = "indicator" if futures_volume_ratio is not None else "unavailable"
        if (
            role == "futures_context"
            and futures_volume_ratio is None
            and current_volume is not None
            and current_avg_volume is not None
            and current_avg_volume > 0
        ):
            futures_volume_ratio = current_volume / current_avg_volume
            futures_volume_ratio_source = "derived_volume_avg"
        vwap_slope = _num("vwap_slope")
        vwap_slope_source = "indicator" if vwap_slope is not None else "unavailable"
        ema_fast = _num("ema_fast", "ema_9", "ema9")
        ema_slow = _num("ema_slow", "ema_21", "ema21")
        ema_50 = _num("ema_50", "ema50")
        ema_fast_source = "indicator" if ema_fast is not None else "unavailable"
        ema_slow_source = "indicator" if ema_slow is not None else "unavailable"
        ema_50_source = "indicator" if ema_50 is not None else "unavailable"
        if role in {"spot_context", "futures_context"}:
            if vwap_slope is None:
                vwap_slope = _history_vwap_slope()
                if vwap_slope is not None:
                    vwap_slope_source = "indicator_engine_history"
            if ema_fast is None:
                ema_fast = _history_ema(9)
                if ema_fast is not None:
                    ema_fast_source = "indicator_engine_history"
            if ema_slow is None:
                ema_slow = _history_ema(21)
                if ema_slow is not None:
                    ema_slow_source = "indicator_engine_history"
            if ema_50 is None:
                ema_50 = _history_ema(50)
                if ema_50 is not None:
                    ema_50_source = "indicator_engine_history"
        # The context-only fast path does not run option quote enrichment.
        # Read the same underlying contract from the canonical cached facade.
        hub = getattr(self, "_data_hub", None)
        quote = None
        if hub is not None:
            try:
                quote = _get_cached_quote_for_eval(hub, symbol)
            except Exception:  # noqa: BLE001 - missing proof remains unavailable
                quote = None
        quote_ms = _safe_float_value((quote or {}).get("last_tick_ts_ms") or (quote or {}).get("timestamp_ms"))
        market_time_valid = bool(quote_ms is not None and isfinite(quote_ms) and quote_ms > 10_000_000_000 and quote_ms <= time.time() * 1000.0 and quote_timestamp_quality_allows_hard_readiness(dict(quote or {})))
        require_market_time = hub is not None and os.getenv("EXECUTION_MODE", "SHADOW").strip().upper() == "LIVE"
        quote_ltp = _safe_float_value((quote or {}).get("ltp") or (quote or {}).get("last_price"))
        quote_vwap = _safe_float_value((quote or {}).get("vwap") or (quote or {}).get("average_price"))
        live_price = quote_ltp if market_time_valid and quote_ltp is not None and isfinite(quote_ltp) and quote_ltp > 0 else _num("ltp", "close", "price")
        exchange_vwap = quote_vwap if role == "futures_context" and market_time_valid and quote_vwap is not None and isfinite(quote_vwap) and quote_vwap > 0 else None
        market_now = time.time()
        market_epoch = quote_ms / 1000.0 if market_time_valid else (None if require_market_time else market_now)
        history_bars = None
        history_counter = getattr(getattr(self, "_indicator_engine", None), "history_count", None)
        if callable(history_counter):
            try:
                history_bars = max(0, int(history_counter(symbol)))
            except (TypeError, ValueError, OverflowError):
                pass
        direction_inputs = dict(indicators)
        if live_price is not None:
            direction_inputs.update(ltp=live_price, price=live_price)
        if exchange_vwap is not None:
            direction_inputs["exchange_vwap"] = exchange_vwap
        direction_inputs.update(
            futures_volume_ratio=futures_volume_ratio,
            vwap_slope=vwap_slope,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            ema_50=ema_50,
        )
        derived_direction, derived_confidence, derived_reasons = self._derive_context_direction(
            direction_inputs,
            role=role,
        )
        horizon_state = self._classify_directional_horizons(direction_inputs)
        if require_market_time and (market_epoch is None or market_now - market_epoch > self._live_context_max_age_seconds()):
            derived_direction, derived_confidence, derived_reasons = None, 0.0, ["underlying_market_time_unavailable_or_stale"]
        stabilised = self._stabilize_context_direction(
            symbol=symbol,
            role=role,
            direction=derived_direction,
            confidence=derived_confidence,
            reasons=derived_reasons,
            market_epoch=market_epoch,
        )
        derived_direction = stabilised["direction"]
        derived_confidence = stabilised["confidence"]
        derived_reasons = stabilised["reasons"]
        self._context_snapshot_version = int(getattr(self, "_context_snapshot_version", 0) or 0) + 1
        snapshot_version = self._context_snapshot_version
        snapshot = {
            "symbol": symbol, "role": role, "context_kind": context_kind, "timestamp": market_epoch,
            "context_snapshot_version": snapshot_version,
            "history_bars": history_bars,
            "ltp": live_price, "close": _num("close", "ltp", "price"),
            "last_tick_ts_ms": quote_ms if market_time_valid else None,
            "context_market_time_valid": market_time_valid if require_market_time or quote_ms is not None else None,
            "vwap": exchange_vwap if exchange_vwap is not None else _num("exchange_vwap", "session_vwap", "vwap"),
            "vwap_source": (
                "active_future_quote_vwap"
                if role == "futures_context"
                and (exchange_vwap is not None or (not require_market_time and _num("exchange_vwap") is not None))
                else "unverified_derived"
            ),
            "ema_fast": ema_fast,
            "ema_slow": ema_slow, "ema_50": ema_50,
            "ema_fast_source": ema_fast_source,
            "ema_slow_source": ema_slow_source,
            "ema_50_source": ema_50_source,
            "adx": _num("adx"), "atr": _num("atr"), "volume": _num("volume"),
            "avg_volume": _num("avg_volume"), "futures_volume_ratio": futures_volume_ratio,
            "vwap_slope": vwap_slope,
            "session_bias": horizon_state["session_bias"],
            "current_structure": horizon_state["current_structure"],
            "horizon_disagreement": horizon_state["horizon_disagreement"],
            "horizon_data_reliable": horizon_state["horizon_data_reliable"],
            "direction_bias": derived_direction,
            "underlying_direction_bias": derived_direction,
            "underlying_direction_confidence": derived_confidence,
            "direction_score_kind": "evidence_corroboration_not_probability",
            "direction_context_reasons": derived_reasons,
            "context_timestamp_epoch": market_epoch,
            "regime": indicators.get("regime") or indicators.get("market_regime"),
            "futures_volume_ratio_source": futures_volume_ratio_source,
            "vwap_slope_source": vwap_slope_source,
            "direction_last_conclusive_at": stabilised["last_conclusive_at"],
            "direction_reversal_candidate": stabilised["reversal_candidate"],
            "direction_reversal_since": stabilised["reversal_since"],
            "direction_reversal_observations": stabilised["reversal_observations"],
            "direction_reversal_last_observation_at": stabilised["reversal_last_observation_at"],
        }
        self._latest_context_snapshots[role] = snapshot
        direction_available = derived_direction in {"CE", "PE"}
        log_state_change(
            log,
            f"context_direction_state:{role}:{symbol}",
            (direction_available, derived_direction if direction_available else None),
            msg=(
                f"CONTEXT_DIRECTION_STATE role={role} symbol={symbol} "
                f"available={direction_available} direction={derived_direction} "
                f"reasons={','.join(derived_reasons)} close={snapshot['close']} "
                f"vwap={snapshot['vwap']} ema_fast={ema_fast} ema_slow={ema_slow} "
                f"ema_50={ema_50} vwap_slope={vwap_slope} "
                f"session_bias={horizon_state['session_bias']} "
                f"current_structure={horizon_state['current_structure']} "
                f"atr={snapshot['atr']}"
            ),
            extra={
                "event": "CONTEXT_DIRECTION_STATE",
                "role": role,
                "symbol": symbol,
                "available": direction_available,
                "direction": derived_direction,
            },
        )

    def _stabilize_context_direction(
        self,
        *,
        symbol: str,
        role: str,
        direction: str | None,
        confidence: float,
        reasons: list[str],
        market_epoch: float | None,
    ) -> dict[str, t.Any]:
        """Keep each source stable; count only distinct market-time observations."""
        now_ts = time.time()
        previous = getattr(self, "_latest_context_snapshots", {}).get(role, {})
        if str(previous.get("symbol") or "") != symbol:
            previous = {}
        previous_direction = str(previous.get("direction_bias") or "").upper()
        if previous_direction not in {"CE", "PE"}:
            previous_direction = ""
        candidate = str(direction or "").upper()
        if candidate not in {"CE", "PE"}:
            candidate = ""
        try:
            previous_confidence = float(
                previous.get("underlying_direction_confidence") or 0.0
            )
        except (TypeError, ValueError):
            previous_confidence = 0.0
        try:
            last_conclusive_at = float(
                previous.get("direction_last_conclusive_at") or now_ts
            )
        except (TypeError, ValueError):
            last_conclusive_at = now_ts

        stable = {
            "direction": direction,
            "confidence": confidence,
            "reasons": list(reasons),
            "last_conclusive_at": now_ts if candidate else last_conclusive_at,
            "reversal_candidate": None,
            "reversal_since": None,
            "reversal_observations": 0,
            "reversal_last_observation_at": None,
        }
        if not previous_direction:
            return stable
        if candidate == previous_direction:
            return stable
        if not candidate:
            tie_grace_seconds = max(
                0.0,
                self._env_float("STRATEGY_CONTEXT_TIE_GRACE_SECONDS", 5.0),
            )
            stable["last_conclusive_at"] = last_conclusive_at
            if now_ts - last_conclusive_at <= tie_grace_seconds:
                stable.update(
                    direction=previous_direction,
                    confidence=min(previous_confidence, max(0.50, confidence)),
                    reasons=[*reasons, "direction_tie_hysteresis"],
                )
            return stable

        prior_candidate = str(
            previous.get("direction_reversal_candidate") or ""
        ).upper()
        try:
            prior_since = float(previous.get("direction_reversal_since") or now_ts)
        except (TypeError, ValueError):
            prior_since = now_ts
        try:
            prior_observations = int(
                previous.get("direction_reversal_observations") or 0
            )
        except (TypeError, ValueError):
            prior_observations = 0
        previous_observation = _safe_float_value(
            previous.get("direction_reversal_last_observation_at")
        )
        observation_is_new = (
            market_epoch is not None
            and isfinite(market_epoch)
            and (previous_observation is None or market_epoch > previous_observation)
        )
        same_candidate = prior_candidate == candidate
        reversal_since = prior_since if same_candidate else market_epoch
        reversal_observations = prior_observations if same_candidate else 0
        last_observation = previous_observation if same_candidate else None
        if observation_is_new:
            reversal_observations += 1
            last_observation = market_epoch
        confirm_seconds = max(
            0.0,
            self._env_float("STRATEGY_CONTEXT_REVERSAL_CONFIRM_SECONDS", 15.0),
        )
        try:
            min_observations = max(
                1,
                int(
                    float(
                        os.getenv(
                            "STRATEGY_CONTEXT_REVERSAL_MIN_OBSERVATIONS", "3"
                        )
                        or "3"
                    )
                ),
            )
        except (TypeError, ValueError):
            min_observations = 3
        if (
            observation_is_new
            and market_epoch is not None
            and reversal_since is not None
            and market_epoch - reversal_since >= confirm_seconds
            and reversal_observations >= min_observations
        ):
            stable["reasons"] = [*reasons, "direction_reversal_confirmed"]
            return stable

        stable.update(
            direction=previous_direction,
            confidence=min(previous_confidence, confidence, 0.60),
            reasons=[*reasons, "direction_reversal_pending"],
            last_conclusive_at=last_conclusive_at,
            reversal_candidate=candidate,
            reversal_since=reversal_since,
            reversal_observations=reversal_observations,
            reversal_last_observation_at=last_observation,
        )
        return stable

    def can_evaluate_verified_reversal(self) -> bool:
        """Allow evaluating an enabled structural range reversal, not approving it.

        The combiner must still attest completed futures structure, option flow,
        executable economics and the absolute risk ceiling before any order.
        Ordinary SMC/VWAP/ORB entries retain their strict direction contract.
        """
        if not range_vwap_entry_enabled():
            return False
        disabled = getattr(self, "_disabled_strategies", set()) or set()
        return any(
            str(getattr(strategy, "name", "") or "") not in disabled
            and normalize_strategy_name(getattr(strategy, "name", ""))
            == "range_vwap_reclaim"
            for strategy in (getattr(self, "_strategies", ()) or ())
        )

    @staticmethod
    def _classify_directional_horizons(
        indicators: t.Mapping[str, t.Any],
    ) -> dict[str, t.Any]:
        """Separate cumulative session VWAP bias from EMA9/21 structure."""

        def _f(key: str) -> float | None:
            value = indicators.get(key)
            if value is None:
                return None
            try:
                parsed = float(value)
                return parsed if isfinite(parsed) else None
            except (TypeError, ValueError, OverflowError):
                return None

        close = _f("close") or _f("ltp") or _f("price")
        ema_fast = _f("ema_fast") or _f("ema_9") or _f("ema9")
        ema_slow = _f("ema_slow") or _f("ema_21") or _f("ema21")
        underlying_atr = _f("atr")
        noise_setting = parse_float_env(
            os.getenv("STRATEGY_CONTEXT_PRICE_NOISE_FLOOR_ATR"), 0.05
        )
        noise_floor_atr = (
            min(0.20, max(0.0, noise_setting)) if isfinite(noise_setting) else 0.05
        )
        noise_points = (
            noise_floor_atr * underlying_atr
            if underlying_atr is not None and underlying_atr > 0.0
            else 0.0
        )
        current_structure = None
        if ema_fast is not None and ema_slow is not None:
            if abs(ema_fast - ema_slow) > noise_points:
                current_structure = "CE" if ema_fast > ema_slow else "PE"

        raw_slope = indicators.get("vwap_slope")
        session_bias = None
        session_bias_reliable = raw_slope is None
        slope_unreliable = False
        if raw_slope is not None:
            vwap_slope = _f("vwap_slope")
            if vwap_slope is None:
                slope_unreliable = True
                session_bias_reliable = False
            else:
                vwap_slope_noise_pct = (
                    100.0 * noise_points / abs(close)
                    if close is not None and close > 0 and noise_points > 0
                    else 0.0
                )
                if vwap_slope_noise_pct > 0 and abs(vwap_slope) <= vwap_slope_noise_pct:
                    session_bias_reliable = True
                elif vwap_slope > 0:
                    session_bias = "CE"
                    session_bias_reliable = True
                elif vwap_slope < 0:
                    session_bias = "PE"
                    session_bias_reliable = True
                else:
                    session_bias_reliable = True

        horizon_disagreement = bool(
            session_bias in {"CE", "PE"}
            and current_structure in {"CE", "PE"}
            and session_bias != current_structure
        )
        horizon_data_reliable = bool(
            current_structure in {"CE", "PE"}
            and session_bias_reliable
            and not slope_unreliable
        )
        return {
            "session_bias": session_bias,
            "current_structure": current_structure,
            "horizon_disagreement": horizon_disagreement,
            "horizon_data_reliable": horizon_data_reliable,
            "session_bias_unreliable": slope_unreliable,
        }

    def _derive_context_direction(
        self, indicators: t.Mapping[str, t.Any], *, role: str
    ) -> tuple[str | None, float, list[str]]:
        def _f(key: str) -> float | None:
            value = indicators.get(key)
            if value is None:
                return None
            try:
                parsed = float(value)
                return parsed if isfinite(parsed) else None
            except (TypeError, ValueError, OverflowError):
                return None
        close = _f("close") or _f("ltp") or _f("price")
        ltp = _f("ltp") or _f("last_price") or _f("price")
        previous_close = _f("previous_close") or _f("prev_close") or _f("previous_price")
        # Session location must use a session anchor. Generic candle-open data
        # is too short-horizon to define the underlying market direction.
        day_open = _f("day_open") or _f("session_open") or _f("first_ltp")
        recent_ltp_delta = _f("recent_ltp_delta") or _f("net_change") or _f("price_change_pct")
        tick_slope = _f("tick_slope")
        vwap = _f("exchange_vwap") or _f("session_vwap") or _f("vwap")
        ema_fast = _f("ema_fast") or _f("ema_9") or _f("ema9")
        ema_slow = _f("ema_slow") or _f("ema_21") or _f("ema21")
        ema_50 = _f("ema_50") or _f("ema50")
        vwap_slope = _f("vwap_slope")
        futures_volume_ratio = _f("futures_volume_ratio")
        horizon_state = StrategyManager._classify_directional_horizons(indicators)
        underlying_atr = _f("atr")
        # Normalise price-space comparisons only; VWAP/EMA slope input units
        # are not interchangeable with underlying price units.
        noise_setting = parse_float_env(
            os.getenv("STRATEGY_CONTEXT_PRICE_NOISE_FLOOR_ATR"), 0.05
        )
        noise_floor_atr = (
            min(0.20, max(0.0, noise_setting)) if isfinite(noise_setting) else 0.05
        )
        noise_points = (
            noise_floor_atr * underlying_atr
            if underlying_atr is not None and underlying_atr > 0.0
            else 0.0
        )
        reasons: list[str] = []
        location_votes: list[str] = []
        trend_votes: list[str] = []

        def _vote_from_pair(
            lhs: float | None,
            rhs: float | None,
            *,
            up_reason: str,
            down_reason: str,
            bucket: list[str],
        ) -> None:
            if lhs is None or rhs is None:
                return
            if abs(lhs - rhs) <= noise_points:
                if noise_points > 0.0:
                    reasons.append("direction_price_inside_atr_noise_floor")
                return
            if lhs > rhs:
                bucket.append("CE")
                reasons.append(up_reason)
            elif lhs < rhs:
                bucket.append("PE")
                reasons.append(down_reason)

        _vote_from_pair(
            close,
            vwap,
            up_reason="close_above_vwap",
            down_reason="close_below_vwap",
            bucket=location_votes,
        )
        _vote_from_pair(
            close,
            ema_50,
            up_reason="close_above_ema50",
            down_reason="close_below_ema50",
            bucket=location_votes,
        )
        _vote_from_pair(
            close,
            previous_close,
            up_reason="close_above_previous_close",
            down_reason="close_below_previous_close",
            bucket=location_votes,
        )
        _vote_from_pair(
            ltp,
            day_open,
            up_reason="ltp_above_open",
            down_reason="ltp_below_open",
            bucket=location_votes,
        )
        # EMA crossovers within the same ATR-scaled noise floor are neutral,
        # not reliable opposing votes against a larger price displacement.
        # current_structure is EMA9/21 only; session VWAP slope is session_bias.
        _vote_from_pair(
            ema_fast,
            ema_slow,
            up_reason="ema_fast_above_slow",
            down_reason="ema_fast_below_slow",
            bucket=trend_votes,
        )
        if horizon_state["current_structure"] == "CE":
            reasons.append("current_structure_ce")
        elif horizon_state["current_structure"] == "PE":
            reasons.append("current_structure_pe")
        # get_session_vwap_slope returns percentage points, not index points.
        # Convert the ATR noise floor into percentage space before comparing.
        vwap_slope_noise_pct = (
            100.0 * noise_points / abs(close)
            if close is not None and close > 0 and noise_points > 0
            else 0.0
        )
        if horizon_state["session_bias_unreliable"]:
            reasons.append("session_bias_unreliable")
        elif vwap_slope is not None:
            if vwap_slope_noise_pct > 0 and abs(vwap_slope) <= vwap_slope_noise_pct:
                reasons.append("vwap_slope_inside_atr_noise_floor")
            elif vwap_slope > 0:
                reasons.append("vwap_slope_positive")
                reasons.append("session_bias_ce")
            elif vwap_slope < 0:
                reasons.append("vwap_slope_negative")
                reasons.append("session_bias_pe")
        if role == "futures_context" and futures_volume_ratio is not None and futures_volume_ratio >= 1.0:
            reasons.append("futures_volume_active")

        delta_signal = recent_ltp_delta if recent_ltp_delta not in (None, 0.0) else tick_slope
        tick_side: str | None = None
        if delta_signal is not None:
            if delta_signal > 0:
                tick_side = "CE"
                reasons.append("tick_slope_positive")
            elif delta_signal < 0:
                tick_side = "PE"
                reasons.append("tick_slope_negative")

        def _family_side(votes: list[str], family: str) -> str | None:
            if not votes:
                return None
            sides = set(votes)
            if len(sides) == 1:
                return votes[0]
            reasons.append(f"{family}_conflict")
            return None

        location_side = _family_side(location_votes, "price_location")
        trend_side = _family_side(trend_votes, "trend_structure")
        # EMA9/21 owns current_structure when it is conclusive. Session slope
        # stays background bias then, and is not mixed into the trend bucket.
        # If EMA structure is not yet available, keep the prior warmup path:
        # a conclusive session bias may corroborate location rather than
        # becoming a new hard blocker.
        if trend_side is None and horizon_state["current_structure"] is None:
            session_bias = horizon_state["session_bias"]
            if session_bias in {"CE", "PE"}:
                trend_side = session_bias
                reasons.append("current_structure_unavailable")
                reasons.append("session_bias_trend_fallback")
        if location_side is None or trend_side is None:
            return None, 0.0, [*reasons, "direction_requires_location_and_trend"]
        if location_side != trend_side:
            return None, 0.0, [*reasons, "direction_family_conflict"]
        if horizon_state["horizon_disagreement"]:
            reasons.append("horizon_disagreement")
            # Reliable disagreement is not missing data and is not TRANSITION.
            # LIVE remains fail-closed until an isolated research candidate is
            # explicitly authorized.
            if not (
                horizon_state["horizon_data_reliable"]
                and horizon_disagreement_research_enabled()
            ):
                return None, 0.0, reasons
            reasons.append("horizon_disagreement_research_candidate")

        side = trend_side
        # An ordinal corroboration score, not a calibrated win probability.
        # Both location and trend families must already agree.
        evidence_score = min(
            0.95,
            0.80
            + 0.02 * max(0, len(location_votes) - 1)
            + 0.02 * max(0, len(trend_votes) - 1),
        )
        if tick_side == side:
            evidence_score = min(0.95, evidence_score + 0.03)
        elif tick_side is not None:
            evidence_score = max(0.50, evidence_score - 0.03)
            reasons.append("tick_direction_disagrees")
        return side, round(evidence_score, 2), reasons

    @staticmethod
    def _context_direction_valid(ctx: t.Mapping[str, t.Any]) -> bool:
        return str(ctx.get("direction_bias") or ctx.get("underlying_direction_bias") or "").upper() in {"CE", "PE"}

    @staticmethod
    def _context_tick_age_seconds(ctx: t.Mapping[str, t.Any]) -> float | None:
        return resolve_tick_age_seconds(ctx)

    def _strategy_required_indicator_union(self) -> set[str]:
        required = set(getattr(self, "_required_indicators", set()) or set())
        try:
            for names in getattr(self, "_strategy_required_indicators", {}).values():
                required.update(str(name) for name in names if name)
        except Exception as exc:
            log.warning("STRATEGY_REQUIRED_INDICATOR_UNION_FAILED error=%s", exc, extra={"event": "STRATEGY_REQUIRED_INDICATOR_UNION_FAILED"})
        required.update({"symbol","ltp","price","close","open","high","low","vwap","exchange_vwap","atr","volume","avg_volume","direction_bias","underlying_direction_bias","underlying_direction_confidence","context_age_seconds","futures_volume_ratio","futures_vwap","futures_vwap_slope","ema_fast","ema_slow","ema_50","vwap_slope","bos_confirmed","choch_confirmed","retest_confirmed","premium_reclaim","bullish_reversal","liquidity_sweep_confirmed","liquidity_sweep_confirmed_bear","prior_swing_low","prior_swing_high","spread_pct","bid","ask","selected_ce","selected_pe","is_selected_option","strike_distance_from_atm","data_age_seconds","stale_data_used"})
        return required

    @staticmethod
    def _regime_shadow_context(
        raw: RegimeSnapshot | None, gate_decision: RegimeDecision | None = None,
    ) -> dict[str, t.Any]:
        adjustments = raw.adjustments if isinstance(raw, RegimeSnapshot) else {}
        has_v2 = "shadow_transition_candidate_v2" in adjustments
        context = {
            "regime_shadow_transition": adjustments.get("shadow_transition_candidate"),
            "regime_shadow_transition_v2": adjustments.get("shadow_transition_candidate_v2"),
            "regime_shadow_broader_side": adjustments.get("shadow_broader_trend_side") if has_v2 else None,
            "regime_shadow_bar_timestamp": adjustments.get("completed_bar_timestamp") if has_v2 else None,
            "regime_research_proof": None,
        }
        # Separate snapshot reads do not prove which evidence owned a gate decision.
        if not isinstance(raw, RegimeSnapshot) or gate_decision is None or gate_decision.raw_snapshot is not raw:
            return context
        stable = gate_decision.stable_snapshot

        def finite_number(value: object) -> float | None:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return None
            try:
                result = float(value)
            except OverflowError:
                return None
            return result if isfinite(result) else None

        risk = finite_number(adjustments.get("volatility_risk_confidence"))
        side = adjustments.get("futures_structure_side")
        bar_at = finite_number(adjustments.get("completed_bar_timestamp"))
        decided_at = finite_number(gate_decision.decided_at)
        context["regime_research_proof"] = {
            "source": "atomic_gate_decision",
            "raw_regime": raw.regime if isinstance(raw.regime, str) else None,
            "raw_reason": raw.reason if isinstance(raw.reason, str) else None,
            "raw_symbol": raw.symbol if isinstance(raw.symbol, str) else None,
            "raw_updated_at": finite_number(raw.updated_at),
            "raw_completed_bar_timestamp": bar_at,
            "raw_context_bar_age_seconds": (
                finite_number(decided_at - bar_at)
                if decided_at is not None and bar_at is not None
                else None
            ),
            "volatility_risk_confidence": risk if risk is not None and 0 <= risk <= 1 else None,
            "futures_structure_side": side if isinstance(side, str) and side in ("CE", "PE") else None,
            "stable_regime": stable.regime if isinstance(stable, RegimeSnapshot) and isinstance(stable.regime, str) else None,
            "stable_updated_at": finite_number(stable.updated_at) if isinstance(stable, RegimeSnapshot) else None,
            "gate_decided_at": decided_at,
            **{
                key: adjustments.get(key)
                if type(adjustments.get(key)) is bool
                else None
                for key in ("futures_context_data_ready", "futures_context_hazard")
            },
            "context_only_denial": gate_decision.context_only_denial,
            "intrabar_safety_status": gate_decision.intrabar_safety_status,
            "context_only_live": gate_decision.context_only_live,
            **{
                key: adjustments[key]
                for key in ("structural_selection_policy", "futures_structure_status", "futures_trend_failures", "futures_range_failures")
                if key in adjustments
            },
        }
        return context

    def _observe_denied_range_research(
        self, symbol: str, regime_manager: t.Any, *,
        runner_quote: t.Mapping[str, t.Any] | None = None,
        blocked_reason: str = "canonical_regime_gate_block",
        regime_gate_allowed: bool | None = False,
        gate_decision: RegimeDecision | None = None,
    ) -> None:
        """Record selected-contract observations without running a live strategy."""
        if classify_symbol_role(symbol) != "tradable_option" or self._data_hub is None:
            return
        try:
            basket = self._data_hub.get_active_contract_basket()
            selection = active_contract_selection_from_basket(basket)
            ce, pe = selection.selected_ce, selection.selected_pe
            if normalize_symbol(symbol) not in {
                normalize_symbol(str(ce or "")), normalize_symbol(str(pe or ""))
            }:
                return
            future = canonical_nifty_future_symbol(selection.futures_symbol)
            if future is None:
                return
            if gate_decision is not None:
                stable, raw = gate_decision.stable_snapshot, gate_decision.raw_snapshot
            else:
                stable = regime_manager.get_latest_snapshot() if regime_manager is not None else None
                raw_getter = getattr(regime_manager, "get_raw_snapshot", None)
                raw = raw_getter() if callable(raw_getter) else None
            stable_name = getattr(stable, "regime", None)
            raw_name = getattr(raw, "regime", None)
            context = {
                "decision_at": datetime.now(timezone.utc),
                "active_futures_symbol": future,
                "selected_ce": ce,
                "selected_pe": pe,
                "regime": raw_name or stable_name or "UNKNOWN",
                "regime_raw": raw_name,
                "regime_gate_allowed": regime_gate_allowed,
                "regime_transition_pending": normalize_regime(raw_name) is not normalize_regime(stable_name),
                **self._regime_shadow_context(raw, gate_decision),
            }
            if isinstance(raw, RegimeSnapshot) and gate_decision is not None and gate_decision.raw_snapshot is raw:
                context["watch_unknown_status"] = raw.adjustments.get("shadow_continuation_status")
                context["watch_unknown_confirmed"] = raw.adjustments.get("shadow_continuation_confirmed")
                context["watch_unknown_side"] = raw.adjustments.get("shadow_continuation_side")
            # Keep one runner observation, never combine it with a later book.
            if isinstance(runner_quote, t.Mapping):
                age = _safe_float_value(runner_quote.get("data_age_seconds"))
                if (age is not None and 0 <= age <= 1.5
                    and not isinstance(runner_quote.get("data_age_seconds"), bool)
                    and runner_quote.get("tradable_quote") is True
                    and runner_quote.get("quote_depth_valid") is True
                    and not runner_quote.get("stale_data_used")):
                    context.update({k: runner_quote.get(k) for k in (
                        "bid", "ask", "bid_qty", "ask_qty", "data_age_seconds",
                        "tradable_quote", "quote_depth_valid",
                    )})
                    context["quote_source"] = "runner_context"
            # Lot metadata remains broker-owned.
            metadata = (
                basket.get("metadata")
                if isinstance(basket, t.Mapping)
                else getattr(basket, "metadata", None)
            )
            lots = (
                metadata.get("option_lot_size_by_symbol")
                if isinstance(metadata, t.Mapping)
                and metadata.get("source") == "instrument_manager"
                else None
            )
            lot = (
                lots.get(normalize_symbol(symbol))
                if isinstance(lots, t.Mapping)
                else None
            )
            if type(lot) is int and 0 < lot < 10000:
                context["lot_size"] = lot
            else:
                metadata_getter = getattr(
                    self._data_hub, "get_option_contract_metadata", None
                )
                row = metadata_getter(symbol) if callable(metadata_getter) else None
                if (
                    isinstance(row, t.Mapping)
                    and str(row.get("name") or "").upper() == "NIFTY"
                    and str(row.get("instrument_type") or "").upper() == symbol[-2:]
                ):
                    raw_lot = row.get("lot_size")
                    lot_size = _safe_float_value(raw_lot)
                    if (
                        lot_size is not None
                        and isfinite(lot_size)
                        and 0 < lot_size < 10000
                        and lot_size.is_integer()
                        and not isinstance(raw_lot, bool)
                    ):
                        context["lot_size"] = int(lot_size)
            if (
                gate_decision is not None and not gate_decision.bypassed
                and not gate_decision.allowed
                and blocked_reason == "canonical_regime_gate_block"
            ):
                try:
                    record_regime_denial_sample(
                        self, symbol=symbol, context=context,
                        gate_reasons=gate_decision.reasons, at=context["decision_at"],
                    )
                except Exception:
                    pass  # Evidence sampling must not prevent the existing watches.
            if (
                gate_decision is not None
                and not gate_decision.bypassed
                and (
                    (not gate_decision.allowed and blocked_reason == "canonical_regime_gate_block")
                    or (gate_decision.allowed and blocked_reason in {"scoped_pending_trend_evaluation", "scoped_unknown_retest_evaluation"})
                )
                and (
                    (
                        normalize_regime(raw_name) is MarketRegime.TREND
                        and normalize_regime(stable_name) in {MarketRegime.RANGE, MarketRegime.UNKNOWN}
                        and {reason for reason in gate_decision.reasons if not reason.startswith("ctx_")} in (
                            {"regime_transition_unconfirmed"},
                            {"regime_guarded_vwap_retest_only", "regime_guarded_pending_trend_retest"},
                        )
                    )
                    or (
                        normalize_regime(raw_name) is MarketRegime.UNKNOWN
                        and normalize_regime(stable_name) in {MarketRegime.TREND, MarketRegime.RANGE, MarketRegime.UNKNOWN}
                        and context.get("watch_unknown_status") == "futures_efficiency_only"
                        and (
                            (
                                context.get("watch_unknown_confirmed") is True
                                and {reason for reason in gate_decision.reasons if not reason.startswith("ctx_")} in (
                                    {"regime_unknown", "confidence_below_floor"},
                                    {"regime_unknown"}, {"regime_guarded_vwap_retest_only"},
                                )
                            )
                            or (
                                context.get("watch_unknown_confirmed") is False
                                and not gate_decision.allowed
                                and {reason for reason in gate_decision.reasons if not reason.startswith("ctx_")} in (
                                    {"regime_unknown", "confidence_below_floor"}, {"regime_unknown"},
                                )
                            )
                        )
                    )
                    or structural_ambiguity_watch_eligible(context, gate_decision.reasons)
                )
            ):
                try:
                    # Only classified, fresh, active-contract snapshots qualify.
                    # The canonical direction arbiter remains the single authority;
                    # do not derive a new direction from option prices or raw ADX.
                    at = context["decision_at"]
                    snapshots = getattr(self, "_latest_context_snapshots", {})
                    observations = []
                    local_watch_snapshots = []
                    watch_sources = {}
                    pending_reversal = False
                    for role, expected_symbol in (("spot_context", "NSE:NIFTY"), ("futures_context", future)):
                        ctx = snapshots.get(role, {})
                        if not isinstance(ctx, t.Mapping):
                            ctx = {}
                        valid_identity = (
                            normalize_symbol(str(ctx.get("symbol") or "")) == expected_symbol
                        )
                        tick_ms = _safe_float_value(ctx.get("last_tick_ts_ms"))
                        fresh = (
                            valid_identity and tick_ms is not None
                            and isfinite(tick_ms) and tick_ms > 10_000_000_000
                            and 0 <= at.timestamp() - tick_ms / 1000 <= 2.0
                            and _context_snapshot_fresh(ctx, max_age_seconds=2.0, now_ts=at.timestamp())
                        )
                        pending_reversal |= bool(fresh and ctx.get("direction_reversal_candidate"))
                        direction = str(ctx.get("direction_bias") or ctx.get("underlying_direction_bias") or "").upper()
                        confidence = _safe_float_value(ctx.get("underlying_direction_confidence"))
                        age_s = self._context_tick_age_seconds(ctx) if fresh else None
                        if fresh and age_s is not None and isfinite(age_s) and 0 <= age_s <= 2:
                            local_watch_snapshots.append((ctx, direction, age_s))
                        if (
                            fresh and direction in {"CE", "PE"}
                            and confidence is not None and isfinite(confidence)
                            and 0 <= confidence <= 1
                            and age_s is not None and isfinite(age_s) and 0 <= age_s <= 2
                        ):
                            observations.append(UnderlyingDirectionObservation(direction, confidence, age_s, role))
                        else:
                            observations.append(None)
                        watch_sources[role] = {
                            "snapshot": dict(ctx),
                            "fresh": fresh,
                            "observation_bias": observations[-1].bias if observations[-1] is not None else None,
                            "age_seconds": age_s,
                        }
                    resolved = arbitrate_underlying_direction(*observations, pending_reversal=pending_reversal)
                    context.update({
                        "watch_direction_reason": resolved.reason,
                        "watch_direction": resolved.executable_bias,
                        "watch_direction_confidence": resolved.observation.confidence if resolved.observation is not None else None,
                        "watch_direction_age_seconds": resolved.context_age_seconds,
                        "_research_direction_sources": watch_sources,
                    })
                    # Separate same-horizon evidence from session location.
                    # Only a single missing canonical source with an explicit
                    # session-VWAP location conflict is a local research case.
                    # Never replace the canonical bias or synthesize confidence.
                    local_side = resolved.executable_bias
                    if (
                        resolved.reason == "single_fresh_underlying_source"
                        and local_side in {"CE", "PE"}
                        and len(local_watch_snapshots) == 2
                        and not pending_reversal
                    ):
                        local_location = "close_above_ema50" if local_side == "CE" else "close_below_ema50"
                        opposite_session = "close_below_vwap" if local_side == "CE" else "close_above_vwap"
                        local_structure = "current_structure_ce" if local_side == "CE" else "current_structure_pe"
                        valid_local_pair = True
                        for ctx, canonical_side, _age in local_watch_snapshots:
                            raw_reasons = ctx.get("direction_context_reasons")
                            codes = set(r for r in raw_reasons if isinstance(r, str)) if isinstance(raw_reasons, (tuple, list)) else set()
                            valid_local_pair &= (
                                ctx.get("current_structure") == local_side
                                and {local_location, local_structure} <= codes
                                and (
                                    canonical_side == local_side
                                    or (
                                        canonical_side not in {"CE", "PE"}
                                        and {"price_location_conflict", opposite_session} <= codes
                                    )
                                )
                            )
                        if valid_local_pair:
                            context["watch_local_direction"] = local_side
                            context["watch_local_direction_age_seconds"] = max(age for _, _, age in local_watch_snapshots)
                    record_early_trend_setup_watch(self, symbol=symbol, context=context, gate_reasons=gate_decision.reasons, at=at)
                except Exception as exc:
                    log_throttled(log, f"early_trend_watch_failed:{symbol}",
                        "EARLY_TREND_WATCH_FAILED symbol=%s error_type=%s", symbol, type(exc).__name__,
                        interval_sec=60.0, level=logging.WARNING)
            for strategy in self._strategies:
                if getattr(strategy, "name", "") != "RangeVWAPReclaim":
                    continue
                observer = getattr(strategy, "observe_research_excursion", None)
                if callable(observer):
                    observer(symbol, context, blocked_reason=blocked_reason)
                break
        except Exception as exc:
            log_throttled(log, f"range_denied_observation_failed:{symbol}",
                "RANGE_DENIED_OBSERVATION_FAILED symbol=%s error=%s", symbol, str(exc),
                interval_sec=60.0, level=logging.WARNING)

    def generate_signal(
        self,
        symbol: str,
        current_price: float,
        *,
        trace_id: str | None = None,
    ) -> Signal | None:
        """Generate a structurally qualified strategy signal.

        Args:
            symbol: Symbol evaluated for trading opportunities.
            current_price: Latest trade price for the symbol.

        Returns:
            Signal | None: Structurally qualified signal or ``None`` when absent.

        Raises:
            None.
        """

        symbol = normalize_symbol(symbol)
        symbol_role = classify_symbol_role(symbol)
        if symbol_role in {"spot_context", "futures_context"}:
            return _generate_context_only(self, symbol, current_price, symbol_role)
        symbol_norm = str(symbol or "").strip().upper()
        self._last_no_signal_decision_by_symbol.pop(symbol_norm, None)
        log.debug(
            "Entered StrategyManager.generate_signal",
            extra={"event": "strategy_generate", "symbol": symbol},
        )
        log.debug(
            "strategy_evaluation_start",
            extra={"event": "strategy_evaluation_start", "symbol": symbol},
        )
        no_signal_reasons: list[str] = []
        error_strategies: list[str] = []
        signals: list[Signal] = []
        signal_votes: list[tuple[Signal, StrategyEvidence]] = []
        range_reservations: list[tuple[str, str]] = []

        def _release_unforwarded_range(combined: Signal | None) -> None:
            result = (combined.metadata or {}) if combined is not None else {}
            approved = bool(result.get("is_approved"))
            origin = normalize_strategy_name(result.get("strategy") or result.get("strategy_name"))
            winner_setup = result.get("setup_id")
            # An approved result without a proven origin or Range setup is
            # ambiguous: keep the durable guard rather than risking a retry.
            if approved and (not origin or (origin == "range_vwap_reclaim" and not winner_setup)):
                return
            for side, setup_id in range_reservations:
                if approved and origin == "range_vwap_reclaim" and setup_id == winner_setup:
                    continue
                self.notify_entry_rejected(
                    "RangeVWAPReclaim", side, setup_id=setup_id,
                    reason="strategy_vote_not_forwarded",
                )

        disabled: list[str] = []
        empty: list[str] = []
        no_vote_reason_counts: dict[str, int] = {}
        errors: list[str] = []
        disabled_strategies_snapshot: list[str] = []
        signal_action: str | None = None
        exit_result = "no_signal"
        policy = HistoryReadinessPolicy.from_env()
        required_bars = int(getattr(self, "_required_candles", policy.option_eval_min_bars) or policy.option_eval_min_bars)
        history_count_fn = getattr(self._indicator_engine, "history_count", None)
        bars_available = (
            int(history_count_fn(symbol))
            if callable(history_count_fn)
            else len(self._indicator_engine.get_history(symbol) or [])
        )
        indicators_ready = bars_available >= required_bars
        hub_ready = None
        if self._data_hub is not None:
            hub_ready = bool(getattr(self._data_hub, "indicators_ready", False))
        required_for_eval = self._strategy_required_indicator_union()
        indicators_raw = self._indicator_engine.get_indicators(symbol, required_for_eval)
        if isinstance(indicators_raw, dict):
            indicators: dict[str, t.Any] = dict(indicators_raw)
        elif hasattr(indicators_raw, "items"):
            indicators = dict(indicators_raw)
        else:
            indicators = {}
            log_throttled(
                log,
                f"strategy_empty_indicators:{symbol}",
                "STRATEGY_EMPTY_INDICATORS symbol=%s",
                symbol,
                interval_sec=30.0,
                level=logging.INFO,
                extra={
                    "event": "STRATEGY_EMPTY_INDICATORS",
                    "symbol": symbol,
                    "required_indicator_count": len(required_for_eval),
                    "indicators_raw_type": type(indicators_raw).__name__,
                },
            )
        indicators["symbol_role"] = symbol_role
        history_ctx = build_strategy_history_context(
            symbol=symbol,
            indicator_engine=self._indicator_engine,
            data_hub=self._data_hub,
            runner_context=indicators,
        )
        indicators.update(history_ctx)
        vwap = indicators.get("vwap")
        avg_volume = indicators.get("avg_volume")
        required_missing = sorted(
            name for name in self._required_indicators if indicators.get(name) is None
        )
        strategy_missing = sorted(name for name in required_for_eval if indicators.get(name) is None and name not in {"symbol", "selected_ce", "selected_pe"})
        log_throttled(
            log,
            f"strategy_missing_indicators:{symbol}",
            "STRATEGY_REQUIRED_FIELDS_MISSING symbol=%s count=%s",
            symbol,
            len(strategy_missing),
            interval_sec=30.0,
            level=logging.DEBUG,
            extra={
                "event": "STRATEGY_REQUIRED_FIELDS_MISSING",
                "symbol": symbol,
                "strategy_missing": strategy_missing[:60],
            },
        )
        log.debug(
            "STRATEGY_MANAGER_ENTER",
            extra={
                "event": "STRATEGY_MANAGER_ENTER",
                "symbol": symbol,
                "trace_id": trace_id,
                "indicators_ready": indicators_ready,
                "bars_available": bars_available,
                "required_bars": required_bars,
                "hub_indicators_ready": hub_ready,
                "vwap": vwap,
                "avg_volume": avg_volume,
                "required_indicators_missing": required_missing,
                "active_strategies_count": len(self._strategies),
                "required_indicator_count": len(required_for_eval),
                "strategy_required_indicator_count": len(required_for_eval - set(self._required_indicators)),
                "required_indicators_sample": sorted(required_for_eval)[:40],
            },
        )
        if not indicators_ready:
            no_signal_reasons.append("global_indicators_not_ready_diagnostic_only")
            log_throttled(
                log,
                key=f"indicators_not_ready_diagnostic:{symbol}",
                msg="indicators_not_ready_diagnostic",
                interval_sec=120.0,
                level=10,
                extra={
                    "event": "indicators_not_ready_diagnostic",
                    "symbol": symbol,
                    "trace_id": trace_id,
                    "bars": bars_available,
                    "required": required_bars,
                },
            )

        def _emit_strategy_exit() -> None:
            """Emit terminal strategy manager summary. Args: none. Returns: none. Raises: none."""
            log.debug(
                "STRATEGY_MANAGER_EXIT",
                extra={
                    "event": "STRATEGY_MANAGER_EXIT",
                    "symbol": symbol,
                    "trace_id": trace_id,
                    "result": exit_result,
                    "signal_action": signal_action,
                    "approval_path": None,
                    "no_signal_reasons": no_signal_reasons,
                    "disabled_strategies": disabled_strategies_snapshot,
                    "error_strategies": error_strategies,
                },
            )

        def _log_reject(
            reason_code: str, context: dict[str, t.Any] | None = None
        ) -> None:
            """Args: reason_code, context. Returns: None. Raises: Exception."""
            try:
                payload = {
                    "event": "strategy_no_signal_reject",
                    "symbol": symbol,
                    "reason_code": reason_code,
                }
                if context:
                    payload.update(context)
                log.debug(
                    "VWAP_PRO_REJECT | reason=%s",
                    reason_code,
                    extra=payload,
                )
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failure in StrategyManager._log_reject: %s",
                    exc,
                    exc_info=exc,
                    extra={
                        "event": "strategy_no_signal_reject_error",
                        "symbol": symbol,
                        "reason_code": reason_code,
                    },
                )

        def _emit_no_signal(
            reason_code: str, context: dict[str, t.Any] | None = None
        ) -> None:
            """Args: reason_code, context. Returns: None. Raises: Exception."""
            try:
                payload = {
                    "event": "strategy_no_signal",
                    "symbol": symbol,
                    "reason_code": reason_code,
                }
                if context:
                    payload.update(context)
                throttle_key = f"strategy_no_signal_{symbol}_{reason_code}"
                log_throttled(
                    log,
                    throttle_key,
                    f"📉 NO SIGNAL | symbol={symbol} reason={reason_code}",
                    level=10,
                    interval_sec=60.0,
                    extra=payload,
                )
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failure in StrategyManager._emit_no_signal: %s",
                    exc,
                    exc_info=exc,
                    extra={
                        "event": "strategy_no_signal_emit_error",
                        "symbol": symbol,
                        "reason_code": reason_code,
                    },
                )

        regime_manager = self._regime_manager
        regime_snapshot: RegimeSnapshot | None = None
        gate_decision: RegimeDecision | None = None
        adjustments: dict[str, t.Any] = {}
        regime_scale = 1.0
        regime_allowed: bool | None = None
        regime_reasons: tuple[str, ...] = ()
        if regime_manager is not None:
            gate_context = {"component": "strategy_manager", "symbol": symbol}
            try:
                if isinstance(regime_manager, MarketRegimeManager):
                    gate_decision = regime_manager.evaluate_trade(context={**gate_context, "vwap_retest_probe": True, "context_only_live": regime_context_only_live_enabled()})
                    allowed = gate_decision.allowed
                    reasons = gate_decision.reasons
                    regime_snapshot = gate_decision.execution_snapshot
                else:
                    # Compatibility for non-production regime providers.
                    allowed = regime_manager.can_trade(context=gate_context)
                    reasons = tuple(regime_manager.get_filter_reasons())
                    execution_snapshot = getattr(regime_manager, "get_execution_snapshot", None)
                    regime_snapshot = execution_snapshot() if callable(execution_snapshot) else regime_manager.get_latest_snapshot()
                regime_allowed = bool(allowed)
                regime_reasons = tuple(reasons)
                self._log_regime_gate_decision(
                    symbol=symbol,
                    allowed=allowed,
                    reasons=reasons,
                    snapshot=regime_snapshot,
                )
                if allowed and "regime_guarded_vwap_retest_only" in reasons:
                    self._observe_denied_range_research(
                        symbol, regime_manager, gate_decision=gate_decision, runner_quote=indicators_raw,
                        blocked_reason=("scoped_pending_trend_evaluation" if "regime_guarded_pending_trend_retest" in reasons else "scoped_unknown_retest_evaluation"),
                        regime_gate_allowed=True,
                    )
                if not allowed:
                    # This method handles tradable options; context symbols
                    # returned through _generate_context_only above. Adaptive
                    # weighting must never override the canonical safety veto.
                    self._observability_counters["regime_gate_denials_observed"] += 1
                    self._observability_counters["signals_blocked_by_regime"] += 1
                    _log_reject(
                        "regime_gate_block",
                        {"gate_reasons": reasons, "gate": "regime_manager"},
                    )
                    self._observe_denied_range_research(symbol, regime_manager, gate_decision=gate_decision, runner_quote=indicators_raw)
                    _emit_no_signal("regime_gate_block", {"gate_reasons": reasons})
                    no_signal_reasons.append("regime_gate_block")
                    self._record_no_signal_decision(
                        symbol=symbol_norm,
                        category="strategy_regime_blocked",
                        reason=reasons[0] if reasons else "regime_gate_block",
                        blocked_at="regime_gate",
                        indicators=indicators,
                        trace_id=trace_id,
                        final_block_reason="regime_gate_block",
                    )
                    _emit_strategy_exit()
                    return None
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Failure in StrategyManager regime gate: %s",
                    exc,
                    exc_info=exc,
                    extra={"event": "strategy_regime_gate_error", "symbol": symbol},
                )
                self._observability_counters["signals_blocked_by_regime"] += 1
                _log_reject("regime_gate_error", {"error_type": type(exc).__name__})
                _emit_no_signal("regime_gate_error")
                no_signal_reasons.append("regime_gate_error")
                self._record_no_signal_decision(
                    symbol=symbol_norm,
                    category="strategy_error",
                    reason="regime_gate_error",
                    blocked_at="regime_gate",
                    indicators=indicators,
                    trace_id=trace_id,
                    final_block_reason="regime_gate_error",
                )
                _emit_strategy_exit()
                return None
        if regime_snapshot is not None and isinstance(
            regime_snapshot.adjustments, t.Mapping
        ):
            adjustments = dict(regime_snapshot.adjustments)
        if gate_decision is not None and guarded_vwap_pilot_policy_enabled() and "regime_guarded_vwap_retest_only" in regime_reasons:
            stable_adjustments = getattr(gate_decision.stable_snapshot, "adjustments", {})
            if isinstance(stable_adjustments, t.Mapping):
                stable_scale = self._extract_regime_scale(dict(stable_adjustments))
                cap = min(self._extract_regime_scale(adjustments), stable_scale)
                adjustments["position_scale"] = cap
                adjustments["sizing_multiplier"] = cap
        regime_scale = self._extract_regime_scale(adjustments)
        regime_name = (
            regime_snapshot.regime
            if isinstance(regime_snapshot, RegimeSnapshot)
            else None
        )
        stable_regime_name = regime_name
        raw_regime_snapshot = None
        if gate_decision is not None:
            stable_regime_name = getattr(gate_decision.stable_snapshot, "regime", None)
            raw_regime_snapshot = gate_decision.raw_snapshot
        elif regime_manager is not None:
            stable_regime_name = getattr(regime_manager.get_latest_snapshot(), "regime", None)
            raw_getter = getattr(regime_manager, "get_raw_snapshot", None)
            if callable(raw_getter):
                raw_regime_snapshot = raw_getter()
        raw_regime_name = getattr(raw_regime_snapshot, "regime", None)
        raw_regime_reason = getattr(raw_regime_snapshot, "reason", None)
        regime_decision_action = (
            "manager_allowed" if regime_allowed is True else "unavailable"
        )
        regime_transition_pending = bool(
            raw_regime_name is not None
            and stable_regime_name is not None
            and normalize_regime(stable_regime_name)
            is not normalize_regime(raw_regime_name)
        )
        if regime_allowed is True and regime_transition_pending:
            regime_decision_action = "transition_pending"
        if regime_manager is not None:
            log_throttled(
                log,
                f"regime_decision_context:{symbol}",
                "REGIME_DECISION_CONTEXT symbol=%s stable=%s raw=%s raw_reason=%s manager_allowed=%s action=%s scale=%.3f",
                symbol,
                stable_regime_name,
                raw_regime_name,
                raw_regime_reason,
                regime_allowed,
                regime_decision_action,
                regime_scale,
                interval_sec=60.0,
                extra={
                    "event": "REGIME_DECISION_CONTEXT",
                    "symbol": symbol,
                    "stable_regime": stable_regime_name,
                    "effective_regime": regime_name,
                    "raw_regime": raw_regime_name,
                    "raw_reason": raw_regime_reason,
                    "manager_allowed": regime_allowed,
                    "action": regime_decision_action,
                    "position_scale": regime_scale,
                },
            )
        log.debug(
            "strategy_regime_scaling",
            extra={
                "event": "strategy_regime_scaling",
                "symbol": symbol,
                "regime": regime_name,
                "scale": regime_scale,
                "use_regime_adaptive": self._use_regime_adaptive,
            },
        )
        indicators = dict(indicators)
        if regime_name is not None:
            # The transition-filtered label is contextual, not raw confirmation.
            indicators["regime"] = regime_name
        indicators["regime_stable"] = stable_regime_name
        indicators["regime_raw"] = raw_regime_name
        indicators["regime_transition_pending"] = regime_transition_pending
        guarded_vwap = bool(regime_allowed and "regime_guarded_vwap_retest_only" in regime_reasons)
        indicators["regime_guarded_vwap_retest_only"] = guarded_vwap
        indicators["regime_guarded_structural_context_retest"] = bool(
            guarded_vwap and "regime_guarded_structural_context_retest" in regime_reasons
        )
        indicators["regime_gate_allowed"] = regime_allowed
        context_only = bool(regime_allowed and gate_decision is not None and gate_decision.context_only_live)
        indicators["regime_context_only"] = context_only
        indicators["regime_confirmed_completed_bars"] = (
            gate_decision.confirmed_completed_bars if gate_decision is not None else 0
        )
        indicators["regime_evidence_status"] = regime_decision_action
        indicators.update(self._regime_shadow_context(raw_regime_snapshot, gate_decision))
        indicators.setdefault("decision_at", datetime.now(timezone.utc).isoformat())
        indicators.setdefault("ltp", current_price)
        indicators.setdefault("price", current_price)
        indicators.setdefault("close", current_price)
        indicators["symbol_role"] = symbol_role
        indicators["_regime_adjustments"] = adjustments
        self._augment_futures_metrics(indicators)
        opt_quote = None
        indicators.pop("_research_range_quote", None)
        # ✅ FIX S3: Inject exchange VWAP for options
        if self._data_hub is not None:
            try:
                opt_quote = _get_cached_quote_for_eval(self._data_hub, symbol)
                if opt_quote:
                    if isinstance(opt_quote, t.Mapping):
                        if (symbol_role == "tradable_option" and regime_allowed
                            and normalize_regime(raw_regime_name) is MarketRegime.RANGE
                            and normalize_regime(stable_regime_name) is MarketRegime.RANGE
                            and not regime_transition_pending):
                            # Research-only exact book; never consume mixed strategy
                            # fields as if they came from the same tick.
                            # The broker-dump row is a local resolver lookup, not a broker
                            # call. Research must not interrupt ordinary quote enrichment.
                            try:
                                metadata_getter = getattr(self._data_hub, "get_option_contract_metadata", None)
                                contract_metadata = metadata_getter(symbol) if callable(metadata_getter) else None
                                indicators["_research_range_quote"] = project_range_watch_quote(opt_quote, contract_metadata)
                            except Exception:
                                pass
                        # The cached DataHub quote is the freshest accepted
                        # microstructure snapshot. It must override closed-bar
                        # fallbacks (especially tick_direction), otherwise a new
                        # live tick can be evaluated using stale bar direction.
                        for microstructure_key in (
                            "depth",
                            "tick_direction",
                            "quote_update_version",
                            "update_version",
                            "tick_version",
                            "timestamp_ms",
                            "last_tick_timestamp",
                        ):
                            quote_value = opt_quote.get(microstructure_key)
                            if quote_value is not None and quote_value != "":
                                indicators[microstructure_key] = quote_value
                    _exch_vwap = self._extract_float(
                        opt_quote, ("vwap", "average_price")
                    )
                    if _exch_vwap and _exch_vwap > 0:
                        indicators["exchange_vwap"] = _exch_vwap
                        if not indicators.get("vwap") or indicators["vwap"] is None:
                            indicators["vwap"] = _exch_vwap
                    # Inject bid/ask spread so strategies can gate on execution cost.
                    # Options can have spreads of 5-30%+ of premium — entering without
                    # checking spread means the trade is already deeply underwater at fill.
                    _bid = self._extract_float(
                        opt_quote, ("bid", "best_bid", "buy_price")
                    )
                    _ask = self._extract_float(
                        opt_quote, ("ask", "best_ask", "sell_price")
                    )
                    if _bid and _bid > 0:
                        indicators["bid"] = _bid
                    if _ask and _ask > 0:
                        indicators["ask"] = _ask
                    if _bid and _ask and _bid > 0 and _ask > _bid:
                        _mid = (_bid + _ask) / 2.0
                        indicators["spread_pct"] = float((_ask - _bid) / _mid * 100.0)
            except Exception as e:
                log.warning(
                    "quote_enrichment_failed",
                    extra={
                        "event": "quote_enrichment_failed",
                        "symbol": symbol,
                        "error": str(e),
                    },
                    exc_info=e,
                )
        if symbol_role in {"spot_context", "futures_context"}:
            self._update_context_snapshot(symbol=symbol, indicators=indicators, role=symbol_role)
            log_throttled(
                log,
                key=f"context_symbol_strategy_eval_skipped:{symbol}",
                msg=(
                    "CONTEXT_SYMBOL_STRATEGY_EVAL_SKIPPED "
                    f"symbol={symbol} role={symbol_role} "
                    "reason=context_only_no_trade_strategy_eval"
                ),
                interval_sec=CONTEXT_SKIP_LOG_INTERVAL_SECONDS,
                level=logging.INFO,
                extra={
                    "event": "CONTEXT_SYMBOL_STRATEGY_EVAL_SKIPPED",
                    "symbol": symbol,
                    "symbol_role": symbol_role,
                    "reason": "context_only_no_trade_strategy_eval",
                },
            )
            return None
        invalid_reason: str | None = None
        vwap = indicators.get("vwap") or indicators.get("exchange_vwap")
        volume = indicators.get("volume")
        avg_volume = indicators.get("avg_volume")
        # ✅ FIX #2b: avg_volume grace period (120s) — options legitimately have avg_volume=0
        # at market open (9:15–9:20 AM). Cache last valid value and use it within grace window.
        _now_ts = time.time()
        if not hasattr(self, "_sm_last_valid_avg_vol"):
            self._sm_last_valid_avg_vol: dict = {}
            self._sm_last_valid_avg_vol_ts: dict = {}
        try:
            _avg_raw = float(avg_volume) if avg_volume is not None else 0.0
            if _avg_raw > 0:
                self._sm_last_valid_avg_vol[symbol] = _avg_raw
                self._sm_last_valid_avg_vol_ts[symbol] = _now_ts
            elif (_now_ts - self._sm_last_valid_avg_vol_ts.get(symbol, 0)) < 120.0:
                avg_volume = self._sm_last_valid_avg_vol.get(symbol, avg_volume)
        except (TypeError, ValueError):
            pass
        is_nifty_context_symbol = symbol in {"NSE:NIFTY", "NIFTY"}
        try:
            if vwap is None or float(vwap) <= 0.0:
                if symbol_role == "spot_context" and (volume is None or float(volume) <= 0.0):
                    log_throttled(
                        log,
                        key=f"context_vwap_missing:{symbol}:spot",
                        msg=f"CONTEXT_VWAP_UNAVAILABLE_NON_FATAL symbol={symbol}",
                        interval_sec=300.0,
                        level=logging.INFO,
                        extra={"event": "CONTEXT_VWAP_UNAVAILABLE_NON_FATAL", "symbol": symbol, "reason": "spot_vwap_optional", "context_kind": "price_direction"},
                    )
                elif symbol_role == "futures_context":
                    log_throttled(
                        log,
                        key=f"context_vwap_missing:{symbol}:futures",
                        msg=f"CONTEXT_VWAP_UNAVAILABLE_NON_FATAL symbol={symbol}",
                        interval_sec=30.0,
                        level=logging.WARNING,
                        extra={"event": "CONTEXT_VWAP_UNAVAILABLE_NON_FATAL", "symbol": symbol, "reason": "futures_vwap_unavailable", "context_kind": "volume_flow"},
                    )
                else:
                    invalid_reason = "vwap_zero_or_invalid"
            elif avg_volume is None or float(avg_volume) <= 0.0:
                # ✅ FIX #2b: avg_volume=0 is transient (options with no live bars yet).
                # Delegate to individual strategies which have their own grace periods.
                log_throttled(
                    log,
                    key=f"avg_vol_zero_gate:{symbol}",
                    msg=f"avg_volume=0 for {symbol}, delegating to strategies",
                    interval_sec=60.0,
                    extra={"event": "avg_volume_zero_delegated", "symbol": symbol},
                )
            # ✅ FIX I: Remove hard volume==0 block at strategy_manager level.
            # NFO options have sparse ticks (once per 13+ min) and never complete
            # a live 1-min bar, so indicators["volume"] is always 0.  Blocking here
            # prevents ALL option signal evaluation.  Individual strategies (vwap_pro)
            # already handle volume gracefully with their own cached-volume fallback.
            # This pipeline-level gate is redundant and harmful for sparse instruments.
        except (TypeError, ValueError):
            invalid_reason = "data_invalid"

        if invalid_reason is not None:
            self._observability_counters["signals_blocked_by_risk"] += 1
            count = self._symbol_invalid_counts.get(symbol, 0) + 1
            self._symbol_invalid_counts[symbol] = count
            if invalid_reason == "vwap_zero_or_invalid" and is_nifty_context_symbol:
                log.info(
                    "CONTEXT_SYMBOL_INVALID_NOT_SUSPENDED symbol=%s reason=%s",
                    symbol,
                    invalid_reason,
                    extra={
                        "event": "CONTEXT_SYMBOL_INVALID_NOT_SUSPENDED",
                        "symbol": symbol,
                        "reason_code": invalid_reason,
                        "invalid_streak": count,
                    },
                )
                _log_reject(
                    "data_invalid",
                    {
                        "reason_code": invalid_reason,
                        "invalid_streak": count,
                        "ltp": current_price,
                        "vwap": vwap,
                    },
                )
                return None
            if count > self._symbol_invalid_threshold:
                if symbol not in self._symbol_temporarily_ineligible:
                    self._symbol_temporarily_ineligible[symbol] = invalid_reason
                    log.info(
                        "⛔ SYMBOL SUSPENDED — Data invalid | symbol=%s reason=%s",
                        symbol,
                        invalid_reason,
                        extra={
                            "event": "symbol_suspended_data_invalid",
                            "symbol": symbol,
                            "reason_code": invalid_reason,
                            "invalid_streak": count,
                        },
                    )
                _log_reject(
                    "data_invalid",
                    {
                        "reason_code": invalid_reason,
                        "invalid_streak": count,
                        "ltp": current_price,
                        "vwap": vwap,
                        "volume": volume,
                        "avg_volume": avg_volume,
                    },
                )
                _emit_no_signal("data_invalid", {"reason_code": invalid_reason})
                no_signal_reasons.append("data_invalid")
                _emit_strategy_exit()
                return None
            log_throttled(
                log,
                key=f"signal_invalid_streak:{symbol}",
                msg="signal_invalid_data_streak",
                interval_sec=30.0,
                extra={
                    "event": "signal_invalid_data_streak",
                    "symbol": symbol,
                    "reason_code": invalid_reason,
                    "invalid_streak": count,
                },
            )
        else:
            self._symbol_invalid_counts.pop(symbol, None)
            if symbol in self._symbol_temporarily_ineligible:
                self._symbol_temporarily_ineligible.pop(symbol, None)

        if symbol in self._symbol_temporarily_ineligible:
            _log_reject(
                "no_strategy_signal",
                {
                    "reason_code": self._symbol_temporarily_ineligible.get(symbol),
                    "invalid_streak": self._symbol_invalid_counts.get(symbol, 0),
                    "ltp": current_price,
                    "vwap": vwap,
                    "volume": volume,
                    "avg_volume": avg_volume,
                    "no_vote_reason_counts": no_vote_reason_counts,
                    "symbol_role": symbol_role,
                },
            )
            _emit_no_signal(
                "data_invalid",
                {
                    "reason_code": self._symbol_temporarily_ineligible.get(symbol),
                },
            )
            no_signal_reasons.append("data_invalid")
            _emit_strategy_exit()
            return None
        if symbol_role == "tradable_option":
            context_snapshots = getattr(self, "_latest_context_snapshots", {})
            spot_ctx = context_snapshots.get("spot_context", {})
            fut_ctx = context_snapshots.get("futures_context", {})
            active_fut = self._resolve_active_futures_symbol_for_metrics()
            fut_ctx_symbol = canonical_nifty_future_symbol((fut_ctx or {}).get("symbol") if isinstance(fut_ctx, dict) else None)
            active_fut_canonical = canonical_nifty_future_symbol(active_fut)
            # Canonical cached contract identity for read-only range research.
            # Derived from the existing resolver, not from an option strike.
            indicators["active_futures_symbol"] = active_fut_canonical
            if fut_ctx_symbol and active_fut_canonical and fut_ctx_symbol != active_fut_canonical:
                fut_ctx = {}
                indicators.setdefault("context_discard_reasons", []).append("stale_futures_context_discarded")
                log_throttled(
                    log,
                    f"stale_futures_context_discarded:{symbol}",
                    "STALE_FUTURES_CONTEXT_DISCARDED symbol=%s stale=%s active=%s",
                    symbol,
                    fut_ctx_symbol,
                    active_fut_canonical,
                    interval_sec=60.0,
                    level=logging.WARNING,
                    extra={"event": "STALE_FUTURES_CONTEXT_DISCARDED", "symbol": symbol, "stale_symbol": fut_ctx_symbol, "active_symbol": active_fut_canonical},
                )
            max_context_age = self._live_context_max_age_seconds()
            now_ts = time.time()
            def _fresh(ctx: t.Mapping[str, t.Any]) -> bool:
                return _context_snapshot_fresh(
                    ctx, max_age_seconds=max_context_age, now_ts=now_ts
                )
            spot_fresh = _fresh(spot_ctx)
            fut_fresh = _fresh(fut_ctx)
            spot_direction_valid = self._context_direction_valid(spot_ctx)
            fut_direction_valid = self._context_direction_valid(fut_ctx)
            spot_tick_age_s = self._context_tick_age_seconds(spot_ctx)
            fut_tick_age_s = self._context_tick_age_seconds(fut_ctx)
            spot_usable = spot_fresh and spot_direction_valid
            fut_usable = fut_fresh and fut_direction_valid
            if spot_fresh and not spot_direction_valid:
                spot_direction_reasons = spot_ctx.get("direction_context_reasons")
                log_throttled(
                    log, f"option_context_fresh_but_directionless:{symbol}",
                    "OPTION_CONTEXT_FRESH_BUT_DIRECTIONLESS symbol=%s spot_fresh=%s spot_direction_bias=%s spot_underlying_direction_bias=%s spot_confidence=%s spot_direction_reasons=%s spot_ctx_keys=%s",
                    symbol, spot_fresh, spot_ctx.get("direction_bias"), spot_ctx.get("underlying_direction_bias"), spot_ctx.get("underlying_direction_confidence"), spot_direction_reasons, sorted(list(spot_ctx.keys())),
                    interval_sec=30.0, level=logging.INFO,
                    extra={"event": "OPTION_CONTEXT_FRESH_BUT_DIRECTIONLESS", "symbol": symbol, "spot_fresh": spot_fresh, "spot_direction_valid": spot_direction_valid, "spot_ctx_keys": sorted(list(spot_ctx.keys())), "spot_direction_bias": spot_ctx.get("direction_bias"), "spot_underlying_direction_bias": spot_ctx.get("underlying_direction_bias"), "spot_confidence": spot_ctx.get("underlying_direction_confidence"), "spot_direction_reasons": spot_direction_reasons, "spot_ltp": spot_ctx.get("ltp"), "spot_close": spot_ctx.get("close"), "spot_vwap": spot_ctx.get("vwap"), "spot_ema_fast": spot_ctx.get("ema_fast"), "spot_ema_slow": spot_ctx.get("ema_slow"), "spot_ema_50": spot_ctx.get("ema_50"), "spot_vwap_slope": spot_ctx.get("vwap_slope"), "spot_session_bias": spot_ctx.get("session_bias"), "spot_current_structure": spot_ctx.get("current_structure"), "fut_fresh": fut_fresh, "fut_direction_valid": fut_direction_valid, "fut_direction_bias": fut_ctx.get("direction_bias"), "fut_underlying_direction_bias": fut_ctx.get("underlying_direction_bias"), "fut_confidence": fut_ctx.get("underlying_direction_confidence"), "fut_direction_reasons": fut_ctx.get("direction_context_reasons"), "fut_ctx_keys": sorted(list(fut_ctx.keys())), "fut_ltp": fut_ctx.get("ltp"), "fut_close": fut_ctx.get("close"), "fut_vwap": fut_ctx.get("vwap"), "fut_ema_fast": fut_ctx.get("ema_fast"), "fut_ema_slow": fut_ctx.get("ema_slow"), "fut_ema_50": fut_ctx.get("ema_50"), "fut_vwap_slope": fut_ctx.get("vwap_slope"), "fut_session_bias": fut_ctx.get("session_bias"), "fut_current_structure": fut_ctx.get("current_structure")},
                )
            if spot_usable:
                indicators.setdefault("spot_context", spot_ctx)
            if fut_fresh:
                indicators["futures_context"] = fut_ctx
                indicators["futures_ltp"] = fut_ctx.get("ltp")
                if (fut_ctx.get("vwap_source") == "active_future_quote_vwap"
                    and indicators.get("futures_vwap_source") != "active_future_quote_vwap"):
                    indicators["futures_vwap"] = fut_ctx.get("vwap")
                    indicators["futures_vwap_source"] = (
                        "active_future_quote_vwap"
                    )
            if spot_fresh:
                indicators["range_spot_ltp"] = spot_ctx.get("ltp")
                indicators["range_spot_context_time"] = spot_ctx.get("timestamp")
            # Underlying direction is an independent market-context authority.
            # Option-premium indicators may trigger a setup but must never authorize
            # the NIFTY direction used to choose CE versus PE.
            def _resolve_underlying_observation(
                ctx: t.Mapping[str, t.Any],
                *,
                source: str,
                fresh: bool,
                direction_valid: bool,
                tick_age_s: float | None,
            ) -> UnderlyingDirectionObservation | None:
                if not fresh or not ctx:
                    return None
                bias: t.Any = None
                confidence: t.Any = 0.0
                if direction_valid:
                    bias = ctx.get("direction_bias") or ctx.get("underlying_direction_bias")
                    confidence = ctx.get("underlying_direction_confidence") or 0.0
                elif "direction_context_reasons" in ctx:
                    # The source classifier already evaluated the full evidence.
                    # The retained snapshot omits some location anchors; deriving
                    # again could manufacture a bias from a rejected source.
                    return None
                else:
                    # Compatibility for raw, not-yet-classified context only.
                    raw_ctx = dict(ctx)
                    for key in (
                        "direction_bias",
                        "underlying_direction_bias",
                        "underlying_direction_confidence",
                        "direction_context_reasons",
                    ):
                        raw_ctx.pop(key, None)
                    bias, confidence, _reasons = self._derive_context_direction(
                        raw_ctx,
                        role=str(ctx.get("role") or source),
                    )
                bias_norm = str(bias or "").upper()
                if bias_norm not in {"CE", "PE"}:
                    return None
                age_s = tick_age_s
                if age_s is None:
                    try:
                        ts = float(ctx.get("timestamp") or ctx.get("context_timestamp_epoch") or 0.0)
                        age_s = max(0.0, now_ts - ts) if ts > 0 else None
                    except (TypeError, ValueError):
                        age_s = None
                if (
                    age_s is None
                    or not isfinite(age_s)
                    or age_s < 0.0
                    or age_s > max_context_age
                ):
                    return None
                try:
                    confidence_value = float(confidence or 0.0)
                except (TypeError, ValueError, OverflowError):
                    return None
                if not isfinite(confidence_value):
                    return None
                return UnderlyingDirectionObservation(
                    bias=bias_norm,
                    confidence=confidence_value,
                    age_seconds=float(age_s),
                    source=source,
                )

            # Discard any option-local direction before resolving the underlying.
            # This is deliberate even if upstream copied a context bias into the
            # option snapshot: the authoritative value is reconstructed atomically
            # from the current spot/futures snapshots below.
            indicators.pop("direction_bias", None)
            indicators.pop("underlying_direction_bias", None)
            indicators.pop("underlying_direction_confidence", None)
            indicators.pop("direction_confidence", None)
            indicators.pop("context_age_seconds", None)
            indicators.pop("context_fresh", None)
            indicators.pop("direction_context_source", None)
            indicators.pop("underlying_direction_state", None)
            indicators.pop("direction_transition", None)
            indicators.pop("range_neutral_context_verified", None)
            indicators.pop("direction_resolution_reason", None)

            spot_observation = _resolve_underlying_observation(
                spot_ctx,
                source="spot_context",
                fresh=spot_fresh,
                direction_valid=spot_direction_valid,
                tick_age_s=spot_tick_age_s,
            )
            futures_observation = _resolve_underlying_observation(
                fut_ctx,
                source="futures_context",
                fresh=fut_fresh,
                direction_valid=fut_direction_valid,
                tick_age_s=fut_tick_age_s,
            )
            pending_reversal = bool(
                (spot_fresh and spot_ctx.get("direction_reversal_candidate"))
                or (fut_fresh and fut_ctx.get("direction_reversal_candidate"))
            )
            resolution = arbitrate_underlying_direction(
                spot_observation,
                futures_observation,
                pending_reversal=pending_reversal,
            )
            # Research-only: bind the exact source pair used above, not a
            # possibly older runner-supplied context or a later cache read.
            # The sampler retains only allowlisted scalar evidence.
            indicators["_research_direction_sources"] = {
                role: {
                    "snapshot": ctx,
                    "fresh": fresh,
                    "age_seconds": observation.age_seconds if observation is not None else tick_age,
                    "observation_bias": observation.bias if observation is not None else None,
                }
                for role, ctx, fresh, tick_age, observation in (
                    ("spot_context", spot_ctx, spot_fresh, spot_tick_age_s, spot_observation),
                    ("futures_context", fut_ctx, fut_fresh, fut_tick_age_s, futures_observation),
                )
            }
            indicators["context_snapshot_version"] = max(
                int(spot_ctx.get("context_snapshot_version") or 0),
                int(fut_ctx.get("context_snapshot_version") or 0),
            )
            spot_snapshot_version = int(spot_ctx.get("context_snapshot_version") or 0)
            futures_snapshot_version = int(fut_ctx.get("context_snapshot_version") or 0)
            indicators["context_snapshot_pair"] = (
                spot_snapshot_version,
                futures_snapshot_version,
            )
            indicators["context_snapshot_version_skew"] = abs(
                spot_snapshot_version - futures_snapshot_version
            )
            context_resolved = False
            context_available = False
            direction_context_source: str | None = None
            if resolution.reason == "underlying_reversal_pending":
                pending_ages = [
                    obs.age_seconds
                    for obs in (spot_observation, futures_observation)
                    if obs is not None
                ]
                indicators["context_fresh"] = bool(pending_ages)
                if pending_ages:
                    indicators["context_age_seconds"] = max(pending_ages)
                indicators["underlying_direction_state"] = resolution.state.value
                indicators["direction_transition"] = True
                indicators["direction_resolution_reason"] = resolution.reason
                indicators["direction_context_source"] = "reversal_transition"
                direction_context_source = "reversal_transition"
                context_available = True
                log_throttled(
                    log,
                    f"direction_reversal_pending:{symbol}",
                    "DIRECTION_CONTEXT_TRANSITION symbol=%s reason=underlying_reversal_pending "
                    "spot_candidate=%s futures_candidate=%s",
                    symbol,
                    spot_ctx.get("direction_reversal_candidate"),
                    fut_ctx.get("direction_reversal_candidate"),
                    interval_sec=30.0,
                    level=logging.WARNING,
                    extra={
                        "event": "DIRECTION_CONTEXT_TRANSITION",
                        "symbol": symbol,
                        "reason": "underlying_reversal_pending",
                        "spot_candidate": spot_ctx.get("direction_reversal_candidate"),
                        "futures_candidate": fut_ctx.get("direction_reversal_candidate"),
                    },
                )
            elif resolution.conflict:
                # Fresh contradictory evidence is a transition, not stale/missing
                # context. Keep execution fail-closed (no CE/PE bias) while
                # preserving freshness/provenance for strategy diagnostics.
                conflict_ages = [
                    obs.age_seconds
                    for obs in (spot_observation, futures_observation)
                    if obs is not None
                ]
                indicators["context_fresh"] = bool(conflict_ages)
                if conflict_ages:
                    indicators["context_age_seconds"] = max(conflict_ages)
                indicators["underlying_direction_state"] = resolution.state.value
                indicators["direction_transition"] = True
                indicators["direction_resolution_reason"] = resolution.reason
                indicators["direction_context_source"] = "spot_futures_transition"
                direction_context_source = "spot_futures_transition"
                context_available = True
                log_throttled(
                    log,
                    f"direction_context_transition:{symbol}",
                    "DIRECTION_CONTEXT_TRANSITION symbol=%s spot_bias=%s futures_bias=%s spot_age_s=%s futures_age_s=%s spot_snapshot_version=%s futures_snapshot_version=%s snapshot_version_skew=%s reason=%s",
                    symbol,
                    spot_observation.bias if spot_observation else None,
                    futures_observation.bias if futures_observation else None,
                    spot_observation.age_seconds if spot_observation else None,
                    futures_observation.age_seconds if futures_observation else None,
                    spot_snapshot_version,
                    futures_snapshot_version,
                    indicators["context_snapshot_version_skew"],
                    resolution.reason,
                    interval_sec=30.0,
                    level=logging.WARNING,
                    extra={
                        "event": "DIRECTION_CONTEXT_TRANSITION",
                        "symbol": symbol,
                        "spot_bias": spot_observation.bias if spot_observation else None,
                        "futures_bias": futures_observation.bias if futures_observation else None,
                    },
                )
            elif resolution.observation is not None:
                observation = resolution.observation
                indicators["direction_bias"] = observation.bias
                indicators["underlying_direction_bias"] = observation.bias
                indicators["underlying_direction_confidence"] = observation.confidence
                indicators["direction_confidence"] = observation.confidence
                indicators["direction_score_kind"] = "evidence_corroboration_not_probability"
                indicators["context_age_seconds"] = resolution.context_age_seconds
                indicators["context_fresh"] = True
                indicators["direction_context_source"] = observation.source
                indicators["underlying_direction_state"] = resolution.state.value
                indicators["direction_transition"] = False
                indicators["direction_resolution_reason"] = resolution.reason
                if resolution.confirming_source:
                    indicators["direction_context_confirming_source"] = resolution.confirming_source
                direction_context_source = observation.source
                context_resolved = True
                context_available = True
                log_throttled(
                    log,
                    f"direction_context_resolved:{symbol}",
                    "DIRECTION_CONTEXT_RESOLVED source=%s bias=%s confidence=%.2f age_s=%.2f symbol=%s confirming_source=%s spot_snapshot_version=%s futures_snapshot_version=%s snapshot_version_skew=%s reason=%s",
                    observation.source,
                    observation.bias,
                    observation.confidence,
                    resolution.context_age_seconds,
                    symbol,
                    resolution.confirming_source,
                    spot_snapshot_version,
                    futures_snapshot_version,
                    indicators["context_snapshot_version_skew"],
                    resolution.reason,
                    interval_sec=30.0,
                    level=logging.INFO,
                )
            elif (
                (normalize_regime(indicators.get("regime")) is MarketRegime.RANGE or context_only)
                and spot_fresh
                and fut_fresh
                and not spot_direction_valid
                and not fut_direction_valid
                and all(
                    ctx.get("close") is not None
                    and ctx.get("vwap") is not None
                    and ctx.get("ema_fast") is not None
                    and ctx.get("ema_slow") is not None
                    and not any(
                        "conflict" in str(reason)
                        for reason in (ctx.get("direction_context_reasons") or [])
                    )
                    for ctx in (spot_ctx, fut_ctx)
                )
                and spot_tick_age_s is not None
                and fut_tick_age_s is not None
                and 0 <= max(spot_tick_age_s, fut_tick_age_s) <= max_context_age
            ):
                # A proven fresh neutral range is distinct from transition.
                # It carries no synthetic CE/PE directional authority.
                indicators["underlying_direction_state"] = UnderlyingDirectionState.NEUTRAL.value
                indicators["range_neutral_context_verified"] = True
                indicators["context_fresh"] = True
                indicators["context_age_seconds"] = max(spot_tick_age_s, fut_tick_age_s)
                indicators["direction_transition"] = False
                indicators["direction_resolution_reason"] = "fresh_range_neutral"
                indicators["direction_context_source"] = "spot_futures_neutral"
                context_available = True
            else:
                indicators.pop("direction_bias", None)
                indicators.pop("underlying_direction_bias", None)
                indicators["context_fresh"] = False
                indicators["underlying_direction_state"] = UnderlyingDirectionState.UNAVAILABLE.value
                indicators["direction_transition"] = False
                # Fresh source data without conclusive direction is not stale.
                # Preserve the existing unavailable state and admission veto.
                indicators["direction_resolution_reason"] = (
                    "fresh_underlying_direction_unresolved"
                    if spot_fresh or fut_fresh
                    else resolution.reason
                )
                indicators["direction_context_source"] = "unresolved"
                direction_context_source = "unresolved"

            # Data freshness does not imply an executable CE/PE direction.
            # Keep the legacy context_fresh admission contract unchanged.
            indicators["underlying_data_fresh"] = bool(spot_fresh or fut_fresh)
            indicators["underlying_direction_available"] = context_resolved
            if not context_available:
                log_throttled(
                    log,
                    f"option_underlying_context_missing:{symbol}",
                    "OPTION_UNDERLYING_CONTEXT_MISSING symbol=%s spot_ctx_present=%s futures_ctx_present=%s spot_ctx_age=%s futures_ctx_age=%s selected_ce=%s selected_pe=%s",
                    symbol,
                    bool(spot_ctx),
                    bool(fut_ctx),
                    spot_tick_age_s,
                    fut_tick_age_s,
                    indicators.get("selected_ce"),
                    indicators.get("selected_pe"),
                    interval_sec=30.0,
                    level=logging.INFO,
                )
                log_throttled(
                    log,
                    f"option_context_missing_direction_bias:{symbol}",
                    "OPTION_CONTEXT_MISSING_DIRECTION_BIAS symbol=%s spot_fresh=%s fut_fresh=%s spot_direction_valid=%s fut_direction_valid=%s",
                    symbol,
                    spot_fresh,
                    fut_fresh,
                    spot_direction_valid,
                    fut_direction_valid,
                    interval_sec=30.0,
                    level=logging.INFO,
                    extra={
                        "event": "OPTION_CONTEXT_MISSING_DIRECTION_BIAS",
                        "symbol": symbol,
                        "spot_fresh": spot_fresh,
                        "fut_fresh": fut_fresh,
                        "spot_direction_valid": spot_direction_valid,
                        "fut_direction_valid": fut_direction_valid,
                        "spot_direction_reasons": spot_ctx.get("direction_context_reasons"),
                        "fut_direction_reasons": fut_ctx.get("direction_context_reasons"),
                        "spot_ctx_keys": sorted(list(spot_ctx.keys())),
                        "fut_ctx_keys": sorted(list(fut_ctx.keys())),
                        "spot_tick_age_ms": spot_ctx.get("tick_age_ms"),
                        "futures_tick_age_ms": fut_ctx.get("tick_age_ms"),
                        "direction_context_source": direction_context_source,
                    },
                )

            # Keep the freshly read quote-counter measurement; a context
            # snapshot must not overwrite it or relabel derived VWAP as broker VWAP.
            if (fut_fresh and indicators.get("futures_volume_ratio") is None
                and fut_ctx.get("futures_volume_ratio") is not None):
                indicators["futures_volume_ratio"] = fut_ctx.get("futures_volume_ratio")
            if fut_fresh and fut_ctx.get("vwap_slope") is not None:
                indicators["futures_vwap_slope"] = fut_ctx.get("vwap_slope")
            horizon_source = fut_ctx if fut_fresh else spot_ctx if spot_fresh else {}
            if isinstance(horizon_source, dict) and horizon_source:
                indicators["session_bias"] = horizon_source.get("session_bias")
                indicators["current_structure"] = horizon_source.get("current_structure")
                indicators["horizon_disagreement"] = bool(
                    horizon_source.get("horizon_disagreement")
                )
                indicators["horizon_data_reliable"] = bool(
                    horizon_source.get("horizon_data_reliable")
                )

        if symbol_role == "tradable_option":
            indicators = _enrich_option_candidate_metadata(symbol, indicators)
            recent_bars: list[dict[str, float]] = []
            for owner, method_name in (
                (self._data_hub, "get_ohlc_bars"),
                (self._indicator_engine, "get_history"),
                (self._indicator_engine, "get_bars"),
            ):
                if recent_bars or owner is None:
                    continue
                method = getattr(owner, method_name, None)
                if not callable(method):
                    continue
                provider_name = owner.__class__.__name__
                raw_bars: t.Any = []
                try:
                    try:
                        raw_bars = method(symbol, limit=100) if method_name == "get_ohlc_bars" else method(symbol)
                    except TypeError:
                        raw_bars = method(symbol)
                except Exception as exc:  # noqa: BLE001 - provider failure must not crash strategy evaluation
                    raw_bars = []
                    log_throttled(
                        log,
                        f"smc_history_provider_failed:{symbol}:{provider_name}:{method_name}",
                        "SMC_HISTORY_PROVIDER_FAILED symbol=%s provider=%s method=%s error=%s",
                        symbol,
                        provider_name,
                        method_name,
                        str(exc),
                        interval_sec=30.0,
                        level=logging.WARNING,
                        extra={
                            "event": "SMC_HISTORY_PROVIDER_FAILED",
                            "symbol": symbol,
                            "provider": provider_name,
                            "method": method_name,
                            "error": str(exc),
                        },
                    )
                recent_bars = _normalise_ohlcv_bars(raw_bars)[-100:]
            indicators = _enrich_smc_pre_strategy(symbol, indicators, recent_bars)

        position = self._position_manager.get_position(symbol)

        max_votes = max(1, int(getattr(app_settings, "MAX_STRATEGY_VOTES", 5)))
        disabled_strategies_snapshot = disabled
        evaluation_start = time.monotonic()
        symbol_upper = symbol.upper()
        symbol_is_option = bool(re.search(r"(CE|PE)$", symbol_upper))
        symbol_is_future = symbol_upper.endswith("FUT")
        direction_bias = str(indicators.get("direction_bias") or "").upper()
        eval_id = f"{symbol}:{int(time.time())}"
        indicators.setdefault("eval_id", eval_id)
        strategy_reasons: dict[str, str] = {}
        # Aliases of the same canonical regime cannot impose distinct vetoes.
        # Still evaluate every genuinely different effective/stable/raw state.
        eligibility_regimes = (
            tuple(
                dict.fromkeys(
                    normalize_regime(value)
                    for value in (
                        indicators.get("regime"),
                        stable_regime_name,
                        raw_regime_name,
                    )
                    if value is not None
                )
            )
            if symbol_is_option and indicators.get("regime") is not None
            else ()
        )
        for strategy in self._strategies:
            if strategy.name in self._disabled_strategies:
                disabled.append(strategy.name)
                log.debug(
                    "strategy_disabled_skipped",
                    extra={
                        "event": "strategy_disabled_skipped",
                        "strategy": strategy.name,
                        "symbol": symbol,
                    },
                )
                continue
            strategy_name = str(getattr(strategy, "name", "") or "")
            regime_blocked = any(
                not strategy_regime_eligible(
                    strategy_name, regime, symbol=symbol, context=indicators
                )
                for regime in eligibility_regimes
            )
            guarded_native_vwap = guarded_vwap and strategy_name == "VWAPPro"
            if guarded_vwap:
                # The canonical manager granted only a VWAP evaluation. Keep
                # context votes (including opposing flow), never other triggers.
                regime_blocked = strategy_name != "VWAPPro" and canonical_strategy_role(strategy_name) != "context"
            direction_blocked = bool(
                symbol_is_option
                and indicators.get("underlying_direction_state")
                == UnderlyingDirectionState.NEUTRAL.value
                and strategy_name in {"SMC", "VWAPPro", "ORBPro", "TrendCompressionBreakout"}
            )
            if regime_blocked or direction_blocked:
                stage = "regime" if regime_blocked else "underlying_direction"
                log_throttled(
                    log,
                    f"strategy_stage_reject:{symbol}:{strategy_name}:{stage}",
                    "STRATEGY_STAGE_REJECTION stage=%s strategy=%s symbol=%s regime=%s direction_state=%s reason=not_eligible",
                    stage,
                    strategy_name,
                    symbol,
                    normalize_regime(indicators.get("regime")).value,
                    indicators.get("underlying_direction_state"),
                    interval_sec=60.0,
                    extra={
                        "event": "STRATEGY_STAGE_REJECTION",
                        "stage": stage,
                        "strategy": strategy_name,
                        "symbol": symbol,
                        "regime": normalize_regime(indicators.get("regime")).value,
                        "reason": "not_eligible",
                    },
                )
                reason = (
                    "strategy_regime_ineligible"
                    if regime_blocked
                    else "strategy_direction_ineligible"
                )
                strategy_reasons[strategy_name] = reason
                no_vote_reason_counts[reason] = no_vote_reason_counts.get(reason, 0) + 1
                self._record_strategy_no_vote_observability(
                    strategy_name, reason, symbol=symbol if symbol_is_option else None,
                    indicators={**indicators, "_research_stage_results": {
                        "regime_route": "failed" if regime_blocked else "passed" if eligibility_regimes or guarded_vwap else "not_evaluated",
                        "direction_route": "failed" if direction_blocked else "passed" if strategy_name in {"SMC", "VWAPPro", "ORBPro", "TrendCompressionBreakout"} and symbol_is_option else "not_applicable",
                        "native_strategy_vote": "not_evaluated",
                        "risk": "not_evaluated", "execution": "not_evaluated",
                    }},
                )
                if strategy_name == "RangeVWAPReclaim" and symbol_is_option:
                    # Use the same atomic selected-basket research boundary as
                    # the canonical denial, not an option indicator's cached identity.
                    self._observe_denied_range_research(
                        symbol, regime_manager, blocked_reason=reason, runner_quote=indicators_raw,
                        regime_gate_allowed=regime_allowed,
                        gate_decision=gate_decision,
                    )
                continue
            if (
                strategy_name in {"VWAPPro", "OrderFlow", "TrendCompressionBreakout"}
                and not symbol_is_option
            ):
                strategy_reasons[strategy_name] = "context_symbol_skipped_for_option_strategy"
                no_vote_reason_counts["context_symbol_skipped_for_option_strategy"] = (
                    no_vote_reason_counts.get(
                        "context_symbol_skipped_for_option_strategy", 0
                    )
                    + 1
                )
                log_throttled(
                    log,
                    f"strategy_domain_skip:{symbol}:{strategy_name}",
                    (
                        "STRATEGY_DOMAIN_SKIPPED strategy=%s symbol=%s domain=%s "
                        "reason=context_symbol_skipped_for_option_strategy"
                    ),
                    strategy_name,
                    symbol,
                    "underlying_or_futures",
                    interval_sec=30.0,
                    level=logging.INFO,
                )
                continue
            if strategy_name == "BBSqueeze" and symbol_is_option:
                strategy_reasons[strategy_name] = "context_symbol_skipped_for_underlying_strategy"
                no_vote_reason_counts["context_symbol_skipped_for_underlying_strategy"] = (
                    no_vote_reason_counts.get(
                        "context_symbol_skipped_for_underlying_strategy", 0
                    )
                    + 1
                )
                log_throttled(
                    log,
                    f"strategy_domain_skip:{symbol}:{strategy_name}",
                    (
                        "STRATEGY_DOMAIN_SKIPPED strategy=%s symbol=%s domain=%s "
                        "reason=context_symbol_skipped_for_underlying_strategy"
                    ),
                    strategy_name,
                    symbol,
                    "options",
                    interval_sec=30.0,
                    level=logging.INFO,
                )
                continue
            try:
                if strategy_name == "RangeVWAPReclaim" and symbol_is_option:
                    fut_id = indicators.get("active_futures_symbol")
                    local_getter = getattr(
                        self._data_hub, "get_ohlc_bars", None
                    )
                    in_memory_getter = getattr(
                        self._indicator_engine, "get_history", None
                    )
                    if (
                        fut_id
                        and callable(local_getter)
                        and callable(in_memory_getter)
                    ):
                        observed = in_memory_getter(
                            fut_id, count=400, field="bars"
                        ) or []
                        # Reuse the strategy's timezone-aware 09:15 parser;
                        # UTC-encoded 03:45 bars must not trigger extra reads.
                        if not has_ist_session_anchor(
                            observed,
                            decision_at=indicators.get("decision_at")
                            or datetime.now(timezone.utc),
                        ):
                            # Existing local pipeline only; any missing source,
                            # symbol or availability timestamp fails in strategy.
                            key = (
                                str(fut_id),
                                int(time.time() // 60),
                            )
                            last_key = getattr(
                                self, "_range_history_recovery_key", None
                            )
                            if key != last_key:
                                self._range_history_recovery_key = key
                                self._range_history_recovery_rows = (
                                    local_getter(fut_id, limit=400) or []
                                )
                            indicators["range_local_history_recovery"] = (
                                getattr(
                                    self, "_range_history_recovery_rows", []
                                )
                            )
                if strategy_name == "RangeVWAPReclaim" and symbol_is_option:
                    # Reuse the existing DataHub/instrument SSOT only for this
                    # strategy. The fresh, same-evaluation spot and option bid/ask
                    # replace unproven cached Greeks; no extra REST quote pull.
                    model_getter = getattr(
                        self._data_hub, "get_option_model_snapshot", None
                    )
                    if callable(model_getter):
                        model = model_getter(
                            symbol,
                            spot_price=indicators.get("range_spot_ltp"),
                            bid=indicators.get("bid"),
                            ask=indicators.get("ask"),
                        )
                        if isinstance(model, t.Mapping) and model:
                            indicators.update(model)
                if strategy_name == "SMC":
                    if self._is_live_mode():
                        indicators["smc_evaluation_epoch"] = time.time()
                    now = time.monotonic()
                    last_diag_map = getattr(self, "_smc_history_diag_last_emitted", {})
                    if not isinstance(last_diag_map, dict):
                        last_diag_map = {}
                    ready_for_smc = bool(indicators.get("history_ready_for_smc"))
                    interval_sec = 30.0 if not ready_for_smc else 60.0
                    should_emit_diag = now - float(last_diag_map.get(symbol, 0.0) or 0.0) >= interval_sec
                    if should_emit_diag:
                        last_diag_map[symbol] = now
                        self._smc_history_diag_last_emitted = last_diag_map
                        log.debug(
                            "SMC_HISTORY_INPUT_DIAGNOSTICS symbol=%s eval_id=%s history_domain_used=%s history_count=%s history_resolved_count=%s option_history_count=%s",
                            symbol,
                            eval_id,
                            indicators.get("history_domain_used"),
                            indicators.get("history_count"),
                            indicators.get("history_resolved_count"),
                            indicators.get("option_history_count"),
                            extra={
                                "event": "SMC_HISTORY_INPUT_DIAGNOSTICS",
                                "symbol": symbol,
                                "eval_id": eval_id,
                                "history_domain_used": indicators.get("history_domain_used"),
                                "history_count": indicators.get("history_count"),
                                "history_resolved_count": indicators.get("history_resolved_count"),
                                "indicator_history_count": indicators.get("indicator_history_count"),
                                "option_history_count": indicators.get("option_history_count"),
                                "spot_history_count": indicators.get("spot_history_count"),
                                "underlying_history_count": indicators.get("underlying_history_count"),
                                "history_source": indicators.get("history_source"),
                                "history_symbol_key": indicators.get("history_symbol_key"),
                                "history_ready_for_smc": indicators.get("history_ready_for_smc"),
                                "history_quality": indicators.get("history_quality"),
                                "history_required_min": indicators.get("history_required_min"),
                                "oldest_bar_ts": indicators.get("oldest_bar_ts"),
                                "latest_bar_ts": indicators.get("latest_bar_ts"),
                                "available_indicator_keys_count": len(indicators),
                                "has_open": indicators.get("open") is not None,
                                "has_high": indicators.get("high") is not None,
                                "has_low": indicators.get("low") is not None,
                                "has_close": indicators.get("close") is not None,
                                "has_vwap": indicators.get("vwap") is not None,
                                "has_volume": indicators.get("volume") is not None,
                                "data_phase": indicators.get("data_phase"),
                                "quote_update_version": indicators.get("quote_update_version"),
                                "live_candle_version": indicators.get("live_candle_version"),
                            },
                        )
                base_signal = strategy.generate_signal(
                    symbol, indicators, current_price, position
                )
                # Transfer producer-owned same-evaluation quote evidence only.
                # Range research must not read an arbitrary indicator holdoff
                # boolean or reuse the previous option quote's confirmation.
                if strategy_name == "OrderFlow" and symbol_is_option:
                    indicators.pop("range_orderflow_confirmation", None)
                    flow_metadata = getattr(base_signal, "metadata", None)
                    if isinstance(flow_metadata, t.Mapping):
                        indicators["range_orderflow_confirmation"] = dict(
                            flow_metadata
                        )
            except Exception as exc:  # noqa: BLE001
                errors.append(strategy.name)
                error_strategies.append(strategy.name)
                log.error(
                    "Failure in strategy generate for %s: %s",
                    strategy.name,
                    exc,
                    exc_info=exc,
                )
                continue
            self._record_strategy_evaluation_observability(strategy_name)
            if base_signal is None:
                empty.append(strategy.name)
                reason = str(getattr(strategy, "last_no_vote_reason", "none") or "none")
                self._record_strategy_no_vote_observability(
                    strategy_name, reason, symbol=symbol if symbol_is_option else None,
                    indicators={**indicators,
                        "_tcb_structure_failure": (
                            getattr(strategy, "last_tcb_structure_failure", None)
                            if strategy_name == "TrendCompressionBreakout"
                            and reason == "trend_compression_structure_not_confirmed"
                            else None
                        ),
                        "_research_stage_results": {
                        "regime_route": "passed" if eligibility_regimes or guarded_vwap else "not_evaluated",
                        "direction_route": "passed" if strategy_name in {"SMC", "VWAPPro", "ORBPro", "TrendCompressionBreakout"} and symbol_is_option else "not_applicable",
                        "native_strategy_vote": "no_vote",
                        "risk": "not_evaluated", "execution": "not_evaluated",
                    }},
                )
                no_vote_reason_counts[reason] = no_vote_reason_counts.get(reason, 0) + 1
                strategy_reasons[strategy.name] = reason
                # Quote freshness does not prove that this option candle traded.
                # A bounded, per-symbol sample distinguishes an absent volume
                # field from a genuine zero without relaxing this no-vote gate.
                if strategy_name == "VWAPPro" and reason == "option_candle_no_trades":
                    # This is strictly a sampled diagnostic. The no-vote
                    # remains unchanged. Sampling before history calls also
                    # bounds the read overhead, not only the log emission.
                    seen = getattr(self, "_option_volume_parity_sampled_at", None)
                    if not isinstance(seen, dict):
                        seen = {}
                        self._option_volume_parity_sampled_at = seen
                    now_sample = time.monotonic()
                    if now_sample - float(seen.get(symbol, -1e10)) >= 60.0:
                        seen[symbol] = now_sample
                        latest_bar = None
                        indicator_complete = None
                        canonical_complete = None
                        history_getter = getattr(
                            self._indicator_engine, "get_history", None
                        )
                        if callable(history_getter):
                            try:
                                history_tail = history_getter(
                                    symbol, count=5, field="bars"
                                )
                                if history_tail:
                                    if isinstance(history_tail[-1], t.Mapping):
                                        latest_bar = history_tail[-1]
                                    indicator_complete = next(
                                        (
                                            bar
                                            for bar in reversed(history_tail)
                                            if isinstance(bar, t.Mapping)
                                            and bar.get("is_complete") is not False
                                            and bar.get("is_provisional") is not True
                                        ),
                                        None,
                                    )
                            except Exception:
                                pass  # Read-only diagnostic must not affect admission.
                        if self._data_hub is not None:
                            get_canonical_bars = getattr(
                                self._data_hub, "get_ohlc_bars", None
                            )
                            if callable(get_canonical_bars):
                                try:
                                    bars = get_canonical_bars(symbol, limit=1)
                                    if bars and isinstance(bars[-1], t.Mapping):
                                        canonical_complete = bars[-1]
                                except Exception:
                                    pass
                        evidence = describe_option_volume_evidence(
                            indicators,
                            latest_bar=latest_bar,
                            quote=(
                                opt_quote if isinstance(opt_quote, t.Mapping) else None
                            ),
                            indicator_completed_bar=indicator_complete,
                            canonical_completed_bar=canonical_complete,
                        )
                        log_throttled(
                            log,
                            f"vwap_zero_volume:{symbol}",
                            "VWAP_OPTION_VOLUME_REJECT symbol=%s raw_volume=%r avg_volume=%r bar_ts=%s bar_complete=%s bar_provisional=%s quote_version=%s data_age_s=%s history_source=%s evidence_state=%s history_bar_volume=%s quote_delta=%s quote_cumulative=%s quote_transition=%s quote_source=%s parity=%s indicator_completed_ts=%s indicator_completed_volume=%s canonical_completed_ts=%s canonical_completed_volume=%s",
                            symbol,
                            indicators.get("volume"),
                            indicators.get("avg_volume"),
                            evidence["history_bar_ts"],
                            evidence["history_bar_complete"],
                            evidence["history_bar_provisional"],
                            indicators.get("quote_update_version"),
                            indicators.get("data_age_seconds"),
                            indicators.get("history_source"),
                            evidence["state"],
                            evidence["history_bar_volume"],
                            evidence["quote_volume_delta"],
                            evidence["quote_volume_cumulative"],
                            evidence["quote_volume_transition_state"],
                            evidence["quote_source"],
                            evidence["completed_bar_parity"],
                            evidence["indicator_completed_ts"],
                            evidence["indicator_completed_volume"],
                            evidence["canonical_completed_ts"],
                            evidence["canonical_completed_volume"],
                            interval_sec=60.0,
                            level=logging.INFO,
                            extra={
                                "event": "VWAP_OPTION_VOLUME_REJECT",
                                "symbol": symbol,
                                "raw_volume": indicators.get("volume"),
                                "bar_ts": evidence["history_bar_ts"],
                                "quote_version": indicators.get(
                                    "quote_update_version"
                                ),
                                "volume_evidence": evidence,
                            },
                        )
                continue
            if guarded_native_vwap and (
                (base_signal.metadata or {}).get("vwap_continuation_proof") != "retest_rebreak"
                or not (
                    (base_signal.metadata or {}).get("vwap_guarded_unknown_retest") is True
                    or (base_signal.metadata or {}).get("vwap_guarded_pending_trend_retest") is True
                )
            ):
                strategy_reasons[strategy_name] = "guarded_vwap_retest_unproven"
                no_vote_reason_counts["guarded_vwap_retest_unproven"] = no_vote_reason_counts.get("guarded_vwap_retest_unproven", 0) + 1
                continue
            if strategy_name == "RangeVWAPReclaim":
                emitted = base_signal.metadata or {}
                side = emitted.get("side")
                setup_id = emitted.get("setup_id")
                if (
                    emitted.get("role") == "trigger"
                    and emitted.get("can_trigger") is True
                    and side in ("CE", "PE")
                    and isinstance(setup_id, str)
                    and setup_id
                ):
                    # Only this invocation's freshly emitted trigger can be
                    # released. A duplicate evaluation returns no signal.
                    range_reservations.append((side, setup_id))
            adjusted = base_signal
            signals.append(adjusted)
            vote = signal_to_evidence(adjusted, strategy.name)
            if vote.metadata.get("side_conflict"):
                signals.pop()
                reason = "strategy_contract_side_conflict"
                no_vote_reason_counts[reason] = no_vote_reason_counts.get(reason, 0) + 1
                strategy_reasons[strategy.name] = reason
                self._record_strategy_no_vote_observability(strategy_name, reason)
                recorder = getattr(strategy, "_record_evaluation_failure", None)
                if callable(recorder):
                    # A contract violation is a strategy fault, not a no-trade.
                    recorder(ValueError(reason))
                log.error(
                    "STRATEGY_CONTRACT_SIDE_CONFLICT strategy=%s symbol=%s "
                    "metadata_side=%s contract_side=%s",
                    strategy.name,
                    symbol,
                    vote.metadata.get("side_from_metadata"),
                    vote.side,
                    extra={
                        "event": "STRATEGY_CONTRACT_SIDE_CONFLICT",
                        "strategy": strategy.name,
                        "symbol": symbol,
                    },
                )
                continue
            vote.metadata["regime_name"] = normalize_regime(
                indicators.get("regime")
            ).value
            vote.metadata["regime_routing_mode"] = (
                "eligibility_checked"
                if indicators.get("regime") is not None
                else "strategy_owned_unknown_regime"
            )
            setup_type = str(vote.metadata.get("setup_type") or "").lower()
            strategy_key = normalize_strategy_name(strategy_name)
            vote.metadata["setup_category"] = (
                "range_mean_reversion"
                if strategy_key == "range_vwap_reclaim"
                else "opening_breakout"
                if strategy_key == "orb_pro"
                else "trend_compression_breakout"
                if strategy_key == "trend_compression_breakout"
                else "liquidity_sweep_reclaim"
                if strategy_key == "smc_lite"
                else "trend_pullback_retest"
                if "retest" in setup_type
                else "trend_continuation"
                if strategy_key == "vwap_pro"
                else "context"
            )
            signal_votes.append((adjusted, vote))

        # Preserve every structurally valid vote. MAX_STRATEGY_VOTES is kept
        # as observability only: numeric ranking must not decide which strategy
        # evidence is discarded before consensus.
        if len(signal_votes) > max_votes:
            log.info(
                "STRATEGY_VOTE_COUNT_ABOVE_REFERENCE symbol=%s votes=%s reference_max=%s",
                symbol,
                len(signal_votes),
                max_votes,
                extra={
                    "event": "STRATEGY_VOTE_COUNT_ABOVE_REFERENCE",
                    "symbol": symbol,
                    "votes": len(signal_votes),
                    "reference_max": max_votes,
                },
            )

        elapsed = time.monotonic() - evaluation_start
        if elapsed > 3.0:
            log.warning(
                "Strategy evaluation exceeded watchdog threshold",
                extra={
                    "event": "strategy_eval_watchdog",
                    "symbol": symbol,
                    "elapsed_seconds": elapsed,
                },
            )

        if no_vote_reason_counts:
            log.debug(
                "STRATEGY_NO_VOTE_SUMMARY symbol=%s eval_id=%s no_vote_reason_counts=%s strategy_reasons=%s trigger_vote_count=%s context_vote_count=%s final_block_reason=%s",
                symbol,
                eval_id,
                no_vote_reason_counts,
                strategy_reasons,
                len(signals),
                0,
                "no_strategy_signal" if not signals else "partial",
                extra={"event": "STRATEGY_NO_VOTE_SUMMARY", "symbol": symbol, "eval_id": eval_id, "no_vote_reason_counts": no_vote_reason_counts, "strategy_reasons": strategy_reasons, "trigger_vote_count": len(signals), "context_vote_count": 0, "final_block_reason": "no_strategy_signal" if not signals else "partial"},
            )
            smc_reasons = {"smc_history_count_missing", "smc_insufficient_history"}
            smc_reason_counts = {k: v for k, v in no_vote_reason_counts.items() if k in smc_reasons}
            if smc_reason_counts:
                now = time.monotonic()
                win = 30.0
                summary = getattr(self, "_smc_history_no_vote_summary", None)
                if isinstance(summary, dict):
                    window_start = float(summary.get("window_start", now) or now)
                    if now - window_start >= win:
                        self._emit_smc_history_no_vote_summary(
                            summary=summary,
                            indicators=indicators,
                            window_seconds=win,
                        )
                        summary = None
                if not isinstance(summary, dict):
                    summary = {"window_start": now, "symbols": set(), "total_no_votes": 0, "reason_counts": {}, "domain_counts": {}, "symbol_counts": {}}
                    self._smc_history_no_vote_summary = summary
                summary["symbols"].add(symbol)
                domain = str(indicators.get("history_domain_used") or "unknown")
                summary["domain_counts"][domain] = int(summary["domain_counts"].get(domain, 0)) + sum(smc_reason_counts.values())
                for reason, count in smc_reason_counts.items():
                    summary["reason_counts"][reason] = int(summary["reason_counts"].get(reason, 0)) + int(count)
                    summary["total_no_votes"] = int(summary["total_no_votes"]) + int(count)
                    summary["symbol_counts"][symbol] = int(summary["symbol_counts"].get(symbol, 0)) + int(count)
        if not signals:
            _release_unforwarded_range(None)
            missing = sorted(
                name
                for name in self._required_indicators
                if indicators.get(name) is None
            )
            log_throttled(
                log,
                key=f"strategy_manager_no_signal:{symbol}",
                msg="Condition met: strategy_manager_no_signal",
                level=logging.DEBUG,
                interval_sec=10.0,
                extra={
                    "event": "strategy_manager_no_signal",
                    "symbol": symbol,
                    "disabled_strategies": disabled,
                    "no_signal_strategies": empty[:8],
                    "no_signal_count": len(empty),
                    "error_strategies": errors,
                    "missing_indicators": missing,
                    "volume": indicators.get("volume"),
                    "avg_volume": indicators.get("avg_volume"),
                    "no_vote_reason_counts": no_vote_reason_counts,
                },
            )
            self._record_no_signal_summary(
                symbol=symbol,
                missing=missing,
                indicators=indicators,
                error_strategies=errors,
            )
            primary_reason = "no_strategy_signal"
            category = "strategy_no_trigger"
            # Preserve explicit upstream context causes before strategy
            # no-vote reasons so a healthy fail-closed transition is not
            # misclassified as alpha failure.
            canonical_cause = self._canonical_no_signal_root_cause(indicators)
            if canonical_cause is not None:
                category, primary_reason = canonical_cause
            elif no_vote_reason_counts.get("underlying_direction_conflict"):
                primary_reason = "underlying_direction_conflict"
                category = "context_direction_conflict"
            elif no_vote_reason_counts.get("tick_direction_missing_or_neutral"):
                primary_reason = "tick_direction_missing_or_neutral"
                category = "option_tick_direction_neutral"
            elif no_vote_reason_counts.get("negative_premium_flow"):
                primary_reason = "negative_premium_flow"
                category = "premium_flow_negative"
            elif no_vote_reason_counts.get("single_vote_scalp_disabled"):
                primary_reason = "single_vote_scalp_disabled"
                category = "strategy_single_vote_disabled"
            elif no_vote_reason_counts.get("not_selected_or_near_atm"):
                primary_reason = "not_selected_or_near_atm"
                category = "candidate_not_selected_or_near_atm"
            elif any(no_vote_reason_counts.get(r) for r in ("no_liquidity_sweep", "premium_not_reversing_up", "smc_structure_required_live")):
                primary_reason = next((r for r in ("no_liquidity_sweep", "premium_not_reversing_up", "smc_structure_required_live") if no_vote_reason_counts.get(r)), "no_strategy_signal")
                category = "strategy_structure_not_confirmed" if primary_reason == "smc_structure_required_live" else "strategy_no_trigger"
            elif errors:
                primary_reason = "strategy_error"
                category = "strategy_error"
            self._record_no_signal_decision(
                symbol=symbol_norm,
                category=category,
                reason=primary_reason,
                blocked_at="generate_signal_no_signals",
                indicators=indicators,
                no_vote_reason_counts=no_vote_reason_counts,
                strategy_reasons=strategy_reasons,
                trigger_vote_count=0,
                context_vote_count=0,
                trace_id=trace_id,
                eval_id=eval_id,
                final_block_reason="no_strategy_signal",
            )
            _log_reject(
                "no_strategy_signal",
                {
                    "missing_indicators": missing,
                    "no_signal_strategies": empty[:8],
                    "error_strategies": errors,
                    "ltp": current_price,
                    "vwap": vwap,
                    "volume": volume,
                    "avg_volume": avg_volume,
                    "no_vote_reason_counts": no_vote_reason_counts,
                    "symbol_role": symbol_role,
                },
            )
            _emit_no_signal(
                "no_strategy_signal",
                {
                    "missing_indicators": missing,
                    "no_signal_strategies": empty[:8],
                    "error_strategies": errors,
                    "no_vote_reason_counts": no_vote_reason_counts,
                    "symbol_role": symbol_role,
                },
            )
            blocker_reason = "strategy_no_vote_present:" + ",".join(sorted(str(k) for k in no_vote_reason_counts))
            self._log_strategy_combiner_blocker(
                symbol=symbol,
                signal_votes=signal_votes,
                indicators=indicators,
                combined=None,
                blocked_reason=blocker_reason,
                no_vote_reason_counts=no_vote_reason_counts,
            )
            no_signal_reasons.append("no_strategy_signal")
            _emit_strategy_exit()
            return None

        combined = self._combine_strategy_votes(
            symbol=symbol,
            signals=signal_votes,
            indicators=indicators,
            no_vote_reason_counts=no_vote_reason_counts,
            strategy_reasons=strategy_reasons,
        )
        _release_unforwarded_range(combined)
        if combined is None or not bool(getattr(combined, "metadata", {}).get("is_approved")):
            decision = self.get_last_no_signal_decision(symbol)
            blocked_reason = str(getattr(decision, "reason", "") or "") or ("combined_none" if combined is None else "combined_not_approved")
            self._log_strategy_combiner_blocker(
                symbol=symbol,
                signal_votes=signal_votes,
                indicators=indicators,
                combined=combined,
                blocked_reason=blocked_reason,
                no_vote_reason_counts=no_vote_reason_counts,
            )
        if combined and bool(getattr(combined, "metadata", {}).get("is_approved")):
            # Persist the regime source distinction through the order/ledger
            # boundary; a stable TREND label is not raw detector verification.
            if isinstance(combined.metadata, dict):
                combined.metadata.setdefault("regime_stable", stable_regime_name)
                combined.metadata.setdefault("regime_effective", regime_name)
                combined.metadata.setdefault("regime_raw", raw_regime_name)
                combined.metadata["regime_guarded_vwap_retest_only"] = guarded_vwap
                combined.metadata["regime_context_only"] = context_only
                combined.metadata.setdefault("regime_gate_allowed", regime_allowed)
                combined.metadata.setdefault(
                    "regime_completed_bar_timestamp", adjustments.get("completed_bar_timestamp")
                )
                combined.metadata.setdefault(
                    "regime_broader_context",
                    {
                        key: adjustments.get(key)
                        for key in (
                            "verified_completed_bars",
                            "atr_bps",
                            "broader_60bar_displacement_bps",
                            "broader_60bar_directional_efficiency",
                        )
                    },
                )
                combined.metadata.setdefault(
                    "regime_evidence_status", regime_decision_action
                )
            log_throttled(
                log,
                f"strategy_stage_qualified:{symbol}",
                "STRATEGY_STAGE_QUALIFIED stage=setup symbol=%s strategy=%s setup_category=%s regime=%s economic_ranking_live=%s",
                symbol,
                (combined.metadata or {}).get("strategy"),
                (combined.metadata or {}).get("setup_category"),
                normalize_regime(indicators.get("regime")).value,
                False,
                interval_sec=15.0,
                extra={
                    "event": "STRATEGY_STAGE_QUALIFIED",
                    "stage": "setup",
                    "symbol": symbol,
                    "setup_category": (combined.metadata or {}).get("setup_category"),
                },
            )
            exit_result = "signal"
            signal_action = combined.action
            _emit_strategy_exit()
            return combined
        if combined is None:
            log_throttled(
                log,
                f"strategy_manager_no_combined:{symbol}",
                (
                    "strategy_manager_no_combined_signal symbol=%s no_vote_reason_counts=%s "
                    "direction_bias=%s underlying_direction_bias=%s context_age_seconds=%s"
                ),
                symbol,
                no_vote_reason_counts,
                indicators.get("direction_bias"),
                indicators.get("underlying_direction_bias"),
                indicators.get("context_age_seconds"),
                interval_sec=30.0,
                extra={
                    "event": "strategy_manager_no_combined_signal",
                    "symbol": symbol,
                    "no_vote_reason_counts": no_vote_reason_counts,
                },
            )
            _log_reject(
                "no_strategy_signal",
                {
                    "stage": "combine",
                    "ltp": current_price,
                    "vwap": vwap,
                    "volume": volume,
                    "avg_volume": avg_volume,
                    "no_vote_reason_counts": no_vote_reason_counts,
                    "symbol_role": symbol_role,
                },
            )
            _emit_no_signal("data_invalid", {"stage": "combine"})
            no_signal_reasons.append("combine_none")
        else:
            _log_reject(
                "no_strategy_signal",
                {
                    "stage": "combine_not_approved",
                    "action": combined.action,
                    "ltp": current_price,
                    "vwap": vwap,
                    "volume": volume,
                    "avg_volume": avg_volume,
                    "no_vote_reason_counts": no_vote_reason_counts,
                    "symbol_role": symbol_role,
                },
            )
            _emit_no_signal("data_invalid", {"stage": "combine_not_approved"})
            no_signal_reasons.append("combine_not_approved")
        _emit_strategy_exit()
        return None

    def _is_live_mode(self) -> bool:
        """Return True only when strategy logic is allowed to behave as live."""
        execution_mode = str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
        enable_live = self._env_bool("ENABLE_LIVE", False) or self._env_bool(
            "ENABLE_LIVE_TRADING", False
        )
        paper_enabled = self._env_bool("PAPER__ENABLED", False) or self._env_bool(
            "PAPER_MODE", False
        )
        shadow_enabled = self._env_bool("SHADOW_MODE", False)
        return (
            (execution_mode == "LIVE_SIMULATION" or (execution_mode == "LIVE" and enable_live))
            and not paper_enabled
            and not shadow_enabled
        )

    def _env_bool(self, name: str, default: bool) -> bool:
        """Args: env key/default. Returns: parsed bool. Raises: none."""
        return str(os.getenv(name, str(default).lower())).strip().lower() in {"1", "true", "yes", "on"}

    def _env_float(self, name: str, default: float) -> float:
        """Args: env key/default. Returns: parsed float. Raises: none."""
        from nifty_scalper_bot.config.env_utils import parse_float_env
        return parse_float_env(os.getenv(name), default)


    def _live_context_max_age_seconds(self) -> float:
        """Args: none. Returns: live context max age seconds. Raises: none."""
        default_age = self._env_float("MAX_CONTEXT_AGE_SECONDS", 5.0)
        if self._is_live_mode():
            return max(0.1, default_age)
        return max(0.1, self._env_float("STRATEGY_CONTEXT_MAX_AGE_SECONDS", 120.0))

    def _context_vote_is_timestamped(
        self,
        vote: StrategyEvidence,
        *,
        max_age_s: float | None = None,
    ) -> bool:
        """Return whether context evidence proves it is current."""
        metadata = dict(vote.metadata or {})
        max_age = max(0.0, self._env_float("CONTEXT_VOTE_MAX_AGE_SEC", 30.0))
        if max_age_s is not None:
            max_age = min(max_age, max(0.0, max_age_s))

        raw_monotonic = metadata.get("vote_monotonic")
        try:
            stamped_monotonic = float(raw_monotonic)
        except (TypeError, ValueError):
            stamped_monotonic = 0.0
        if isfinite(stamped_monotonic) and stamped_monotonic > 0:
            age = time.monotonic() - stamped_monotonic
            return 0.0 <= age <= max_age

        raw = metadata.get("vote_timestamp")
        try:
            stamped = float(raw)
        except (TypeError, ValueError):
            return False
        if not isfinite(stamped) or stamped <= 0:
            return False
        return 0.0 <= (time.time() - stamped) <= max_age

    def _is_selected_or_near_atm(self, symbol: str, metadata: dict[str, t.Any], indicators: t.Mapping[str, t.Any]) -> tuple[bool, dict[str, t.Any]]:
        """Args: symbol/metadata/indicators. Returns: selected bool + audit metadata. Raises: none."""
        symbol_norm = str(symbol or "").strip().upper()
        selected_ce = str(metadata.get("selected_ce") or indicators.get("selected_ce") or "")
        selected_pe = str(metadata.get("selected_pe") or indicators.get("selected_pe") or "")
        selected_set = {selected_ce.strip().upper(), selected_pe.strip().upper()}
        selected_set.discard("")
        selected_option = bool(metadata.get("is_selected_option") or indicators.get("is_selected_option") or symbol_norm in selected_set)
        near_atm_threshold = self._env_float("STRATEGY_NEAR_ATM_THRESHOLD_POINTS", 50.0)
        strike_distance_from_atm = metadata.get("strike_distance_from_atm", indicators.get("strike_distance_from_atm"))
        try:
            strike_distance = float(strike_distance_from_atm)
            near_atm = bool(
                isfinite(strike_distance)
                and 0.0 <= strike_distance
                and isfinite(near_atm_threshold)
                and 0.0 <= near_atm_threshold
                and strike_distance <= near_atm_threshold
            )
        except (TypeError, ValueError):
            strike_distance = None
            near_atm = False
        selected_ok = selected_option or near_atm
        return selected_ok, {"selected_ce": selected_ce, "selected_pe": selected_pe, "strike_distance_from_atm": strike_distance, "near_atm_threshold": near_atm_threshold, "is_selected_option": selected_option, "selected_ok_reason": "selected_option" if selected_option else "near_atm" if near_atm else "not_selected_or_near_atm", "near_atm": near_atm}


    def _log_strategy_combiner_blocker(
        self,
        *,
        symbol: str,
        signal_votes: list[tuple[Signal, StrategyEvidence]],
        indicators: t.Mapping[str, t.Any],
        combined: Signal | None,
        blocked_reason: str | None,
        no_vote_reason_counts: t.Mapping[str, int] | None = None,
    ) -> None:
        """Log structural strategy-arbitration blockers."""
        indicator_map = dict(indicators or {})
        trigger_votes, context_votes, rejected = partition_votes(signal_votes)
        combined_md = (
            dict(getattr(combined, "metadata", {}) or {})
            if combined is not None
            else {}
        )
        selected_ok, selected_meta = self._is_selected_or_near_atm(
            symbol, combined_md, indicator_map
        )
        log.debug(
            "STRATEGY_COMBINER_BLOCKER symbol=%s trigger_count=%s context_count=%s "
            "rejected_setups=%s selected_ok=%s selected_reason=%s blocked_reason=%s",
            symbol,
            len(trigger_votes),
            len(context_votes),
            rejected,
            selected_ok,
            selected_meta.get("selected_ok_reason"),
            blocked_reason
            or combined_md.get("blocked_reason")
            or "combined_not_approved",
            extra={
                "event": "STRATEGY_COMBINER_BLOCKER",
                "symbol": symbol,
                "trigger_count": len(trigger_votes),
                "context_count": len(context_votes),
                "rejected_setups": rejected,
                "selected_ok": selected_ok,
                "selected_ok_reason": selected_meta.get("selected_ok_reason"),
                "direction_bias": indicator_map.get("underlying_direction_bias")
                or indicator_map.get("direction_bias"),
                "direction_state": indicator_map.get("underlying_direction_state"),
                "blocked_reason": blocked_reason
                or combined_md.get("blocked_reason")
                or "combined_not_approved",
                "no_vote_reason_counts": dict(no_vote_reason_counts or {}),
                "combined_present": combined is not None,
                "combined_is_approved": bool(combined_md.get("is_approved")),
            },
        )

    def _combine_strategy_votes(
        self,
        *,
        symbol: str,
        signals: list[tuple[Signal, StrategyEvidence]],
        indicators: t.Mapping[str, t.Any],
        no_vote_reason_counts: t.Mapping[str, int] | None = None,
        strategy_reasons: t.Mapping[str, str] | None = None,
    ) -> Signal | None:
        """Approve only structurally valid, direction-aligned entry evidence."""
        symbol_norm = str(symbol or "").strip().upper()
        indicator_map = dict(indicators or {})

        def _record_no_signal(
            category: str,
            reason_text: str,
            blocked_at: str,
            *,
            trigger_vote_count: int = 0,
            context_vote_count: int = 0,
            flow_recheck_at: float | None = None,
        ) -> None:
            self._last_no_signal_decision_by_symbol[symbol_norm] = StrategyNoSignalDecision(
                symbol=symbol_norm,
                eval_id=str(
                    indicator_map.get("eval_id") or indicator_map.get("trace_id") or ""
                )
                or None,
                final_block_reason=reason_text,
                category=category,
                reason=reason_text,
                blocked_at=blocked_at,
                no_vote_reason_counts=dict(no_vote_reason_counts or {}),
                strategy_reasons=dict(strategy_reasons or {}),
                direction_bias=str(indicator_map.get("direction_bias") or "").upper()
                or None,
                underlying_direction_bias=str(
                    indicator_map.get("underlying_direction_bias") or ""
                ).upper()
                or None,
                context_age_seconds=(
                    float(indicator_map.get("context_age_seconds"))
                    if indicator_map.get("context_age_seconds") is not None
                    else None
                ),
                trigger_vote_count=trigger_vote_count,
                context_vote_count=context_vote_count,
                selected_ce=str(indicator_map.get("selected_ce") or "") or None,
                selected_pe=str(indicator_map.get("selected_pe") or "") or None,
                trace_id=str(indicator_map.get("trace_id") or "") or None,
                flow_recheck_at=flow_recheck_at,
            )

        if not signals:
            return None

        for signal, _evidence in signals:
            if signal.action in {"CLOSE_LONG", "CLOSE_SHORT"}:
                metadata = dict(signal.metadata or {})
                metadata["approval_path"] = "close_signal"
                metadata["is_approved"] = True
                return Signal(
                    action=signal.action,
                    symbol=signal.symbol,
                    quantity=signal.quantity,
                    confidence=signal.confidence,
                    reason=signal.reason,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    metadata=metadata,
                )

        trigger_votes, context_votes, rejected_setups = partition_votes(signals)
        if rejected_setups:
            log.info(
                "STRUCTURAL_SETUP_REJECTED symbol=%s rejected=%s",
                symbol_norm,
                rejected_setups,
                extra={
                    "event": "STRUCTURAL_SETUP_REJECTED",
                    "symbol": symbol_norm,
                    "rejected": rejected_setups,
                },
            )
        if not trigger_votes:
            _record_no_signal(
                "strategy_no_trigger",
                "no_setup_valid_trigger",
                "strategy_structural_contract",
                context_vote_count=len(context_votes),
            )
            return None

        trigger_sides = {
            str(evidence.side or "").upper()
            for _signal, evidence in trigger_votes
            if str(evidence.side or "").upper() in {"CE", "PE"}
        }
        if len(trigger_sides) != 1:
            _record_no_signal(
                "strategy_direction_conflict",
                "trigger_side_conflict",
                "strategy_structural_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            return None
        side = next(iter(trigger_sides))
        direction = str(
            indicator_map.get("underlying_direction_bias")
            or indicator_map.get("direction_bias")
            or ""
        ).upper()
        direction_state = str(
            indicator_map.get("underlying_direction_state") or ""
        ).upper()
        excluded_unconfirmed_triggers: list[str] = []
        # Only this dedicated completed-futures reversal may oppose the older
        # trend classifier. Other same-side triggers cannot borrow its proof
        # or veto it merely by being present. Preserve ordinary arbitration
        # when the underlying direction already supports the candidate.
        if side != direction and len(trigger_votes) > 1:
            verified_reversals = [
                (signal, evidence)
                for signal, evidence in trigger_votes
                if verified_range_vwap_reversal(
                    dict(signal.metadata or {}), strategy=evidence.strategy, side=side
                )
            ]
            if len(verified_reversals) == 1:
                excluded_unconfirmed_triggers = [
                    str(evidence.strategy)
                    for signal, evidence in trigger_votes
                    if signal is not verified_reversals[0][0]
                ]
                trigger_votes = verified_reversals
        range_reversal_verified = bool(
            len(trigger_votes) == 1
            and verified_range_vwap_reversal(
                dict(trigger_votes[0][0].metadata or {}),
                strategy=trigger_votes[0][1].strategy,
                side=side,
            )
        )
        neutral_range_reversal = bool(
            range_reversal_verified
            and direction_state == UnderlyingDirectionState.NEUTRAL.value
            and indicator_map.get("range_neutral_context_verified") is True
            and (normalize_regime(indicator_map.get("regime")) is MarketRegime.RANGE
                 or (indicator_map.get("regime_context_only") is True
                     and (trigger_votes[0][0].metadata or {}).get("range_native_context_only") is True))
        )
        if direction_state == UnderlyingDirectionState.TRANSITION.value:
            _record_no_signal(
                "context_direction_transition",
                "underlying_direction_transition",
                "direction_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            return None
        if direction not in {"CE", "PE"} and not neutral_range_reversal:
            _record_no_signal(
                "context_direction_unavailable",
                "underlying_direction_unavailable",
                "direction_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            return None

        # Continuation-only live admission. Counter-trend entries require a future,
        # separately modeled reversal contract based on underlying structure; option
        # premium behaviour or OrderFlow may never override underlying direction.
        if side != direction and not range_reversal_verified:
            _record_no_signal(
                "countertrend_block",
                "countertrend_requires_structural_reversal_contract",
                "direction_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            log.info(
                "COUNTERTREND_ENTRY_BLOCKED symbol=%s trigger_side=%s underlying=%s",
                symbol_norm,
                side,
                direction,
                extra={
                    "event": "COUNTERTREND_ENTRY_BLOCKED",
                    "symbol": symbol_norm,
                    "trigger_side": side,
                    "underlying_direction": direction,
                    "direction_state": direction_state,
                },
            )
            return None

        selected_ok, selected_meta = self._is_selected_or_near_atm(
            symbol_norm, dict(trigger_votes[0][0].metadata or {}), indicator_map
        )
        if not selected_ok:
            _record_no_signal(
                "candidate_not_selected_or_near_atm",
                "not_selected_or_near_atm",
                "candidate_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            return None

        # Capture SMC provenance before filtering unconfirmed votes: a valid
        # VWAP vote must not erase SMC's distinct confirmation-wait record.
        smc_trigger_votes = [
            (signal, evidence)
            for signal, evidence in trigger_votes
            if str(evidence.strategy or "").strip().upper() == "SMC"
        ]

        smc_setup_ids = {
            str(
                (signal.metadata or {}).get("setup_id")
                or (evidence.metadata or {}).get("setup_id")
                or ""
            )
            for signal, evidence in smc_trigger_votes
        }

        def _observe_smc_confirmation_wait(reason: str) -> None:
            # Keep the already-qualified trigger's lifecycle stage. A move
            # back to CONFIRMING would be ignored by the monotonic registry.
            # This is observability only: no additional vote or admission.
            for candidate_signal, evidence in smc_trigger_votes:
                metadata = dict(candidate_signal.metadata or {})
                setup_id = metadata.get("setup_id") or (
                    evidence.metadata or {}
                ).get("setup_id")
                if not setup_id:
                    continue
                transition_setup(
                    SetupStage.TRIGGER_QUALIFIED,
                    strategy="SMC",
                    setup_id=setup_id,
                    symbol=candidate_signal.symbol,
                    side=side,
                    reason=reason,
                )

        # One freshness/quality decision for this synchronous arbitration.
        # Conflict and alignment must consume the same eligible observations.
        eligible_context = [
            evidence
            for _signal, evidence in context_votes
            if self._context_vote_is_timestamped(evidence)
            and bool((evidence.metadata or {}).get("context_quality_eligible"))
        ]
        conflicting_context = [
            evidence
            for evidence in eligible_context
            if bool((evidence.metadata or {}).get("effective_context_conflict"))
            and not (
                range_reversal_verified
                and range_legacy_context_mismatch_only(
                    evidence,
                    expected_symbol=symbol_norm,
                    expected_quote_version=indicator_map.get("quote_update_version"),
                )
            )
        ]
        if conflicting_context:
            # Reset unconsumed persistence even on this early veto. A later
            # supportive book cannot bridge an observed adverse context.
            tracker = getattr(self, "_smc_sustained_flow_tracker", None)
            if tracker is not None:
                for setup_id in smc_setup_ids - {""}:
                    tracker.observe(
                        setup_id=setup_id,
                        symbol=symbol_norm,
                        side=side,
                        votes=(),
                        monotonic_now=time.monotonic(),
                    )
            # Preserve the SMC trigger lifecycle while withholding entry.
            _observe_smc_confirmation_wait("fresh_opposing_context")
            _record_no_signal(
                "context_conflict",
                "fresh_opposing_context",
                "context_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
            )
            return None

        same_side_context = [
            evidence
            for evidence in eligible_context
            if str(evidence.side or "").upper() == side
            and bool((evidence.metadata or {}).get("effective_context_alignment"))
        ]
        # Trend VWAP already owns a completed structural confirmation. Fresh
        # OrderFlow that is valid and simply non-opposing is not missing data
        # and must not be treated as a redundant independent-confirmation miss.
        # Unavailable, stale, unready, or post-adverse holdoff flow stays closed.
        def _vwap_primary_retest_proven(signal: Signal, evidence: StrategyEvidence) -> bool:
            if normalize_strategy_name(evidence.strategy) != "vwap_pro":
                return False
            proof = signal.metadata or {}
            bar = proof.get("vwap_signal_bar_evidence")
            return bool(
                proof.get("vwap_continuation_proof") == "retest_rebreak"
                and proof.get("vwap_entry_reference_source") == "verified_ask"
                and proof.get("required_data_present") is True
                and proof.get("stale_data_used") is False
                and isinstance(bar, t.Mapping)
                and bar.get("timestamp")
            )

        fresh_orderflow = [
            evidence
            for evidence in eligible_context
            if normalize_strategy_name(evidence.strategy) == "order_flow"
        ]
        fresh_non_opposing_orderflow = bool(
            fresh_orderflow
            and all(
                str(evidence.side or "").upper() == side
                and (evidence.metadata or {}).get("effective_context_conflict") is False
                and (
                    (evidence.metadata or {}).get("effective_context_alignment") is True
                    or (evidence.metadata or {}).get("context_alignment_block_reason")
                    == "no_independent_flow_confirmation"
                )
                for evidence in fresh_orderflow
            )
        )

        independent_trigger_confirmation, confirming_trigger_strategies = (
            independent_same_side_confirmation(trigger_votes)
        )
        capacity_retry_requires_consensus = any(
            str(evidence.strategy or "").strip().upper() == "SMC"
            and bool(
                (signal.metadata or {}).get("capacity_rejection_retry")
                or (evidence.metadata or {}).get("capacity_rejection_retry")
            )
            for signal, evidence in trigger_votes
        )
        # A one-second OrderFlow/OFI vote is context, not independent SMC
        # entry confirmation. Keep OrderFlow's adverse-context veto above,
        # but require a separate strategy or independent trigger for SMC.
        smc_trigger_present = bool(smc_trigger_votes)
        # Research opt-in: independently timed sustained option-book evidence
        # can corroborate a fully qualified underlying SMC structural trigger.
        # OrderFlow remains context-only. Broker/risk gates remain mandatory.
        smc_sustained_flow_confirmed = False
        smc_recheck_at = None
        smc_flow_enabled = (
            str(os.getenv("SMC_SUSTAINED_FLOW_CONFIRMATION_ENABLED", "false"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        # Observe the SAME setup-keyed two-book mechanism even when admission
        # is disabled. This yields a non-trading counterfactual audit without
        # inventing a second SMC arbiter or silently changing live eligibility.
        if (
            smc_trigger_present
            and not independent_trigger_confirmation
            and not capacity_retry_requires_consensus
        ):
            if len(smc_setup_ids) == 1 and next(iter(smc_setup_ids)):
                tracker = getattr(self, "_smc_sustained_flow_tracker", None)
                if tracker is None:
                    tracker = SustainedSMCFlow()
                    self._smc_sustained_flow_tracker = tracker
                smc_sustained_flow_observed = tracker.observe(
                    setup_id=next(iter(smc_setup_ids)),
                    symbol=symbol_norm,
                    side=side,
                    votes=context_votes,
                    monotonic_now=time.monotonic(),
                )
                if smc_flow_enabled and not smc_sustained_flow_observed and len(trigger_votes) == 1:
                    smc_recheck_at = tracker.pending_deadline(
                        setup_id=next(iter(smc_setup_ids)), symbol=symbol_norm, side=side
                    )
                if smc_sustained_flow_observed:
                    log.info(
                        "SMC_SUSTAINED_FLOW_PROOF symbol=%s setup_id=%s admission_enabled=%s",
                        symbol_norm,
                        next(iter(smc_setup_ids)),
                        smc_flow_enabled,
                        extra={
                            "event": "SMC_SUSTAINED_FLOW_PROOF",
                            "symbol": symbol_norm,
                            "setup_id": next(iter(smc_setup_ids)),
                            "admission_enabled": smc_flow_enabled,
                            "is_counterfactual": not smc_flow_enabled,
                        },
                    )
                smc_sustained_flow_confirmed = bool(
                    smc_flow_enabled and smc_sustained_flow_observed
                )
        # SMC's stricter independent-confirmation contract belongs to SMC,
        # not to unrelated valid triggers sharing the same option candidate.
        # In particular, an unconfirmed SMC sweep must never veto a VWAPPro
        # trigger that independently qualifies on fresh same-side OrderFlow
        # or on Trend VWAP's own confirmation plus fresh non-opposing flow.
        trend_vwap_with_smc = bool(
            smc_trigger_present
            and any(
                _vwap_primary_retest_proven(signal, evidence)
                for signal, evidence in trigger_votes
            )
        )
        smc_orderflow_only = bool(
            smc_trigger_present
            and not independent_trigger_confirmation
            and not smc_sustained_flow_confirmed
            and (
                (
                    same_side_context
                    and all(
                        str(evidence.strategy or "").strip().upper() == "ORDERFLOW"
                        for evidence in same_side_context
                    )
                )
                or (
                    trend_vwap_with_smc
                    and fresh_non_opposing_orderflow
                    and normalize_regime(indicator_map.get("regime"))
                    is MarketRegime.TREND
                )
            )
        )
        smc_confirmation_block_reason = (
            "capacity_retry_independent_confirmation_missing"
            if capacity_retry_requires_consensus and not independent_trigger_confirmation
            else "smc_independent_confirmation_missing"
            if smc_orderflow_only
            else None
        )
        if smc_confirmation_block_reason is not None:
            remaining_triggers = [
                (signal, evidence)
                for signal, evidence in trigger_votes
                if str(evidence.strategy or "").strip().upper() != "SMC"
            ]
            if not remaining_triggers:
                _record_no_signal(
                    "strategy_confirmation_missing",
                    smc_confirmation_block_reason,
                    "context_contract",
                    trigger_vote_count=len(trigger_votes),
                    context_vote_count=len(context_votes),
                    flow_recheck_at=smc_recheck_at,
                )
                _observe_smc_confirmation_wait(smc_confirmation_block_reason)
                return None
            trigger_votes = remaining_triggers
            excluded_unconfirmed_triggers.append("SMC")
            _observe_smc_confirmation_wait(smc_confirmation_block_reason)
            log.info(
                "STRATEGY_TRIGGER_EXCLUDED symbol=%s strategy=SMC reason=%s remaining=%s",
                symbol_norm,
                smc_confirmation_block_reason,
                [evidence.strategy for _signal, evidence in trigger_votes],
                extra={
                    "event": "STRATEGY_TRIGGER_EXCLUDED",
                    "symbol": symbol_norm,
                    "strategy": "SMC",
                    "reason": smc_confirmation_block_reason,
                },
            )
        trend_vwap_only = bool(trigger_votes) and all(
            _vwap_primary_retest_proven(signal, evidence)
            for signal, evidence in trigger_votes
        )
        trend_vwap_neutral_orderflow = bool(
            trend_vwap_only
            and fresh_non_opposing_orderflow
            and normalize_regime(indicator_map.get("regime")) is MarketRegime.TREND
        )
        if (
            not independent_trigger_confirmation
            and not same_side_context
            and not smc_sustained_flow_confirmed
            and not range_reversal_verified
            and not trend_vwap_neutral_orderflow
        ):
            context_diagnostics = [
                {
                    "strategy": evidence.strategy,
                    "side": evidence.side,
                    "fresh_vote": self._context_vote_is_timestamped(evidence),
                    "eligible": bool(
                        (evidence.metadata or {}).get("context_quality_eligible")
                    ),
                    "aligned": bool(
                        (evidence.metadata or {}).get("effective_context_alignment")
                    ),
                    "conflict": bool(
                        (evidence.metadata or {}).get("effective_context_conflict")
                    ),
                    "alignment_source": (evidence.metadata or {}).get(
                        "context_alignment_source"
                    ),
                    "ofi_ready": bool((evidence.metadata or {}).get("ofi_ready")),
                    "ofi_1s_normalized": (evidence.metadata or {}).get(
                        "ofi_1s_normalized"
                    ),
                    "ofi_3s_normalized": (evidence.metadata or {}).get(
                        "ofi_3s_normalized"
                    ),
                    "ofi_update_count_3s": (evidence.metadata or {}).get(
                        "ofi_update_count_3s"
                    ),
                    "ofi_3s_span_seconds": (evidence.metadata or {}).get(
                        "ofi_3s_span_seconds"
                    ),
                    "ofi_sustained_confirmation": bool(
                        (evidence.metadata or {}).get("ofi_sustained_confirmation")
                    ),
                    "ofi_reversal_holdoff_active": bool(
                        (evidence.metadata or {}).get("ofi_reversal_holdoff_active")
                    ),
                    "ofi_reversal_holdoff_elapsed_seconds": (evidence.metadata or {}).get(
                        "ofi_reversal_holdoff_elapsed_seconds"
                    ),
                    "ofi_reversal_holdoff_seconds": (evidence.metadata or {}).get(
                        "ofi_reversal_holdoff_seconds"
                    ),
                    "alignment_block_reason": (evidence.metadata or {}).get(
                        "context_alignment_block_reason"
                    ),
                    "depth_imbalance": (evidence.metadata or {}).get(
                        "depth_imbalance"
                    ),
                    "strong_depth_conflict": bool(
                        (evidence.metadata or {}).get("strong_depth_conflicts_side")
                    ),
                    "reasons": list(evidence.reasons),
                }
                for _signal, evidence in context_votes
            ]
            reason_codes = sorted(
                {
                    str(item.get("alignment_block_reason") or "not_aligned")
                    for item in context_diagnostics
                }
            )
            log.info(
                "STRATEGY_CONFIRMATION_MISSING symbol=%s side=%s "
                "reason_codes=%s context=%s",
                symbol_norm,
                side,
                ",".join(reason_codes) if reason_codes else "no_context_votes",
                context_diagnostics,
                extra={
                    "event": "STRATEGY_CONFIRMATION_MISSING",
                    "symbol": symbol_norm,
                    "side": side,
                    "reason_codes": reason_codes,
                    "context_diagnostics": context_diagnostics,
                },
            )
            flow_recheck_at = None
            if (
                len(trigger_votes) == len(context_diagnostics) == 1
                and not capacity_retry_requires_consensus
                and (trigger_votes[0][1].strategy == "VWAPPro"
                     or (smc_trigger_present and smc_flow_enabled))
            ):
                item = context_diagnostics[0]
                duration = item["ofi_reversal_holdoff_seconds"]
                elapsed = item["ofi_reversal_holdoff_elapsed_seconds"]
                if (
                    item["strategy"] == "OrderFlow" and item["side"] == side
                    and item["fresh_vote"] and item["eligible"] and not item["conflict"]
                    and item["alignment_block_reason"] == "ofi_reversal_holdoff"
                    and item["ofi_reversal_holdoff_active"] and item["ofi_sustained_confirmation"]
                    and type(duration) in (float, int) and type(elapsed) in (float, int)
                    and isfinite(duration) and 0 <= elapsed < duration
                ):
                    flow_recheck_at = time.monotonic() + (duration - elapsed)
            _record_no_signal(
                "strategy_confirmation_missing",
                "independent_confirmation_missing",
                "context_contract",
                trigger_vote_count=len(trigger_votes),
                context_vote_count=len(context_votes),
                flow_recheck_at=flow_recheck_at,
            )
            _observe_smc_confirmation_wait("independent_confirmation_missing")
            return None

        # Observational comparison of already-approved structural candidates.
        # Keep first-eligible selection unchanged until cost-adjusted,
        # chronological evidence can support a quality-ranked alternative.
        qualified_trigger_candidates = [
            {
                "strategy": evidence.strategy,
                "signal_family": canonical_signal_family(evidence.strategy),
                "setup_id": (
                    str(
                        (signal.metadata or {}).get("setup_id")
                        or (evidence.metadata or {}).get("setup_id")
                        or ""
                    )
                    or None
                ),
                "setup_category": (evidence.metadata or {}).get("setup_category"),
            }
            for signal, evidence in trigger_votes
        ]
        primary_signal, primary_evidence = trigger_votes[0]
        metadata = dict(primary_signal.metadata or {})
        # Observability only: the live primary remains first-eligible until
        # comparable, chronological fill-based evidence supports a selector.
        economic_shadow: list[dict[str, t.Any]] = []
        quote_ask = _safe_float_value(indicator_map.get("ask"))
        quote_bid = _safe_float_value(indicator_map.get("bid"))
        if (
            quote_ask is not None
            and quote_bid is not None
            and isfinite(quote_ask)
            and isfinite(quote_bid)
            and 0 < quote_bid < quote_ask
        ):
            for candidate_signal, evidence in trigger_votes:
                stop = _safe_float_value(candidate_signal.stop_loss)
                target = _safe_float_value(candidate_signal.take_profit)
                qty = _safe_float_value(candidate_signal.quantity)
                if (
                    str(candidate_signal.symbol or "").upper() != symbol_norm
                    or candidate_signal.action != "BUY"
                    or stop is None
                    or target is None
                    or qty is None
                    or not all(isfinite(v) for v in (stop, target, qty))
                    or not (0 < stop < quote_ask < target)
                    or qty < 1
                    or not qty.is_integer()
                ):
                    continue
                try:
                    estimate = evaluate_net_reward_risk(
                        entry_price=quote_ask,
                        stop_price=stop,
                        target_price=target,
                        quantity=int(qty),
                        half_spread=(quote_ask - quote_bid) / 2.0,
                    )
                except (ArithmeticError, TypeError, ValueError):
                    # Research comparisons cannot veto an approved LIVE trigger.
                    continue
                economic_shadow.append(
                    {
                        "strategy": evidence.strategy,
                        "setup_category": (evidence.metadata or {}).get(
                            "setup_category"
                        ),
                        "net_rr_proxy": round(estimate.net_rr, 3),
                        "net_reward_proxy": round(estimate.net_reward, 2),
                        "net_risk_proxy": round(estimate.net_risk, 2),
                        "cost_model": "shared_round_trip_quote_proxy",
                    }
                )
        economic_shadow.sort(key=lambda row: row["net_rr_proxy"], reverse=True)
        approval_path = (
            "range_completed_futures_reversal_with_option_flow"
            if range_reversal_verified
            else (
                "aligned_trigger_consensus"
                if independent_trigger_confirmation
                else (
                    "smc_sustained_orderflow_confirmed"
                    if smc_sustained_flow_confirmed
                    else (
                        "trend_vwap_neutral_orderflow"
                        if trend_vwap_neutral_orderflow and not same_side_context
                        else "single_trigger_context_confirmed"
                    )
                )
            )
        )
        context_strategies = sorted(
            {str(evidence.strategy) for evidence in same_side_context}
        )
        metadata.update(selected_meta)
        metadata.update(
            {
                "is_approved": True,
                "approval_path": approval_path,
                "strategy": primary_evidence.strategy,
                "strategy_name": primary_evidence.strategy,
                "strategy_role": canonical_strategy_role(primary_evidence.strategy),
                "signal_family": canonical_signal_family(primary_evidence.strategy),
                "requires_runner_execution_validation": True,
                "direction_contract": {
                    "passed": True,
                    "side": side,
                    "underlying_direction": direction,
                    "reversal_exemption": bool(
                        range_reversal_verified and side != direction
                    ),
                    "range_neutral_context_verified": bool(
                        neutral_range_reversal and not direction
                    ),
                    "underlying_state": direction_state or None,
                    "source": indicator_map.get("direction_context_source"),
                    "age_seconds": indicator_map.get("context_age_seconds"),
                },
                "setup_contract": {
                    "passed": True,
                    "strategy": primary_evidence.strategy,
                    "setup_id": metadata.get("setup_id"),
                    "reasons": list(primary_evidence.reasons),
                },
                "confirmation_contract": {
                    "passed": True,
                    "trigger_consensus": independent_trigger_confirmation,
                    "smc_sustained_flow_confirmed": smc_sustained_flow_confirmed,
                    "range_option_flow_verified": range_reversal_verified,
                    "trend_vwap_neutral_orderflow": trend_vwap_neutral_orderflow,
                    "confirming_trigger_strategies": confirming_trigger_strategies,
                    "context_strategies": context_strategies,
                },
                "confirming_trigger_strategies": confirming_trigger_strategies,
                "context_confirmation_strategies": context_strategies,
                "context_confirmation_evidence": [
                    {
                        "strategy": evidence.strategy,
                        "side": evidence.side,
                        "reasons": list(evidence.reasons),
                        **{
                            key: evidence.metadata[key]
                            for key in (
                                "vote_timestamp",
                                "quote_update_version",
                                "quote_update_version_source",
                                "tick_age_ms",
                                "context_age_seconds",
                                "flow_confirmation_source",
                                "flow_supports_side",
                                "context_alignment_source",
                                "context_alignment_block_reason",
                                "context_fresh",
                                "quote_readiness_allowed",
                                "context_quality_eligible",
                                "effective_context_alignment",
                                "ofi_ready",
                                "ofi_1s_normalized",
                                "ofi_update_count_1s",
                                "ofi_3s_normalized",
                                "ofi_3s_complete",
                                "ofi_supports_side",
                                "ofi_conflicts_side",
                                "ofi_update_count_3s",
                                "ofi_3s_span_seconds",
                                "ofi_sustained_confirmation",
                                "ofi_reversal_holdoff_active",
                                "depth_imbalance",
                                "depth_supports_side",
                                "spread_pct",
                            )
                            if key in evidence.metadata
                        },
                    }
                    for evidence in same_side_context
                ],
                "excluded_unconfirmed_triggers": excluded_unconfirmed_triggers,
                "primary_selection_policy": "first_eligible_trigger",
                "qualified_trigger_candidates": qualified_trigger_candidates,
                "setup_category": (primary_evidence.metadata or {}).get(
                    "setup_category"
                ),
                "shadow_economic_comparison": economic_shadow,
                "shadow_economic_ranking_used_for_entry": False,
                # confidence=1.0 here is a binary gate result, not a
                # calibrated probability of winning a net-cost trade.
                "confidence_semantics": "binary_structural_admission",
                "confidence_calibrated": False,
            }
        )
        transition_setup(
            SetupStage.MANAGER_QUALIFIED,
            metadata,
            strategy=primary_evidence.strategy,
            symbol=primary_signal.symbol,
            side=side,
            reason=approval_path,
        )
        log.info(
            "STRUCTURAL_CANDIDATE_QUALIFIED symbol=%s strategy=%s side=%s approval_path=%s",
            symbol_norm,
            primary_evidence.strategy,
            side,
            approval_path,
            extra={
                "event": "STRUCTURAL_CANDIDATE_QUALIFIED",
                "symbol": symbol_norm,
                "strategy": primary_evidence.strategy,
                "side": side,
                "approval_path": approval_path,
                "direction_contract": metadata["direction_contract"],
                "setup_contract": metadata["setup_contract"],
                "confirmation_contract": metadata["confirmation_contract"],
            },
        )
        return Signal(
            action=primary_signal.action,
            symbol=primary_signal.symbol,
            quantity=primary_signal.quantity,
            confidence=1.0,
            reason=primary_signal.reason,
            stop_loss=primary_signal.stop_loss,
            take_profit=primary_signal.take_profit,
            metadata=metadata,
        )

    def increment_observability_counter(self, key: str) -> None:
        """Args: key. Returns: None. Raises: None."""

        if key in self._observability_counters:
            self._observability_counters[key] += 1

    def get_regime_hard_block_count(self) -> int:
        """Return cumulative canonical regime vetoes of option evaluations."""
        return int(self._observability_counters.get("signals_blocked_by_regime", 0))

    def _extract_regime_scale(self, adjustments: t.Mapping[str, t.Any]) -> float:
        """Args: adjustments. Returns: float. Raises: Exception."""

        try:
            raw = (
                adjustments.get("position_scale")
                or adjustments.get("size_multiplier")
                or adjustments.get("sizing_multiplier")
                or 1.0
            )
            scale = float(raw)
            if scale <= 0:
                return 1.0
            return min(scale, 3.0)
        except Exception as exc:  # noqa: BLE001
            log.error("Failure in StrategyManager._extract_regime_scale: %s", exc)
            return 1.0

    def _log_regime_gate_decision(
        self,
        *,
        symbol: str,
        allowed: bool,
        reasons: tuple[str, ...],
        snapshot: RegimeSnapshot | None,
    ) -> None:
        """Log the regime gating decision while avoiding repeated noise.

        Args:
            symbol: Trading symbol evaluated by the manager.
            allowed: ``True`` when the gate approved trading.
            reasons: Tuple describing the reasons from the regime gate.
            snapshot: Latest snapshot sourced from the regime manager.

        Returns:
            None.
        """

        log.debug(
            "Entered StrategyManager._log_regime_gate_decision",
            extra={"event": "strategy_regime_gate_log", "symbol": symbol},
        )

        now = time.time()

        # ---------- SAFE NORMALIZATION (NO ASSUMPTIONS) ----------
        regime_val: str | None = None
        confidence_val: float | None = None

        if isinstance(snapshot, RegimeSnapshot):
            regime_val = snapshot.regime
            confidence_val = snapshot.confidence
        elif isinstance(snapshot, dict):
            regime_val = snapshot.get("regime")
            confidence_val = snapshot.get("confidence")
        elif isinstance(snapshot, str):
            regime_val = snapshot
            confidence_val = None
        # snapshot may also be None -> leave as None
        # ---------------------------------------------------------

        gate_key = (allowed, reasons, regime_val)

        extras = {
            "event": (
                "strategy_regime_gate_allow"
                if allowed
                else "strategy_regime_gate_block"
            ),
            "symbol": symbol,
            "regime": regime_val,
            "confidence": confidence_val,
            "reasons": list(reasons),
        }

        if self._last_regime_gate == gate_key:
            if (now - self._last_regime_gate_at) < self._regime_gate_cooldown:
                return
            self._last_regime_gate_at = now
            log.debug("Condition met: strategy_regime_gate_unchanged", extra=extras)
            return

        self._last_regime_gate = gate_key
        self._last_regime_gate_at = now
        if allowed:
            log.info("Condition met: strategy_regime_gate_allow", extra=extras)
        else:
            log.info("Condition met: strategy_regime_gate_block", extra=extras)

    def _extract_strike_from_symbol(symbol: str) -> int | None:
        """Extract option strike from symbol. Args: symbol. Returns: strike/None. Raises: none."""
        raw = str(symbol or "").strip().upper()
        if ":" in raw:
            raw = raw.split(":", 1)[1]
        match = re.search(r"(\d{4,6})(CE|PE)$", raw.replace("-", "").replace("_", ""))
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None


__all__ = [
    "StrategyManager",
    "StrategyEvidence",
    "signal_to_evidence",
    "StrategyPerformance",
    "RegimeState",
    "RegimePerformanceBucket",
]
def _get_cached_quote_for_eval(hub: t.Any, symbol: str) -> t.Mapping[str, t.Any] | None:
    if hub is None:
        return None
    get_quote = getattr(hub, "get_quote", None)
    if callable(get_quote):
        try:
            quote = get_quote(symbol, allow_pull=False)
            if quote:
                return t.cast(t.Mapping[str, t.Any], quote)
        except TypeError:
            pass
    for method_name in ("get_latest_tick", "get_last_tick"):
        method = getattr(hub, method_name, None)
        if callable(method):
            quote = method(symbol)
            if quote:
                return t.cast(t.Mapping[str, t.Any], dict(quote))
    return None


# Install after the class and its dependencies exist. Do not suppress a failed
# installation: a partially guarded StrategyManager is unsafe in LIVE mode.
_apply_strategy_live_safety()
