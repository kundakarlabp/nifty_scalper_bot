"""Bounded, read-only evidence for selected CE/PE parity and strategy no-votes.

Responsibilities: Preserve once-per-minute rejected SMC, Trend and Range VWAP, ORB and TCB
decision-time scalar evidence, the exact bounded direction arbitration pair
and its producer-owned reason codes, signed local RANGE-breakout direction/book
observations without permission to enter,
and selected-option volume parity in journald. Preserve atomic gate denials
and owner-evaluated structural predicates, distinguishing unevaluated stages.
Preserve context-only denial, intrabar status, paired futures readiness/hazard,
and the completed bar's age at the same gate decision.
For a pending raw TREND, independently qualify a bounded, non-order local
pullback watch, including a separately labelled local-horizon conflict and
one recovery observation after an initially unready sample. For aligned TREND
VWAP distance or slope rejections, retain
a completed-candle pair and causal volume baseline, without a strategy vote.
Canonical bar callback: observe_completed_selected_pair checks paired selected
closed minutes before calling sample_selected_option_parity; no strategy vote.
Boundaries: ReplayArchive remains the only high-frequency full-depth quote tape;
the existing daily log archiver mirrors samples without a second database.
Safety: Missing or nonfinite evidence is omitted, never assumed to pass, and
cannot change order admission, broker actions or protective risk constraints.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from nifty_scalper_bot.core.option_volume_diagnostics import (
    _minute_key,
    describe_option_volume_evidence,
)
from nifty_scalper_bot.strategies.entry_evidence import canonical_max_spread_pct
from nifty_scalper_bot.utils.logging import get_logger
from nifty_scalper_bot.utils.symbols import normalize_symbol

LOGGER = get_logger(__name__)
REJECTION_STRATEGIES = frozenset(
    {"SMC", "VWAPPro", "RangeVWAPReclaim", "ORBPro", "TrendCompressionBreakout"}
)
# Frozen same-decision scalar context, never full books or credentials.
_REJECTION_CONTEXT_KEYS = (
    "ltp",
    "price",
    "close",
    "open",
    "high",
    "low",
    "bid",
    "ask",
    "spread_pct",
    "timestamp_ms",
    "last_tick_timestamp",
    "quote_update_version",
    "volume",
    "avg_volume",
    "atr",
    "vwap",
    "session_vwap",
    "exchange_vwap",
    "direction_bias",
    "underlying_direction_bias",
    "underlying_direction_state",
    "direction_transition",
    "underlying_direction_confidence",
    "underlying_data_fresh",
    "underlying_direction_available",
    "direction_resolution_reason",
    "context_age_seconds",
    "context_fresh",
    "regime",  # Effective execution regime.
    "regime_stable",
    "regime_raw",
    "regime_gate_allowed",
    "regime_context_only",
    "regime_transition_pending",
    "regime_evidence_status",
    "regime_shadow_transition_v2",
    "regime_shadow_bar_timestamp",
    "futures_price",
    "futures_vwap",
    "futures_vwap_slope",
    "futures_volume_ratio",  # Legacy sampled quote-counter ratio.
    "futures_completed_bar_volume_ratio",
    "futures_completed_bar_volume_ready",
    "futures_completed_bar_volume_symbol",
    "ema_fast",
    "ema_slow",
    "bos_confirmed",
    "choch_confirmed",
    "retest_confirmed",
    "premium_reclaim",
    "selected_ce",
    "selected_pe",
    "is_selected_option",
    "lot_size",
    "stale_data_used",
    "data_age_seconds",
    "tradable_quote",
    "quote_depth_valid",
)


def _research_scalar(value: Any) -> Any:
    """Retain finite scalar metadata only; never arrays or arbitrary mappings."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:100]
    if isinstance(value, datetime):
        return value.isoformat()
    return None


_REGIME_STRUCTURE_PREDICATES = {
    "trend": ("efficiency", "displacement", "vwap_direction", "ema_direction"),
    "range": ("window", "efficiency", "displacement", "center_crossings"),
}
_REGIME_STRUCTURE_STATUS = frozenset(
    {
        "spot_reference_missing",
        "paired_evidence_unavailable",
        "safety_regime_preempts_structure",
        "range_quiet_traded",
        "range_volume_below_floor",
        "structure_evidence_unavailable",
        "structure_price_hazard",
        "trend",
        "range",
        "structure_ambiguous",
    }
)
_REGIME_GATE_REASON_CODES = frozenset(
    {
        "regime_volume_alignment_refresh_overdue",
        "regime_volume_alignment_pending",
        "regime_unavailable_bypassed",
        "regime_unavailable",
        "regime_timestamp_invalid",
        "regime_stale_bypassed",
        "regime_stale",
        "regime_guarded_vwap_retest_only",
        "regime_guarded_pending_trend_retest",
        "regime_guarded_structural_context_retest",
        "regime_context_only_live",
        "regime_context_live_intrabar_quote_unavailable",
        "regime_context_safety_revalidation_failed",
        "regime_unknown",
        "confidence_invalid",
        "confidence_below_floor",
        "regime_completed_evidence_unavailable_or_stale",
        "regime_transition_unconfirmed",
        "regime_evidence_changed_before_entry",
        "regime_changed_before_entry",
        "regime_low_activity",
        "regime_block_event",
        "regime_block_volatile",
        "regime_block_independent_volatile",
        "regime_block_intrabar_spot_shock",
        "regime_guarded_live_intrabar_quote_unavailable",
    }
)


def _regime_gate_reasons(values: Any) -> list[str]:
    if not isinstance(values, (tuple, list)):
        return []
    return list(
        dict.fromkeys(
            value
            for value in values
            if isinstance(value, str) and value in _REGIME_GATE_REASON_CODES
        )
    )


def _project_regime_proof(proof: Any) -> dict[str, Any]:
    """Project classifier-owned evidence, never infer success from missing checks."""
    if not isinstance(proof, Mapping) or proof.get("source") != "atomic_gate_decision":
        return {}
    record = {
        key: _research_scalar(proof.get(key))
        for key in (
            "source",
            "raw_regime",
            "raw_reason",
            "raw_symbol",
            "raw_updated_at",
            "raw_completed_bar_timestamp",
            "volatility_risk_confidence",
            "futures_structure_side",
            "stable_regime",
            "stable_updated_at",
            "gate_decided_at",
        )
    }
    record["context_only_denial"] = (
        proof.get("context_only_denial")
        if type(proof.get("context_only_denial")) is bool
        else None
    )
    intrabar_status = proof.get("intrabar_safety_status")
    record["intrabar_safety_status"] = (
        intrabar_status
        if isinstance(intrabar_status, str)
        and intrabar_status in {"clear", "shock", "unavailable", "not_evaluated"}
        else None
    )
    record["context_only_live"] = (
        proof.get("context_only_live")
        if type(proof.get("context_only_live")) is bool
        else None
    )
    for key in ("futures_context_data_ready", "futures_context_hazard"):
        value = proof.get(key)
        record[key] = value if type(value) is bool else None
    age = proof.get("raw_context_bar_age_seconds")
    try:
        age_seconds = (
            float(age)
            if isinstance(age, (int, float)) and not isinstance(age, bool)
            else None
        )
    except OverflowError:
        age_seconds = None
    record["raw_context_bar_age_seconds"] = (
        age_seconds if age_seconds is not None and math.isfinite(age_seconds) else None
    )
    status = proof.get("futures_structure_status")
    record["futures_structure_status"] = (
        status
        if isinstance(status, str) and status in _REGIME_STRUCTURE_STATUS
        else None
    )
    record["structural_selection_policy"] = (
        "futures_led"
        if proof.get("structural_selection_policy") == "futures_led"
        else None
    )
    record["structural_predicates"] = {}
    for family, allowed in _REGIME_STRUCTURE_PREDICATES.items():
        failures = proof.get(f"futures_{family}_failures")
        failed_set = (
            set(failures)
            if isinstance(failures, (list, tuple))
            and all(isinstance(item, str) and item in allowed for item in failures)
            else None
        )
        record["structural_predicates"][family] = {
            name: (
                ("failed" if name in failed_set else "passed")
                if failed_set is not None
                else "not_evaluated"
            )
            for name in allowed
        }
    return record


def structural_ambiguity_watch_eligible(
    context: Mapping[str, Any], gate_reasons: tuple[str, ...]
) -> bool:
    """Recognize only completed, explicitly assessed structural ambiguity.

    This is eligibility for independent observation, never trading permission.
    """
    proof = context.get("regime_research_proof")
    if not isinstance(proof, Mapping):
        return False
    risk = proof.get("volatility_risk_confidence")
    reasons = {r for r in gate_reasons if not r.startswith("ctx_")}
    return (
        proof.get("source") == "atomic_gate_decision"
        and proof.get("raw_symbol") == "NSE:NIFTY"
        and proof.get("raw_regime") == "unknown"
        and proof.get("stable_regime") in {"range", "unknown", "trend"}
        and proof.get("raw_reason") == "futures_structure_unconfirmed"
        and proof.get("structural_selection_policy") == "futures_led"
        and proof.get("futures_structure_status") == "structure_ambiguous"
        and (
            context.get("watch_unknown_status") != "futures_efficiency_only"
            or "regime_guarded_structural_context_retest" in reasons
        )
        and isinstance(risk, (int, float))
        and not isinstance(risk, bool)
        and risk == 0.0
        and (
            context.get("regime_gate_allowed") is False
            and reasons
            in ({"regime_unknown"}, {"regime_unknown", "confidence_below_floor"})
            or context.get("regime_gate_allowed") is True
            and reasons
            == {
                "regime_guarded_vwap_retest_only",
                "regime_guarded_structural_context_retest",
            }
        )
        and all(
            isinstance(
                failures := proof.get(f"futures_{family}_failures"), (tuple, list)
            )
            and bool(failures)
            and all(isinstance(item, str) and item in allowed for item in failures)
            for family, allowed in _REGIME_STRUCTURE_PREDICATES.items()
        )
    )


def record_regime_denial_sample(
    owner: Any,
    *,
    symbol: str,
    context: Mapping[str, Any],
    gate_reasons: tuple[str, ...],
    at: datetime,
) -> dict[str, Any] | None:
    """Capture one selected-contract denied gate, never a strategy invocation."""
    if context.get("regime_gate_allowed") is not False or at.tzinfo is None:
        return None
    contract = normalize_symbol(symbol)
    if not contract.startswith("NFO:") or contract[-2:] not in {"CE", "PE"}:
        return None
    if contract != normalize_symbol(
        str(
            context.get("selected_ce" if contract[-2:] == "CE" else "selected_pe") or ""
        )
    ):
        return None
    lock = getattr(owner, "_signal_observability_lock", None)
    if lock is None:
        return None
    proof = _project_regime_proof(context.get("regime_research_proof"))
    status = proof.get("futures_structure_status") or "unavailable"
    minute = at.astimezone(timezone.utc).replace(second=0, microsecond=0).isoformat()
    with lock:
        if getattr(owner, "_research_rejections_minute", None) != minute:
            owner._research_rejections_minute = minute
            owner._research_rejections_seen = set()
        identity = (f"RegimeDenial:{status}", contract)
        if identity in owner._research_rejections_seen:
            return None
        owner._research_rejections_seen.add(identity)
    record = {
        "v": 1,
        "decision_at": at.isoformat(),
        "symbol": contract,
        "scope": "regime_gate_denial_not_strategy_vote",
        "gate_reasons": _regime_gate_reasons(gate_reasons),
        "regime_research_proof": proof,
        "stages": {
            "regime_gate": "failed",
            "strategy_route": "not_evaluated",
            "native_strategy_vote": "not_evaluated",
            "risk": "not_evaluated",
            "execution": "not_evaluated",
        },
        "quote_context": {
            key: _research_scalar(context.get(key))
            for key in (
                "bid",
                "ask",
                "bid_qty",
                "ask_qty",
                "lot_size",
                "quote_source",
                "data_age_seconds",
                "tradable_quote",
                "quote_depth_valid",
            )
            if key in context
        },
    }
    LOGGER.info(
        "RESEARCH_REGIME_DENIAL %s",
        json.dumps(record, separators=(",", ":"), allow_nan=False),
        extra={"event": "RESEARCH_REGIME_DENIAL", "symbol": contract},
    )
    return record


_DIRECTION_SOURCE_KEYS = (
    "symbol",
    "context_snapshot_version",
    "timestamp",
    "last_tick_ts_ms",
    "context_market_time_valid",
    "ltp",
    "close",
    "vwap",
    "vwap_source",
    "ema_fast",
    "ema_slow",
    "ema_50",
    "atr",
    "vwap_slope",
    "session_bias",
    "current_structure",
    "horizon_disagreement",
    "direction_bias",
    "underlying_direction_confidence",
    "direction_reversal_candidate",
    "direction_reversal_observations",
)


# Fixed codes from StrategyManager's direction derivation and stabilization.
# Keep the causal reasons, not arbitrary nested snapshot values or text.
_DIRECTION_REASON_CODES = frozenset(
    {
        "close_above_vwap",
        "close_below_vwap",
        "close_above_ema50",
        "close_below_ema50",
        "close_above_previous_close",
        "close_below_previous_close",
        "ltp_above_open",
        "ltp_below_open",
        "ema_fast_above_slow",
        "ema_fast_below_slow",
        "direction_price_inside_atr_noise_floor",
        "current_structure_ce",
        "current_structure_pe",
        "session_bias_unreliable",
        "vwap_slope_inside_atr_noise_floor",
        "vwap_slope_positive",
        "vwap_slope_negative",
        "session_bias_ce",
        "session_bias_pe",
        "futures_volume_active",
        "tick_slope_positive",
        "tick_slope_negative",
        "price_location_conflict",
        "trend_structure_conflict",
        "current_structure_unavailable",
        "session_bias_trend_fallback",
        "direction_requires_location_and_trend",
        "direction_family_conflict",
        "horizon_disagreement",
        "horizon_disagreement_research_candidate",
        "tick_direction_disagrees",
        "underlying_market_time_unavailable_or_stale",
        "direction_tie_hysteresis",
        "direction_reversal_confirmed",
        "direction_reversal_pending",
    }
)


def _direction_sources(indicators: Mapping[str, Any]) -> dict[str, Any]:
    """Project the manager's exact arbitration pair; never re-read mutable caches."""
    sources = indicators.get("_research_direction_sources")
    if not isinstance(sources, Mapping):
        return {}
    result: dict[str, Any] = {}
    for role in ("spot_context", "futures_context"):
        item = sources.get(role)
        if not isinstance(item, Mapping):
            continue
        snapshot = item.get("snapshot")
        if not isinstance(snapshot, Mapping):
            continue
        evidence = {
            key: scalar
            for key in _DIRECTION_SOURCE_KEYS
            if key in snapshot
            if (scalar := _research_scalar(snapshot[key])) is not None
        }
        reasons = snapshot.get("direction_context_reasons")
        if isinstance(reasons, (list, tuple)):
            known_reasons = list(
                dict.fromkeys(
                    reason
                    for reason in reasons
                    if isinstance(reason, str) and reason in _DIRECTION_REASON_CODES
                )
            )
            if known_reasons:
                evidence["direction_context_reasons"] = known_reasons
        evidence["fresh"] = item.get("fresh") is True
        observation_bias = item.get("observation_bias")
        evidence["observation_bias"] = (
            observation_bias
            if isinstance(observation_bias, str) and observation_bias in {"CE", "PE"}
            else None
        )
        age = _research_scalar(item.get("age_seconds"))
        if isinstance(age, (int, float)) and not isinstance(age, bool) and age >= 0:
            evidence["age_seconds"] = age
        result[role] = evidence
    return result


def project_range_watch_quote(
    quote: Mapping[str, Any], contract_metadata: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Freeze one cached book before manager enrichment mixes scalar sources."""
    fields = {
        key: _research_scalar(quote.get(key))
        for key in (
            "symbol",
            "source",
            "timestamp",
            "timestamp_ms",
            "source_timestamp_valid",
            "timestamp_quality",
            "timestamp_source",
            "quote_identity_token_mismatch",
            "hard_readiness_eligible",
            "instrument_token",
            "quote_update_version",
            "tradable_quote",
            "bid",
            "ask",
            "bid_ask_source",
        )
    }
    # Resolve the lot from the broker instrument row for this exact quote.
    # No inherited option indicator lot, default, or cross-strike assumption.
    from nifty_scalper_bot.instruments.active_contracts import (
        canonical_nifty_option_symbol,
    )

    if isinstance(contract_metadata, Mapping):
        contract = canonical_nifty_option_symbol(quote.get("symbol"))
        meta_symbol = canonical_nifty_option_symbol(
            contract_metadata.get("tradingsymbol") or contract_metadata.get("symbol")
        )
        raw_lot = contract_metadata.get("lot_size")
        meta_token = contract_metadata.get("instrument_token")
        quote_token = quote.get("instrument_token")
        try:
            lot, token = float(str(raw_lot)), float(str(meta_token))
            if (
                contract is not None
                and contract == meta_symbol
                and str(contract_metadata.get("name") or "").upper() == "NIFTY"
                and str(contract_metadata.get("instrument_type") or "").upper()
                == contract[-2:]
                and not isinstance(raw_lot, bool)
                and not isinstance(meta_token, bool)
                and not isinstance(quote_token, bool)
                and math.isfinite(lot)
                and 0 < lot < 10000
                and lot.is_integer()
                and math.isfinite(token)
                and token > 0
                and token.is_integer()
                and token == float(str(quote_token))
            ):
                fields["lot_size"] = int(lot)
                fields["lot_source"] = "instrument_manager"
        except (ValueError, TypeError, OverflowError):
            pass
    depth = quote.get("depth")
    if isinstance(depth, Mapping):
        for name in ("buy", "sell"):
            levels = depth.get(name)
            if (
                isinstance(levels, (list, tuple))
                and levels
                and isinstance(levels[0], Mapping)
            ):
                fields[name] = {
                    key: _research_scalar(levels[0].get(key))
                    for key in ("price", "quantity")
                }
    return fields


def range_breakout_watch_record(
    *,
    symbol: str,
    context: Mapping[str, Any],
    structural: Mapping[str, Any],
    at: datetime,
) -> dict[str, Any] | None:
    """Return only an observed direction/full-lot book, never an entry setup.

    The producer's signed local breakout remains a reversal veto. No new
    history/cache reads, no override of regime admission or premium proof.
    """
    from nifty_scalper_bot.instruments.active_contracts import (
        canonical_nifty_future_symbol,
        canonical_nifty_option_symbol,
    )

    def number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            result = float(value)
            return result if math.isfinite(result) else None
        except OverflowError:
            return None

    if at.tzinfo is None or at.utcoffset() is None:
        return None
    contract = canonical_nifty_option_symbol(symbol)
    future = canonical_nifty_future_symbol(context.get("active_futures_symbol"))
    breakout = structural.get("local_breakout_evidence")
    proof = context.get("regime_research_proof")
    if not (
        contract
        and future
        and isinstance(breakout, Mapping)
        and isinstance(proof, Mapping)
        and structural.get("source") == "contiguous_session_futures_1m"
        and structural.get("local_range_breakout") is True
        and structural.get("local_range_state") == "BREAKOUT"
    ):
        return None
    side = contract[-2:]
    if not (
        side in {"CE", "PE"}
        and breakout.get("side") == side
        and contract
        == canonical_nifty_option_symbol(
            context.get("selected_ce" if side == "CE" else "selected_pe")
        )
        and proof.get("source") == "atomic_gate_decision"
        and proof.get("raw_regime") == proof.get("stable_regime") == "range"
        and proof.get("raw_symbol") == "NSE:NIFTY"
        and context.get("regime_gate_allowed") is True
        and context.get("regime_transition_pending") is False
        and number(proof.get("volatility_risk_confidence")) == 0.0
    ):
        return None
    try:
        stamp = datetime.fromisoformat(str(structural.get("bar_timestamp")))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            return None
        bar = stamp.timestamp()
    except (ValueError, OverflowError, TypeError, OSError):
        return None
    decided = number(proof.get("gate_decided_at"))
    updated = number(proof.get("raw_updated_at"))
    now = at.timestamp()
    if not (
        bar > 0
        and bar % 60 == 0
        and bar == number(proof.get("raw_completed_bar_timestamp"))
        and updated is not None
        and decided is not None
        and bar + 60 <= updated <= decided <= now
        and 60 <= now - bar < 120
        and 0 <= now - decided <= 2.0
    ):
        return None
    sources = _direction_sources(context)
    confidence = number(context.get("underlying_direction_confidence"))
    age = number(context.get("context_age_seconds"))
    if not (
        context.get("direction_transition") is False
        and context.get("direction_resolution_reason") == "spot_futures_agree"
        and context.get("underlying_direction_bias") == side
        and context.get("underlying_direction_state")
        == ("CONFIRMED_BULL" if side == "CE" else "CONFIRMED_BEAR")
        and context.get("context_fresh") is True
        and confidence is not None
        and 0.8 <= confidence <= 1.0
        and age is not None
        and 0 <= age <= 2.0
        and set(sources) == {"spot_context", "futures_context"}
    ):
        return None
    for role, expected in (("spot_context", "NSE:NIFTY"), ("futures_context", future)):
        source = sources[role]
        tick = number(source.get("last_tick_ts_ms"))
        source_age = number(source.get("age_seconds"))
        if not (
            normalize_symbol(str(source.get("symbol") or "")) == expected
            and source.get("fresh") is True
            and source.get("observation_bias") == side
            and tick is not None
            and 0 <= now - tick / 1000 <= 2.0
            and source_age is not None
            and 0 <= source_age <= 2.0
        ):
            return None
    # Use only the original cached WS observation, not indicator fields
    # overwritten independently by DataHub/runner/candle enrichments.
    quote = context.get("_research_range_quote")
    lot = number(quote.get("lot_size")) if isinstance(quote, Mapping) else None
    if not (
        isinstance(quote, Mapping)
        and canonical_nifty_option_symbol(quote.get("symbol")) == contract
        and quote.get("source") in {"ws", "ws_full", "websocket"}
        and quote.get("source_timestamp_valid") is True
        and quote.get("quote_identity_token_mismatch") is not True
        and quote.get("hard_readiness_eligible") is not False
        and quote.get("tradable_quote") is True
        and quote.get("lot_source") == "instrument_manager"
        and lot is not None
        and lot > 0
        and lot.is_integer()
    ):
        return None
    from nifty_scalper_bot.execution.readiness import (
        quote_timestamp_quality_allows_hard_readiness,
    )

    if not quote_timestamp_quality_allows_hard_readiness(dict(quote)):
        return None
    tick_ms = number(quote.get("timestamp_ms"))
    if tick_ms is None:
        try:
            tick_stamp = datetime.fromisoformat(str(quote.get("timestamp")))
            if tick_stamp.tzinfo is None or tick_stamp.utcoffset() is None:
                return None
            tick_ms = tick_stamp.timestamp() * 1000
        except (ValueError, TypeError, OverflowError, OSError):
            return None
    token = number(quote.get("instrument_token"))
    version = number(quote.get("quote_update_version"))
    buy, sell = quote.get("buy"), quote.get("sell")
    if not (
        0 <= now - tick_ms / 1000 <= 1.5
        and token is not None
        and token > 0
        and token.is_integer()
        and version is not None
        and version > 0
        and version.is_integer()
        and isinstance(buy, Mapping)
        and isinstance(sell, Mapping)
    ):
        return None
    bid, ask = number(quote.get("bid")), number(quote.get("ask"))
    bid_qty, ask_qty = number(buy.get("quantity")), number(sell.get("quantity"))
    if not (
        bid is not None
        and ask is not None
        and 0 < bid < ask
        and bid == number(buy.get("price"))
        and ask == number(sell.get("price"))
        and bid_qty is not None
        and ask_qty is not None
        and min(bid_qty, ask_qty) >= lot
        and (ask - bid) / bid * 100 <= canonical_max_spread_pct()
    ):
        return None
    return {
        "v": 1,
        "decision_at": at.isoformat(),
        "bar_timestamp": stamp.isoformat(),
        "futures_symbol": future,
        "symbol": contract,
        "side": side,
        "scope": "non_executable_watch",
        "status": "direction_full_lot_book_observed_not_entry",
        "risk_approved": False,
        "breakout_evidence": dict(breakout),
        "regime_research_proof": {
            key: _research_scalar(proof.get(key))
            for key in (
                "source",
                "raw_regime",
                "stable_regime",
                "raw_symbol",
                "raw_reason",
                "raw_completed_bar_timestamp",
                "raw_updated_at",
                "stable_updated_at",
                "gate_decided_at",
                "volatility_risk_confidence",
            )
        },
        "direction_sources": sources,
        "direction_confidence": confidence,
        "book": {
            "bid": bid,
            "ask": ask,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "lot_size": int(lot),
            "lot_source": "instrument_manager",
            "quote_update_version": int(version),
            "instrument_token": int(token),
            "timestamp_ms": tick_ms,
            "source": quote["source"],
            "age_seconds": now - tick_ms / 1000,
        },
        # These are observations, not proof of an independently qualified entry.
        "premium_context": {
            key: _research_scalar(context.get(key))
            for key in (
                "close",
                "session_vwap",
                "exchange_vwap",
                "vwap",
                "premium_reclaim",
                "futures_completed_bar_volume_ratio",
            )
        },
    }


def _completed(rows: Any) -> list[Mapping[str, Any]]:
    if not isinstance(rows, (tuple, list)):
        return []
    return [
        row
        for row in rows
        if isinstance(row, Mapping)
        and row.get("is_complete") is not False
        and row.get("is_provisional") is not True
        and _minute_key(row.get("timestamp") or row.get("start"))
    ]


def observe_completed_selected_pair(
    owner: Any, bar: Mapping[str, Any], mdm: Any
) -> list[dict[str, Any]]:
    """Audit both selected options on canonical bar completion, not strategy votes.

    Both contracts must have finalized the triggering minute. The normal
    parity sampler owns the once-per-minute latch; nothing here mutates
    the execution path or forces any additional market-data request.
    """
    hub = getattr(owner, "_data_hub", None)
    selector = getattr(hub, "get_selected_option_symbols", None)
    latest = getattr(mdm, "get_latest_closed_bar", None)
    if not callable(selector) or not callable(latest):
        return []
    try:
        selected = tuple(
            dict.fromkeys(
                normalize_symbol(str(value))
                for value in selector()
                if value and normalize_symbol(str(value)).endswith(("CE", "PE"))
            )
        )
        observed_symbol = normalize_symbol(str(bar.get("symbol") or ""))
        if len(selected) != 2 or observed_symbol not in selected:
            return []
        minute = _minute_key(bar.get("timestamp") or bar.get("start"))
        if minute is None:
            return []
        for option in selected:
            row = latest(option)
            if not isinstance(row, Mapping):
                return []
            if _minute_key(row.get("timestamp") or row.get("start")) != minute:
                return []
    except (AttributeError, TypeError, ValueError):
        return []
    return sample_selected_option_parity(owner)


def sample_selected_option_parity(
    owner: Any, *, at: datetime | None = None
) -> list[dict[str, Any]]:
    """Compare BOTH selected contracts on actual matching completed UTC minutes.

    Called after a strategy invocation. The one-sample-per-UTC-minute latch is
    independent of whether VWAP produced a vote or a zero-volume rejection.
    """
    hub = getattr(owner, "_data_hub", None)
    engine = getattr(owner, "_indicator_engine", None)
    selector = getattr(hub, "get_selected_option_symbols", None)
    history = getattr(engine, "get_history", None)
    canonical = getattr(hub, "get_ohlc_bars", None)
    if not callable(selector) or not callable(history) or not callable(canonical):
        return []
    try:
        selected = selector()
        options = tuple(
            dict.fromkeys(
                normalize_symbol(str(symbol))
                for symbol in selected
                if symbol and normalize_symbol(str(symbol)).endswith(("CE", "PE"))
            )
        )
    except (TypeError, ValueError, AttributeError):
        return []
    if not options:
        return []

    now = at or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return []
    minute = now.astimezone(timezone.utc).replace(second=0, microsecond=0).isoformat()
    key = (minute, options)
    lock = getattr(owner, "_signal_observability_lock", None)
    if lock is None:
        return []
    with lock:
        if getattr(owner, "_research_parity_sample_key", None) == key:
            return []
        owner._research_parity_sample_key = key

    results: list[dict[str, Any]] = []
    for symbol in options:
        try:
            indicator_rows = _completed(history(symbol, count=5, field="bars"))
            canonical_rows = _completed(canonical(symbol, limit=5))
            # The two completed-bar consumers advance on independent clocks:
            # the indicator may receive a bar before CandleEngine's flush grace
            # closes it. Compare the NEWEST COMMON UTC minute, not two tails
            # that happen to be read on opposite sides of that boundary.
            indicator_latest = indicator_rows[-1] if indicator_rows else None
            canonical_latest = canonical_rows[-1] if canonical_rows else None
            indicator_latest_minute = (
                _minute_key(
                    indicator_latest.get("timestamp") or indicator_latest.get("start")
                )
                if indicator_latest is not None
                else None
            )
            canonical_latest_minute = (
                _minute_key(
                    canonical_latest.get("timestamp") or canonical_latest.get("start")
                )
                if canonical_latest is not None
                else None
            )
            canonical_by_minute = {
                _minute_key(row.get("timestamp") or row.get("start")): row
                for row in canonical_rows
            }
            common_indicator = next(
                (
                    row
                    for row in reversed(indicator_rows)
                    if _minute_key(row.get("timestamp") or row.get("start"))
                    in canonical_by_minute
                ),
                None,
            )
            indicator = common_indicator or indicator_latest
            compared_minute = (
                _minute_key(indicator.get("timestamp") or indicator.get("start"))
                if indicator is not None
                else None
            )
            reference = (
                canonical_by_minute[compared_minute]
                if common_indicator is not None
                else canonical_latest
            )
            evidence = describe_option_volume_evidence(
                {"volume": indicator.get("volume") if indicator else None},
                latest_bar=indicator,
                indicator_completed_bar=indicator,
                canonical_completed_bar=reference,
            )
            status = evidence["completed_bar_parity"]
            if (
                status == "same_minute_volume_match"
                and (evidence["indicator_completed_volume"] or 0) <= 0
            ):
                status = "zero_volume_match_unverified"
            record = {
                "v": 1,
                "symbol": symbol,
                "checked_at": now.isoformat(),
                "status": status,
                "indicator_minute": evidence["indicator_completed_ts"],
                "canonical_minute": evidence["canonical_completed_ts"],
                "indicator_volume": evidence["indicator_completed_volume"],
                "canonical_volume": evidence["canonical_completed_volume"],
                "indicator_bars": len(indicator_rows),
                "canonical_bars": len(canonical_rows),
                "latest_indicator_minute": indicator_latest_minute,
                "latest_canonical_minute": canonical_latest_minute,
                "latest_sources_aligned": (
                    indicator_latest_minute == canonical_latest_minute
                    and indicator_latest_minute is not None
                ),
                "compared_common_minute": (
                    compared_minute if common_indicator is not None else None
                ),
                "comparison_used_older_common_minute": (
                    common_indicator is not None
                    and (
                        compared_minute != indicator_latest_minute
                        or compared_minute != canonical_latest_minute
                    )
                ),
                "volume_difference": (
                    evidence["indicator_completed_volume"]
                    - evidence["canonical_completed_volume"]
                    if evidence["indicator_completed_volume"] is not None
                    and evidence["canonical_completed_volume"] is not None
                    and evidence["indicator_completed_ts"]
                    == evidence["canonical_completed_ts"]
                    else None
                ),
            }
        except Exception as exc:  # noqa: BLE001 - diagnostics cannot affect entry
            record = {
                "v": 1,
                "symbol": symbol,
                "checked_at": now.isoformat(),
                "status": "parity_observation_error",
                "error_type": type(exc).__name__,
            }
        LOGGER.info(
            "OPTION_COMPLETED_VOLUME_PARITY %s",
            json.dumps(record, separators=(",", ":"), allow_nan=False),
            extra={"event": "OPTION_COMPLETED_VOLUME_PARITY", "symbol": symbol},
        )
        results.append(record)
    return results


def _vwap_rebreak_evidence(
    owner: Any,
    symbol: str,
    bar_time: Any,
    now: datetime,
    *,
    require_local_contiguous: bool = False,
) -> dict[str, Any]:
    """Sample the same bounded completed-history window used by VWAPPro."""
    from nifty_scalper_bot.data.normalizers import is_observed_completed_row

    def exact_minute(value: Any) -> datetime | None:
        try:
            stamp = (
                value
                if isinstance(value, datetime)
                else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            )
            if (
                stamp.tzinfo is None
                or stamp.utcoffset() is None
                or stamp.second
                or stamp.microsecond
            ):
                return None
            return stamp.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None

    anchor = exact_minute(bar_time)
    if anchor is None or now - anchor < timedelta(minutes=1):
        return {"status": "signal_bar_unavailable"}
    engine = getattr(owner, "_indicator_engine", None)
    history = getattr(engine, "get_history", None)
    if not callable(history):
        return {"status": "history_unavailable"}
    try:
        rows = history(symbol, count=21, field="bars")
        if not isinstance(rows, (list, tuple)) or len(rows) < 2:
            return {"status": "history_short"}
        observed = []
        last_ts = None
        for row in rows[-21:]:
            if (
                not isinstance(row, Mapping)
                or row.get("is_complete") is not True
                or not is_observed_completed_row(row)
            ):
                return {"status": "history_unconfirmed"}
            ts = exact_minute(row.get("timestamp"))
            if ts is None or ts > anchor or (last_ts is not None and ts <= last_ts):
                return {"status": "history_timestamp_invalid"}
            last_ts = ts
            values = [
                float(row[key]) for key in ("open", "high", "low", "close", "volume")
            ]
            opening, high, low, close, volume = values
            if (
                not all(math.isfinite(value) for value in values)
                or not 0 < low <= min(opening, close) <= max(opening, close) <= high
                or volume < 0
            ):
                return {"status": "history_values_invalid"}
            if ts.date() == anchor.date() and anchor - ts <= timedelta(minutes=30):
                observed.append((ts, values))
        if len(observed) < 2 or observed[-1][0] != anchor:
            return {"status": "signal_bar_unavailable"}
        prior_ts, prior = observed[-2]
        _, current = observed[-1]
        if anchor - prior_ts != timedelta(minutes=1):
            return {"status": "prior_bar_not_adjacent"}
        if require_local_contiguous:
            # A quiet or missing recent minute cannot be replaced by an older
            # traded observation when qualifying the early local watch.
            recent = observed[-6:]
            if (
                len(recent) < 6
                or any(values[4] <= 0 for _, values in recent)
                or any(
                    right[0] - left[0] != timedelta(minutes=1)
                    for left, right in zip(recent, recent[1:])
                )
            ):
                return {"status": "local_history_not_contiguous_traded"}
            first = len(observed) - 6
            while first > 0 and (
                observed[first][0] - observed[first - 1][0] == timedelta(minutes=1)
                and observed[first - 1][1][4] > 0
            ):
                first -= 1
            observed = observed[first:]
        volumes = [values[4] for _, values in observed[:-1] if values[4] > 0]
        evidence: dict[str, Any] = {
            "status": "observed",
            "prior_ts": prior_ts.isoformat(),
            "prior_ohlcv": prior,
            "signal_ohlcv": current,
            "baseline_count": len(volumes),
        }
        if len(volumes) >= 5:
            mean = sum(volumes) / len(volumes)
            if math.isfinite(mean) and mean > 0:
                ratio = current[4] / mean
                if math.isfinite(ratio):
                    evidence["completed_rvol"] = ratio
        at_vwap = getattr(engine, "get_session_vwap_at", None)
        if callable(at_vwap) and not require_local_contiguous:
            prior_vwap = _research_scalar(at_vwap(symbol, prior_ts))
            if (
                isinstance(prior_vwap, (int, float))
                and not isinstance(prior_vwap, bool)
                and prior_vwap > 0
            ):
                evidence["prior_session_vwap"] = prior_vwap
        return evidence
    except Exception:  # noqa: BLE001 - passive diagnostic must not interrupt a vote
        return {"status": "history_unavailable"}


def record_early_trend_setup_watch(
    owner: Any,
    *,
    symbol: str,
    context: Mapping[str, Any],
    gate_reasons: tuple[str, ...],
    at: datetime,
) -> dict[str, Any] | None:
    """Evaluate a real-time, non-executable local pullback during TREND confirmation.

    The canonical admission decision is untouched. A qualified watch has not
    passed the final risk, intrabar shock, affordability or broker checks.
    """
    proof = context.get("regime_research_proof")
    if not isinstance(proof, Mapping) or proof.get("source") != "atomic_gate_decision":
        return None
    reasons = {r for r in gate_reasons if not r.startswith("ctx_")}
    early_trend = (
        proof.get("raw_regime") == "trend"
        and proof.get("stable_regime") in {"range", "unknown"}
        and context.get("regime_transition_pending") is True
        and (
            context.get("regime_gate_allowed") is False
            and reasons == {"regime_transition_unconfirmed"}
            or context.get("regime_gate_allowed") is True
            and reasons
            == {
                "regime_guarded_vwap_retest_only",
                "regime_guarded_pending_trend_retest",
            }
        )
    )
    efficiency_only = (
        proof.get("raw_regime") == "unknown"
        and proof.get("stable_regime") in {"range", "unknown", "trend"}
        and context.get("watch_unknown_status") == "futures_efficiency_only"
    )
    denied_unknown = context.get("regime_gate_allowed") is False and reasons in (
        {"regime_unknown"},
        {"regime_unknown", "confidence_below_floor"},
    )
    provisional_ambiguity = (
        efficiency_only
        and context.get("watch_unknown_confirmed") is False
        and denied_unknown
    )
    eligible_ambiguity = (
        efficiency_only
        and context.get("watch_unknown_confirmed") is True
        and (
            denied_unknown
            or context.get("regime_gate_allowed") is True
            and reasons == {"regime_guarded_vwap_retest_only"}
        )
    )
    structural_ambiguity = structural_ambiguity_watch_eligible(context, gate_reasons)
    if not (
        early_trend
        or eligible_ambiguity
        or provisional_ambiguity
        or structural_ambiguity
    ):
        return None

    def number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            result = float(value)
        except OverflowError:
            return None
        return result if math.isfinite(result) else None

    if at.tzinfo is None or at.utcoffset() is None:
        return None
    bar = number(proof.get("raw_completed_bar_timestamp"))
    decided = number(proof.get("gate_decided_at"))
    updated = number(proof.get("raw_updated_at"))
    if (
        bar is None
        or bar <= 0
        or bar % 60 != 0
        or decided is None
        or updated is None
        or not bar + 60 <= updated <= decided <= at.timestamp()
        or not 60 <= at.timestamp() - bar < 120
        or at.timestamp() - decided > 2.0
    ):
        return None
    contract = normalize_symbol(symbol)
    side = contract[-2:]
    if side not in {"CE", "PE"} or contract != normalize_symbol(
        str(context.get("selected_ce" if side == "CE" else "selected_pe") or "")
    ):
        return None
    minute = at.astimezone(timezone.utc).replace(second=0, microsecond=0).isoformat()
    lock = getattr(owner, "_signal_observability_lock", None)
    if lock is None:
        return None
    with lock:
        if getattr(owner, "_research_rejections_minute", None) != minute:
            owner._research_rejections_minute = minute
            owner._research_rejections_seen = set()
        # Keep the unconfirmed cohort distinct, so it cannot consume an
        # observation of the existing confirmed or pending-TREND route.
        watch_key = (
            "EarlyTrendSetupWatchStructuralAmbiguity"
            if structural_ambiguity
            else (
                "EarlyTrendSetupWatchProvisional"
                if provisional_ambiguity
                else "EarlyTrendSetupWatch"
            )
        )
        identity = (watch_key, contract)
        qualified_identity = (f"{watch_key}Qualified", contract)
        # The first observation may precede a synchronized context or quote.
        # Retry at most once per five-second bucket, not each incoming tick;
        # publish only the first observation and a later qualified recovery.
        attempt = (f"{watch_key}Attempt:{at.second // 5}", contract)
        seen = owner._research_rejections_seen
        if qualified_identity in seen or attempt in seen:
            return None
        first_observation = identity not in seen
        seen.add(identity)
        seen.add(attempt)

    book = {}
    candidate = {}
    risk = number(proof.get("volatility_risk_confidence"))
    confidence = number(context.get("watch_direction_confidence"))
    context_age = number(context.get("watch_direction_age_seconds"))
    raw_side = (
        context.get("watch_unknown_side")
        if eligible_ambiguity or provisional_ambiguity
        else proof.get("futures_structure_side")
    )
    local_age = number(context.get("watch_local_direction_age_seconds"))
    sources = _direction_sources(context)
    local_source_evidence = set(sources) == {"spot_context", "futures_context"} and all(
        source.get("fresh") is True
        and isinstance(source.get("symbol"), str)
        and bool(source["symbol"])
        and (tick := number(source.get("last_tick_ts_ms"))) is not None
        and 0 <= at.timestamp() - tick / 1000 <= 2.0
        and (source_age := number(source.get("age_seconds"))) is not None
        and 0 <= source_age <= 2.0
        for source in sources.values()
    )
    canonical_direction = (
        context.get("watch_direction_reason") == "spot_futures_agree"
        and context.get("watch_direction") == side
        and confidence is not None
        and 0.80 <= confidence <= 1.0
        and context_age is not None
        and 0 <= context_age <= 2.0
    )
    local_horizon_direction = (
        local_source_evidence
        and context.get("watch_direction_reason") == "single_fresh_underlying_source"
        and context.get("watch_direction") == side
        and context.get("watch_local_direction") == side
        and confidence is not None
        and 0.80 <= confidence <= 1.0
        and local_age is not None
        and 0 <= local_age <= 2.0
    )
    if risk != 0.0:
        status = "completed_hazard_unavailable_or_nonzero"
    elif (
        not (canonical_direction or local_horizon_direction)
        or ((eligible_ambiguity or provisional_ambiguity) and raw_side != side)
        or raw_side not in (None, side)
    ):
        status = "independent_direction_unconfirmed"
    else:
        anchor = datetime.fromtimestamp(bar, tz=timezone.utc)
        evidence = _vwap_rebreak_evidence(
            owner, contract, anchor, at, require_local_contiguous=True
        )
        prior = evidence.get("prior_ohlcv")
        signal = evidence.get("signal_ohlcv")
        ratio = number(evidence.get("completed_rvol"))
        if evidence.get("status") != "observed" or not prior or not signal:
            status = "own_completed_premium_unavailable"
        else:
            po, ph, pl, pc, pv = prior
            so, sh, sl, sc, sv = signal
            # A local pullback and confirmed rebreak, not a session-VWAP entry
            # or momentum-only impulse. Reuse the existing close-location and
            # completed RVOL conventions; do not optimise them here.
            if not (
                pv > 0
                and sv > 0
                and pc < po
                and pl <= sl <= pc
                and sc > max(so, ph)
                and sh > sl
                and (sc - sl) / (sh - sl) >= 0.70
            ):
                status = "local_pullback_rebreak_unconfirmed"
            elif ratio is None or ratio < 1.0:
                status = "completed_option_participation_unconfirmed"
            else:
                bid = number(context.get("bid"))
                ask = number(context.get("ask"))
                age = number(context.get("data_age_seconds"))
                bid_qty = number(context.get("bid_qty"))
                ask_qty = number(context.get("ask_qty"))
                lot = number(context.get("lot_size"))
                if (
                    context.get("quote_source") != "runner_context"
                    or context.get("tradable_quote") is not True
                    or context.get("quote_depth_valid") is not True
                    or bid is None
                    or ask is None
                    or not 0 < bid < ask
                    or age is None
                    or not 0 <= age <= 1.5
                    or lot is None
                    or lot <= 0
                    or not lot.is_integer()
                    or bid_qty is None
                    or ask_qty is None
                    or min(bid_qty, ask_qty) < lot
                    or (ask - bid) / bid * 100 > canonical_max_spread_pct()
                ):
                    status = "full_lot_executable_book_unconfirmed"
                else:
                    book = {"bid": bid, "ask": ask, "lot_size": lot}
                    if not ph < bid < ask <= sh:
                        status = "local_breakout_lost_or_ask_chasing"
                    else:
                        status = (
                            "qualified_local_horizon_entry_watch"
                            if local_horizon_direction
                            else "qualified_local_entry_watch"
                        )
                        candidate = {
                            "local_breakout": ph,
                            "local_invalidation": pl,
                            "completed_signal_high": sh,
                            "completed_rvol": ratio,
                            "gross_distance_to_invalidation": ask - pl,
                        }

    qualified = status in {
        "qualified_local_entry_watch",
        "qualified_local_horizon_entry_watch",
    }
    with lock:
        if getattr(owner, "_research_rejections_minute", None) != minute:
            return None
        seen = owner._research_rejections_seen
        if qualified_identity in seen:
            return None
        if qualified:
            seen.add(qualified_identity)
        elif not first_observation:
            return None
    record = {
        "v": 1,
        "decision_at": at.isoformat(),
        "symbol": contract,
        "bar_timestamp": bar,
        "status": status,
        "scope": "non_executable_watch",
        "observation_stage": "initial" if first_observation else "qualified_recovery",
        "direction_evidence_kind": (
            "local_horizon_conflict"
            if local_horizon_direction
            else "canonical_agreement" if canonical_direction else "unconfirmed"
        ),
        "watch_kind": (
            "structural_ambiguity_unknown"
            if structural_ambiguity
            else (
                "unconfirmed_efficiency_only_unknown"
                if provisional_ambiguity
                else (
                    "efficiency_only_unknown"
                    if eligible_ambiguity
                    else "pending_raw_trend"
                )
            )
        ),
        "risk_approved": False,
        "scoped_strategy_evaluation_allowed": context.get("regime_gate_allowed")
        is True,
        "regime_research_proof": _project_regime_proof(proof),
        "book": book,
        "candidate": candidate,
        "direction_resolution": {
            key: _research_scalar(context.get(key))
            for key in (
                "watch_direction_reason",
                "watch_direction",
                "watch_direction_confidence",
                "watch_direction_age_seconds",
                "watch_local_direction",
                "watch_local_direction_age_seconds",
            )
        },
    }
    if sources:
        record["direction_sources"] = sources
    LOGGER.info(
        "EARLY_TREND_SETUP_WATCH %s",
        json.dumps(record, separators=(",", ":"), allow_nan=False),
        extra={"event": "EARLY_TREND_SETUP_WATCH", "symbol": contract},
    )
    return record


def record_strategy_rejection_sample(
    owner: Any,
    *,
    strategy: str,
    symbol: str,
    reason: str,
    indicators: Mapping[str, Any],
    at: datetime | None = None,
) -> dict[str, Any] | None:
    """Log the first no-vote per strategy, exact contract and UTC minute.

    An absent structural setup ID is NEVER replaced by a fake setup ID. These
    are minute-sampled evaluations, not independent SMC/VWAP/ORB setups.
    """
    if strategy not in REJECTION_STRATEGIES:
        return None
    contract = normalize_symbol(str(symbol))
    if not contract.startswith("NFO:") or not contract.endswith(("CE", "PE")):
        return None
    now = at or datetime.now(timezone.utc)
    if now.tzinfo is None:
        return None
    minute = now.astimezone(timezone.utc).replace(second=0, microsecond=0).isoformat()
    lock = getattr(owner, "_signal_observability_lock", None)
    if lock is None:
        return None
    with lock:
        if getattr(owner, "_research_rejections_minute", None) != minute:
            owner._research_rejections_minute = minute
            owner._research_rejections_seen = set()
        seen = owner._research_rejections_seen
        identity = (strategy, contract)
        if identity in seen:
            return None
        seen.add(identity)

    bar_time = indicators.get("latest_bar_ts") or indicators.get("bar_ts")
    record = {
        "v": 1,
        "sampling": "first_no_vote_per_contract_strategy_utc_minute",
        "decision_at": now.isoformat(),
        "evaluation_minute": minute,
        "strategy": strategy,
        "symbol": contract,
        "side": contract[-2:],
        "reason": str(reason or "none")[:100],
        "context": {
            key: scalar
            for key in _REJECTION_CONTEXT_KEYS
            if key in indicators
            if (scalar := _research_scalar(indicators[key])) is not None
        },
        "bar_ts": (
            bar_time.isoformat()
            if isinstance(bar_time, datetime)
            else str(bar_time)[:45] if bar_time else None
        ),
    }
    sources = _direction_sources(indicators)
    if sources:
        record["direction_sources"] = sources
    proof = _project_regime_proof(indicators.get("regime_research_proof"))
    if proof:
        record["regime_research_proof"] = proof
    if strategy == "TrendCompressionBreakout":
        failure = indicators.get("_tcb_structure_failure")
        if isinstance(failure, Mapping) and isinstance(failure.get("predicate"), str):
            record["tcb_structure_failure"] = {
                "predicate": failure["predicate"][:100],
                "observed": _research_scalar(failure.get("observed")),
                "limit": _research_scalar(failure.get("limit")),
            }
    stage_results = indicators.get("_research_stage_results")
    if isinstance(stage_results, Mapping):
        record["stages"] = {
            key: value
            for key in (
                "regime_route",
                "direction_route",
                "native_strategy_vote",
                "risk",
                "execution",
            )
            if isinstance(value := stage_results.get(key), str)
            and value
            in {"passed", "failed", "not_evaluated", "not_applicable", "no_vote"}
        }
    if (
        strategy == "VWAPPro"
        and reason in {"distance_outside_band", "futures_slope_not_aligned"}
        and indicators.get("regime") == "trend"
        and indicators.get("regime_gate_allowed") is True
        and indicators.get("context_fresh") is True
        and indicators.get("underlying_direction_bias") == contract[-2:]
    ):
        record["vwap_rebreak_evidence"] = _vwap_rebreak_evidence(
            owner, contract, bar_time, now
        )
    LOGGER.info(
        "RESEARCH_STRATEGY_REJECTION %s",
        json.dumps(record, separators=(",", ":"), allow_nan=False),
        extra={"event": "RESEARCH_STRATEGY_REJECTION", "symbol": contract},
    )
    return record
