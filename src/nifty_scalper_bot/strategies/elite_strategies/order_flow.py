"""NIFTY OrderFlow strategy: compute context-only depth and temporal OFI evidence.

Responsibility: derive same-contract microstructure confirmation and conflict
metadata from prepared quotes, while the canonical underlying direction and
broker-safe entry/risk checks retain authority. Anchor reversal holdoff to
distinct adverse book observations; retain SHADOW research evidence. Isolated
no-broker/no-network replay uses the live context policy on its recorded clock.
A replay-only ablation can release holdoff after a fresh post-adverse OFI window.
Observability: _should_log_context_evidence emits one per-symbol evidence
snapshot every five minutes, or a material state change at most once per
minute. Numeric tick, OFI and depth churn do not cause additional INFO logs.
Expose elapsed monotonic holdoff time beside its effective configured duration.
Safety: a verified adverse three-second OFI window vetoes confirmation even
when one-second OFI is unavailable or positive. Incomplete windows remain
unverified; distinct-book depth persistence cannot bridge invalid evidence.
Use canonical executable spread and renew depth proof only on distinct fresh
books, without periodically expiring uninterrupted confirmed support.
Logging cadence does not change context votes or signal metadata.
"""

from __future__ import annotations

import os
import time
import zlib
from math import isfinite
from typing import Any, Mapping

from nifty_scalper_bot.core.orderflow_shadow_bus import publish_orderflow_research
from nifty_scalper_bot.execution.quote_readiness import evaluate_execution_quote
from nifty_scalper_bot.strategies.elite_strategies.base_elite import (
    EliteSignal,
    EliteStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    OrderFlowStrategyConfig,
)
from nifty_scalper_bot.strategies.entry_evidence import resolve_signal_domain
from nifty_scalper_bot.strategies.runtime_context_contract import (
    resolve_context_age_seconds,
)
from nifty_scalper_bot.utils.logging import get_logger

LOGGER = get_logger(__name__)


def safe_float_env(name: str, default: float) -> float:
    from nifty_scalper_bot.config.env_utils import parse_float_env

    return parse_float_env(os.getenv(name), default)


def _depth_supports_side(
    depth_imbalance: float,
    *,
    side: str,
    option_premium_domain: bool,
    threshold: float,
) -> bool:
    """Return whether signed book pressure supports the candidate side.

    For an option premium book, both CE and PE are long-premium candidates, so
    positive bid-side pressure supports the option while negative pressure is
    adverse. For an underlying-domain book, CE/PE retain directional sign.
    """
    threshold = max(0.0, float(threshold))
    if option_premium_domain:
        return depth_imbalance >= threshold
    return bool(
        (side == "CE" and depth_imbalance >= threshold)
        or (side == "PE" and depth_imbalance <= -threshold)
    )


def _normalised_depth_thresholds(
    config: OrderFlowStrategyConfig,
) -> tuple[float, float]:
    """Return canonical support/strong-support thresholds from strategy config."""
    support = max(0.05, min(0.50, float(config.large_order_threshold_pct) / 100.0))
    ratio = max(1.0, float(config.imbalance_ratio_min))
    ratio_threshold = (ratio - 1.0) / (ratio + 1.0) if ratio > 1.0 else 0.0
    strong = max(support, min(0.85, ratio_threshold))
    return support, strong


def _depth_conflicts_side(
    depth_imbalance: float,
    *,
    side: str,
    option_premium_domain: bool,
    threshold: float,
) -> bool:
    """Return whether signed book pressure is materially adverse to the side."""
    threshold = max(0.0, float(threshold))
    if option_premium_domain:
        return depth_imbalance <= -threshold
    return bool(
        (side == "CE" and depth_imbalance <= -threshold)
        or (side == "PE" and depth_imbalance >= threshold)
    )


def _safe_float_value(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _stable_quote_version(value: Any) -> int:
    try:
        numeric = int(float(value))
    except (TypeError, ValueError):
        numeric = 0
    if numeric > 0:
        return numeric
    return int(zlib.crc32(str(value).encode("utf-8")) & 0x7FFFFFFF) or 1


def _stamp_quote_update_identity(
    metadata: dict[str, Any], indicators: Mapping[str, Any]
) -> None:
    """Preserve a real quote version or stable microstructure fingerprint."""
    for source in (metadata, indicators):
        for key in (
            "quote_update_version",
            "update_version",
            "tick_version",
            "last_tick_ts_ms",
            "timestamp_ms",
            "last_tick_timestamp",
        ):
            value = source.get(key)
            if value not in (None, "", 0, 0.0):
                metadata["quote_update_version"] = _stable_quote_version(value)
                metadata.setdefault("quote_update_version_source", key)
                return

    bid = _safe_float_value(metadata.get("bid") or indicators.get("bid"))
    ask = _safe_float_value(metadata.get("ask") or indicators.get("ask"))
    imbalance = _safe_float_value(
        metadata.get("depth_imbalance") or indicators.get("depth_imbalance")
    )
    tick_direction = str(
        metadata.get("tick_direction") or indicators.get("tick_direction") or ""
    ).upper()
    if bid is None and ask is None and imbalance is None and not tick_direction:
        return
    raw = (
        f"{bid if bid is not None else 'na'}:"
        f"{ask if ask is not None else 'na'}:"
        f"{imbalance if imbalance is not None else 'na'}:{tick_direction or 'na'}"
    )
    metadata["quote_update_version"] = _stable_quote_version(raw)
    metadata["quote_update_version_source"] = "microstructure_fingerprint"


class OrderFlowStrategy(EliteStrategy):
    """Order-flow vote using spread, depth imbalance and tick direction."""

    MIN_BARS_REQUIRED = 5

    def __init__(self, config: OrderFlowStrategyConfig, indicator_engine: Any) -> None:
        """Args: config, indicator_engine. Returns: None. Raises: Exception."""
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        # Only one owner tracks whether a live tick-only confirmation persists.
        # Temporal OFI already measures persistence upstream.
        self._last_live_depth_support: dict[str, tuple[int, float, float, bool]] = {}
        self._last_live_adverse_ofi: dict[str, tuple[object | None, float]] = {}
        # Observability only; never reused as signal or execution evidence.
        self._context_log_state: dict[str, tuple[tuple[Any, ...], float]] = {}

    def get_required_indicators(self) -> set[str]:
        """Args: none. Returns: indicator keys. Raises: Exception."""
        return {
            "bid",
            "ask",
            "depth",
            "tick_direction",
            "buy_qty",
            "sell_qty",
            "direction_bias",
            "spread_pct",
            "atr",
        }

    def _should_log_context_evidence(
        self, symbol: str, metadata: Mapping[str, Any]
    ) -> bool:
        """Limit routine evidence to 5 min; material changes to 1 min.

        Ignore rapidly changing numeric depth/OFI measurements. The signal
        metadata and live strategy decisions remain completely unthrottled.
        """
        state = (
            metadata.get("direction_bias"),
            metadata.get("context_quality_eligible"),
            metadata.get("effective_context_alignment"),
            metadata.get("effective_context_conflict"),
            metadata.get("context_alignment_block_reason"),
        )
        now = time.monotonic()
        previous = self._context_log_state.get(symbol)
        if previous is not None:
            prior_state, emitted_at = previous
            interval = 60.0 if state != prior_state else 300.0
            if now - emitted_at < interval:
                return False
        self._context_log_state[symbol] = (state, now)
        return True

    def _evaluate_signal(
        self,
        symbol: str,
        indicators: dict[str, Any],
        current_price: float,
        position: Any | None = None,
    ) -> EliteSignal | None:
        """Return fresh microstructure context; OrderFlow never owns entries."""
        del position
        try:
            self._no_vote("stale_or_invalid_data")
            if current_price <= 0 or bool(indicators.get("stale_data_used")):
                self._last_live_depth_support.pop(symbol, None)
                return None

            bid = float(indicators.get("bid") or 0.0)
            ask = float(indicators.get("ask") or 0.0)
            if bid <= 0.0 or ask <= bid:
                self._last_live_depth_support.pop(symbol, None)
                self._no_vote("missing_bid_ask")
                return None
            spread_pct = ((ask - bid) / ((ask + bid) / 2.0)) * 100.0

            depth = indicators.get("depth") or {}
            bids = depth.get("buy", []) if isinstance(depth, dict) else []
            asks = depth.get("sell", []) if isinstance(depth, dict) else []
            depth_available = bool(bids and asks)
            total_bid = (
                sum(float(level.get("quantity", 0.0)) for level in bids[:5])
                if depth_available
                else 0.0
            )
            total_ask = (
                sum(float(level.get("quantity", 0.0)) for level in asks[:5])
                if depth_available
                else 0.0
            )
            if total_bid + total_ask <= 0.0:
                self._last_live_depth_support.pop(symbol, None)
                self._no_vote("missing_depth")
                return None

            execution_mode = (
                str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
            )
            # Reproduce the context policy without granting broker authority.
            # LIVE_SIMULATION alone cannot opt another caller into replay.
            is_live = execution_mode == "LIVE" or (
                execution_mode == "LIVE_SIMULATION"
                and os.getenv("REPLAY_ISOLATED_PROCESS") == "true"
                and os.getenv("BROKER_SIMULATION") == "true"
                and all(
                    os.getenv(key) == "false"
                    for key in (
                        "ALLOW_NETWORK",
                        "ALLOW_REAL_BROKER",
                        "ENABLE_LIVE",
                        "ENABLE_LIVE_TRADING",
                        "ORDERS__ENABLE_LIVE",
                    )
                )
            )
            max_spread_pct = safe_float_env(
                "ORDERFLOW_CONTEXT_MAX_SPREAD_PCT",
                0.75 if is_live else 12.0,
            )
            max_tick_age_ms = safe_float_env("LIVE_MAX_TICK_AGE_MS", 2500.0)
            quote_payload = dict(indicators)
            quote_payload.update(
                {
                    "bid": bid,
                    "ask": ask,
                    "depth": depth,
                    "depth_available": depth_available,
                    "spread_pct": spread_pct,
                }
            )
            quote_readiness = evaluate_execution_quote(
                symbol,
                quote_payload,
                live_mode=is_live,
                max_tick_age_ms=max_tick_age_ms,
                max_spread_pct=max_spread_pct,
                require_depth=True,
            )
            if quote_readiness.spread_pct is not None:
                spread_pct = quote_readiness.spread_pct
            # OrderFlow is context-only. Preserve observable evidence even when
            # execution quote readiness fails; the producer-owned
            # context_quality_eligible flag below prevents unusable context from
            # confirming an entry.
            contract_side, option_premium_domain, _ = resolve_signal_domain(
                symbol, indicators
            )
            direction = str(
                indicators.get("underlying_direction_bias")
                or indicators.get("direction_bias")
                or ""
            ).upper()
            if option_premium_domain and contract_side not in {"CE", "PE"}:
                self._no_vote("unknown_contract_side")
                return None

            depth_imbalance = (total_bid - total_ask) / max(total_bid + total_ask, 1.0)
            side = (
                contract_side
                if option_premium_domain
                else ("CE" if depth_imbalance > 0 else "PE")
            )
            support_threshold, strong_support_threshold = _normalised_depth_thresholds(
                self._cfg
            )
            depth_supports_side = _depth_supports_side(
                depth_imbalance,
                side=side,
                option_premium_domain=option_premium_domain,
                threshold=support_threshold,
            )
            strong_depth_supports_side = _depth_supports_side(
                depth_imbalance,
                side=side,
                option_premium_domain=option_premium_domain,
                threshold=strong_support_threshold,
            )
            depth_conflicts_side = _depth_conflicts_side(
                depth_imbalance,
                side=side,
                option_premium_domain=option_premium_domain,
                threshold=support_threshold,
            )
            strong_depth_conflicts_side = _depth_conflicts_side(
                depth_imbalance,
                side=side,
                option_premium_domain=option_premium_domain,
                threshold=strong_support_threshold,
            )

            tick_direction = str(indicators.get("tick_direction") or "").upper()
            tick_supports_side = (
                tick_direction in {"UP", "BUY"}
                if option_premium_domain
                else (
                    (side == "CE" and tick_direction in {"UP", "BUY"})
                    or (side == "PE" and tick_direction in {"DOWN", "SELL"})
                )
            )
            ofi_ready = bool(indicators.get("ofi_ready"))
            ofi_value = _safe_float_value(indicators.get("ofi_1s_normalized"))
            ofi_3s_value = _safe_float_value(indicators.get("ofi_3s_normalized"))
            ofi_3s_span = max(
                0.0, _safe_float_value(indicators.get("ofi_3s_span_seconds")) or 0.0
            )
            try:
                ofi_3s_updates = max(0, int(indicators.get("ofi_update_count_3s") or 0))
            except (TypeError, ValueError, OverflowError):
                ofi_3s_updates = 0
            try:
                ofi_updates = max(0, int(indicators.get("ofi_update_count_1s") or 0))
            except (TypeError, ValueError, OverflowError):
                ofi_updates = 0
            ofi_unavailable_reason = (
                None
                if ofi_ready
                else (
                    "insufficient_book_updates"
                    if ofi_updates < 2
                    else "upstream_temporal_evidence_unready"
                )
            )
            ofi_threshold = max(
                0.01, safe_float_env("ORDERFLOW_OFI_NORMALIZED_MIN", 0.10)
            )
            ofi_directional = bool(
                ofi_ready and ofi_value is not None and abs(ofi_value) >= ofi_threshold
            )
            ofi_supports_side = bool(
                ofi_directional
                and _depth_supports_side(
                    float(ofi_value or 0.0),
                    side=side,
                    option_premium_domain=option_premium_domain,
                    threshold=ofi_threshold,
                )
            )
            # Validate the longer window independently of one-second readiness.
            # A complete adverse window must never become neutral just because
            # the shorter window is missing, weak or temporarily positive.
            ofi_3s_covered = bool(
                indicators.get("ofi_3s_complete") is True
                and ofi_3s_updates >= 3
                and ofi_3s_span >= 1.5
            )
            ofi_3s_verified = ofi_3s_covered and ofi_3s_value is not None
            ofi_3s_conflicts_side = bool(
                ofi_3s_verified
                and ofi_3s_value is not None
                and _depth_conflicts_side(
                    ofi_3s_value,
                    side=side,
                    option_premium_domain=option_premium_domain,
                    threshold=ofi_threshold,
                )
            )
            ofi_evidence_invalid = bool(
                (
                    ofi_ready
                    and (
                        ofi_value is None or indicators.get("ofi_1s_complete") is False
                    )
                )
                or (ofi_3s_covered and ofi_3s_value is None)
            )
            # Book update count alone is not persistence: require actual
            # elapsed coverage and same-side flow over the longer window.
            ofi_sustained_confirmation = bool(
                ofi_supports_side
                and not ofi_evidence_invalid
                and ofi_3s_verified
                and ofi_3s_value is not None
                and _depth_supports_side(
                    ofi_3s_value,
                    side=side,
                    option_premium_domain=option_premium_domain,
                    threshold=ofi_threshold,
                )
            )
            ofi_conflicts_side = bool(ofi_directional and not ofi_supports_side)
            tick_directional = tick_direction in {"UP", "BUY", "DOWN", "SELL"}
            tick_conflicts_side = bool(
                not ofi_directional and tick_directional and not tick_supports_side
            )
            flow_supports_side = bool(
                not ofi_evidence_invalid
                and not ofi_3s_conflicts_side
                and (ofi_supports_side if ofi_directional else tick_supports_side)
            )
            flow_conflicts_side = (
                ofi_conflicts_side or ofi_3s_conflicts_side or tick_conflicts_side
            )
            flow_confirmation_source = (
                "temporal_ofi" if ofi_directional else "tick_direction"
            )

            context_age_seconds = resolve_context_age_seconds(indicators)
            max_context_age = safe_float_env("ORDERFLOW_MAX_CONTEXT_AGE_SECONDS", 5.0)
            context_fresh = bool(
                context_age_seconds <= max_context_age
                and indicators.get("context_fresh") is not False
                and not indicators.get("stale_data_used")
            )
            direction_available = direction in {"CE", "PE"}
            side_aligns = bool(direction_available and direction == side)

            # Context never overturns the canonical underlying direction. It can
            # confirm a same-side setup or explicitly conflict with it.
            context_quality_eligible = bool(
                quote_readiness.allowed
                and depth_available
                and context_fresh
                and direction_available
            )
            context_alignment_source: str | None = None
            if ofi_directional:
                if ofi_sustained_confirmation and not strong_depth_conflicts_side:
                    context_alignment_source = "temporal_ofi"
            elif not ofi_evidence_invalid and not flow_conflicts_side:
                if depth_supports_side and flow_supports_side:
                    context_alignment_source = "depth_plus_flow"
                elif strong_depth_supports_side:
                    context_alignment_source = "strong_depth"
            # Temporal OFI covers one second, not a recent adverse-to-positive
            # reversal. Keep the existing context authority, but avoid approving
            # a live entry on the first brief positive window after opposition.
            ofi_reversal_holdoff_active = False
            ofi_reversal_holdoff_elapsed_seconds: float | None = None
            research_holdoff_active = False
            # Experimental adaptive window, OFF by default. Never discount a
            # recent reversal without completed sustained OFI AND strong depth.
            # The original 15s policy remains authoritative unless opted in.
            ofi_reversal_holdoff_seconds = max(
                0.0, safe_float_env("ORDERFLOW_OFI_REVERSAL_HOLDOFF_SECONDS", 15.0)
            )
            if (
                is_live
                and str(os.getenv("ORDERFLOW_OFI_ADAPTIVE_HOLDOFF_ENABLED", "false"))
                .strip()
                .lower()
                in {"1", "true", "yes", "on"}
                and ofi_sustained_confirmation
                and strong_depth_supports_side
                and not strong_depth_conflicts_side
                and context_quality_eligible
                and side_aligns
            ):
                # Experimental branch has a hard 10s floor, including when
                # the legacy base was explicitly configured shorter. This
                # makes enabling the experiment never shorten reversal safety
                # beyond its documented floor.
                ofi_reversal_holdoff_seconds = 10.0
            holdoff_evaluated = bool(
                quote_readiness.allowed and context_fresh and depth_available
            )
            if holdoff_evaluated:
                now = time.monotonic()
                last_adverse = self._last_live_adverse_ofi.get(symbol)
                if ofi_directional and ofi_conflicts_side:
                    version = quote_readiness.quote_update_version
                    # Reevaluating one adverse book still vetoes the current
                    # entry, but cannot manufacture a new reversal observation.
                    # Without a verified identity, retain the conservative timer.
                    if (
                        version is None
                        or last_adverse is None
                        or last_adverse[0] != version
                    ):
                        last_adverse = (version, now)
                        self._last_live_adverse_ofi[symbol] = last_adverse
                else:
                    research_holdoff_active = bool(
                        last_adverse is not None
                        and 0.0 <= now - last_adverse[1] < ofi_reversal_holdoff_seconds
                    )
                    # A completed clean window after the last adverse observation
                    # is a research candidate, not authorization to change LIVE.
                    if (
                        research_holdoff_active
                        and is_live
                        and execution_mode == "LIVE_SIMULATION"
                        and os.getenv("ORDERFLOW_OFI_RECOVERY_REPLAY") == "true"
                        and last_adverse is not None
                        and now - last_adverse[1] >= 3.0
                        and ofi_sustained_confirmation
                        and strong_depth_supports_side
                        and not strong_depth_conflicts_side
                        and context_quality_eligible
                        and side_aligns
                    ):
                        research_holdoff_active = False
                    # Preserve published non-live OrderFlow alignment.
                    # Research independently observes recent opposing flow.
                    ofi_reversal_holdoff_active = bool(
                        is_live and research_holdoff_active
                    )
                    if (
                        ofi_reversal_holdoff_active
                        and is_live
                        and context_quality_eligible
                        and side_aligns
                    ):
                        context_alignment_source = None
                if last_adverse is not None:
                    ofi_reversal_holdoff_elapsed_seconds = now - last_adverse[1]
            alignment_candidate_source = context_alignment_source
            # A single order-book imbalance plus the last tick can flip on
            # one quote update. In LIVE mode require two distinct, fresh
            # quote versions separated in time unless upstream temporal OFI
            # provides its own multi-tick confirmation.
            if (
                is_live
                and context_alignment_source in {"depth_plus_flow", "strong_depth"}
                and not ofi_directional
                and context_quality_eligible
                and side_aligns
            ):
                raw_version = quote_readiness.quote_update_version or indicators.get(
                    "quote_update_version"
                )
                try:
                    quote_version = (
                        int(float(raw_version)) if raw_version is not None else 0
                    )
                except (TypeError, ValueError, OverflowError):
                    quote_version = 0
                now = time.monotonic()
                previous = self._last_live_depth_support.get(symbol)
                persisted = False
                if quote_version <= 0:
                    self._last_live_depth_support.pop(symbol, None)
                elif previous is None or not 0.0 <= now - previous[2] <= 12.0:
                    self._last_live_depth_support[symbol] = (
                        quote_version,
                        now,
                        now,
                        False,
                    )
                else:
                    last_version, started_at, _, persisted = previous
                    if quote_version != last_version:
                        # Renew established support on a distinct fresh book.
                        # Preserve the initial anchor during subsecond churn.
                        persisted = persisted or now - started_at >= 1.0
                        self._last_live_depth_support[symbol] = (
                            quote_version,
                            started_at,
                            now,
                            persisted,
                        )
                    # Repeated evaluation cannot renew the distinct-book clock.
                if not persisted:
                    context_alignment_source = None
            elif is_live:
                self._last_live_depth_support.pop(symbol, None)

            microstructure_supports_side = context_alignment_source is not None
            microstructure_conflicts_side = bool(
                ofi_conflicts_side
                or ofi_3s_conflicts_side
                or strong_depth_conflicts_side
            )
            effective_context_alignment = bool(
                context_quality_eligible
                and side_aligns
                and microstructure_supports_side
                and not microstructure_conflicts_side
            )
            effective_context_conflict = bool(
                context_quality_eligible
                and (
                    (direction_available and direction != side)
                    or (side_aligns and microstructure_conflicts_side)
                )
            )
            # Observability only: explain missing independent confirmation
            # without changing a single admission or conflict decision.
            context_alignment_block_reason: str | None = None
            if not effective_context_alignment:
                if not context_quality_eligible:
                    context_alignment_block_reason = "context_quality_unready"
                elif microstructure_conflicts_side:
                    context_alignment_block_reason = "adverse_microstructure"
                elif ofi_evidence_invalid:
                    context_alignment_block_reason = "ofi_evidence_invalid"
                elif not side_aligns:
                    context_alignment_block_reason = "underlying_direction_mismatch"
                elif ofi_reversal_holdoff_active:
                    context_alignment_block_reason = "ofi_reversal_holdoff"
                elif ofi_directional and ofi_supports_side:
                    if not ofi_3s_verified:
                        context_alignment_block_reason = "ofi_3s_insufficient_coverage"
                    else:
                        context_alignment_block_reason = "ofi_3s_not_aligned"
                elif alignment_candidate_source and not microstructure_supports_side:
                    context_alignment_block_reason = "depth_persistence_unconfirmed"
                else:
                    context_alignment_block_reason = "no_independent_flow_confirmation"

            reasons: list[str] = []
            if depth_supports_side:
                reasons.append("depth_imbalance_support")
            if strong_depth_supports_side:
                reasons.append("strong_depth_imbalance_support")
            if flow_supports_side:
                reasons.append(f"{flow_confirmation_source}_alignment")
            if side_aligns:
                reasons.append("underlying_direction_alignment")
            if context_fresh:
                reasons.append("fresh_context")

            metadata = {
                "strategy": "OrderFlow",
                "strategy_name": "OrderFlow",
                "role": "context",
                "source_domain": "market_microstructure",
                "side": side,
                "trade_side": side,
                "contract_side": side,
                "direction_bias": direction if direction_available else None,
                "underlying_direction_bias": direction if direction_available else None,
                "setup_pass": context_quality_eligible,
                "setup_type": "microstructure_confirmation",
                "setup_reasons": reasons,
                "required_data_present": depth_available,
                "stale_data_used": bool(indicators.get("stale_data_used")),
                "candidate_symbol": symbol,
                "bid": bid,
                "ask": ask,
                "spread_pct": round(spread_pct, 4),
                "depth_available": depth_available,
                "quote_depth_valid": bool(quote_readiness.depth_available),
                "tradable_quote": bool(quote_readiness.tradable_quote),
                "tick_age_ms": quote_readiness.tick_age_ms,
                "quote_update_version": quote_readiness.quote_update_version,
                "quote_readiness_allowed": quote_readiness.allowed,
                "quote_readiness_reason": quote_readiness.reason,
                "depth_imbalance": round(depth_imbalance, 4),
                "depth_supports_side": depth_supports_side,
                "strong_depth_supports_side": strong_depth_supports_side,
                "depth_conflicts_side": depth_conflicts_side,
                "strong_depth_conflicts_side": strong_depth_conflicts_side,
                "depth_support_threshold": round(support_threshold, 4),
                "strong_depth_support_threshold": round(strong_support_threshold, 4),
                "tick_direction": tick_direction,
                "tick_supports_side": tick_supports_side,
                "ofi_ready": ofi_ready,
                "ofi_1s_normalized": ofi_value,
                "ofi_update_count_1s": ofi_updates,
                "ofi_3s_normalized": ofi_3s_value,
                "ofi_update_count_3s": ofi_3s_updates,
                "ofi_3s_span_seconds": ofi_3s_span,
                "ofi_3s_complete": indicators.get("ofi_3s_complete") is True,
                "ofi_sustained_confirmation": ofi_sustained_confirmation,
                "ofi_3s_verified": ofi_3s_verified,
                "ofi_3s_conflicts_side": ofi_3s_conflicts_side,
                "ofi_evidence_invalid": ofi_evidence_invalid,
                "ofi_source": indicators.get("ofi_source"),
                "ofi_unavailable_reason": ofi_unavailable_reason,
                "ofi_threshold": ofi_threshold,
                "ofi_directional": ofi_directional,
                "ofi_supports_side": ofi_supports_side,
                "ofi_conflicts_side": ofi_conflicts_side,
                "tick_conflicts_side": tick_conflicts_side,
                "flow_confirmation_source": flow_confirmation_source,
                "flow_supports_side": flow_supports_side,
                "flow_conflicts_side": flow_conflicts_side,
                "microstructure_supports_side": microstructure_supports_side,
                "microstructure_conflicts_side": microstructure_conflicts_side,
                "context_alignment_source": context_alignment_source,
                "context_alignment_candidate_source": alignment_candidate_source,
                "context_age_seconds": context_age_seconds,
                "context_fresh": context_fresh,
                "context_quality_eligible": context_quality_eligible,
                "effective_context_alignment": effective_context_alignment,
                "context_alignment_block_reason": context_alignment_block_reason,
                "ofi_reversal_holdoff_active": ofi_reversal_holdoff_active,
                "range_research_holdoff_active": research_holdoff_active,
                "ofi_reversal_holdoff_evaluated": holdoff_evaluated,
                "ofi_reversal_holdoff_seconds": ofi_reversal_holdoff_seconds,
                "ofi_reversal_holdoff_elapsed_seconds": (
                    ofi_reversal_holdoff_elapsed_seconds
                ),
                "effective_context_conflict": effective_context_conflict,
                "context_role": "confirmation",
                "vote_timestamp": time.time(),
                "vote_monotonic": time.monotonic(),
                "trigger_conditions_met": False,
                "trigger_block_reason": "context_only_role",
                "can_trigger": False,
                "premium_stop_distance": max(
                    0.8
                    * max(
                        float(indicators.get("atr") or 0.0),
                        current_price * 0.01,
                        1.0,
                    ),
                    current_price * 0.02,
                    1.0,
                ),
                "premium_target_rr": 1.8,
            }
            signal = EliteSignal(
                symbol=symbol,
                signal="BUY",
                confidence=1.0,
                entry_price=current_price,
                stop_loss=None,
                target=None,
                quantity=self._cfg.quantity or 1,
                strategy_name="OrderFlow",
                metadata=metadata,
            )
            _stamp_quote_update_identity(signal.metadata, indicators)
            # The strategy already computed these values. Publish a bounded,
            # read-only shadow sample at *every evaluation*, independent of
            # the source-throttled INFO log. It has no voting/exit authority.
            try:
                publish_orderflow_research(
                    symbol,
                    ofi_3s_norm=ofi_3s_value,
                    quote_age_seconds=context_age_seconds,
                    ofi_updates_3s=ofi_3s_updates,
                    ofi_span_seconds=ofi_3s_span,
                )
            except Exception:
                LOGGER.debug("ORDERFLOW_SHADOW_PUBLISH_UNAVAILABLE", exc_info=True)
            if self._should_log_context_evidence(symbol, signal.metadata):
                LOGGER.info(
                    "ORDERFLOW_CONTEXT_EVIDENCE symbol=%s side=%s eligible=%s "
                    "aligned=%s conflict=%s source=%s ofi_ready=%s ofi_norm=%s "
                    "depth=%.3f strong_depth_conflict=%s spread_pct=%.3f age_s=%.3f "
                    "ofi_updates_1s=%s ofi_unavailable=%s quote_version=%s "
                    "ofi_reversal_holdoff=%s ofi_3s_norm=%s "
                    "ofi_updates_3s=%s ofi_3s_span=%s "
                    "ofi_sustained=%s block_reason=%s",
                    symbol,
                    side,
                    context_quality_eligible,
                    effective_context_alignment,
                    effective_context_conflict,
                    context_alignment_source,
                    ofi_ready,
                    ofi_value,
                    depth_imbalance,
                    strong_depth_conflicts_side,
                    spread_pct,
                    context_age_seconds,
                    ofi_updates,
                    ofi_unavailable_reason,
                    quote_readiness.quote_update_version,
                    ofi_reversal_holdoff_active,
                    ofi_3s_value,
                    ofi_3s_updates,
                    round(ofi_3s_span, 3),
                    ofi_sustained_confirmation,
                    context_alignment_block_reason,
                    extra={
                        "event": "ORDERFLOW_CONTEXT_EVIDENCE",
                        "symbol": symbol,
                        "side": side,
                        "context_quality_eligible": context_quality_eligible,
                        "effective_context_alignment": effective_context_alignment,
                        "effective_context_conflict": effective_context_conflict,
                        "context_alignment_source": context_alignment_source,
                        "context_alignment_block_reason": (
                            context_alignment_block_reason
                        ),
                        "ofi_ready": ofi_ready,
                        "ofi_1s_normalized": ofi_value,
                        "ofi_update_count_1s": ofi_updates,
                        "ofi_3s_span_seconds": ofi_3s_span,
                        "ofi_3s_normalized": ofi_3s_value,
                        "ofi_update_count_3s": ofi_3s_updates,
                        "ofi_3s_complete": indicators.get("ofi_3s_complete") is True,
                        "ofi_sustained_confirmation": ofi_sustained_confirmation,
                        "ofi_3s_verified": ofi_3s_verified,
                        "ofi_3s_conflicts_side": ofi_3s_conflicts_side,
                        "ofi_evidence_invalid": ofi_evidence_invalid,
                        "ofi_reversal_holdoff_active": ofi_reversal_holdoff_active,
                        "ofi_unavailable_reason": ofi_unavailable_reason,
                        "depth_imbalance": round(depth_imbalance, 4),
                        "strong_depth_conflicts_side": strong_depth_conflicts_side,
                    },
                )
            return signal
        except Exception as exc:
            self._last_live_depth_support.pop(symbol, None)
            LOGGER.error(
                "Failure in OrderFlowStrategy._evaluate_signal: %s",
                exc,
                exc_info=exc,
            )
            return None


__all__ = ["OrderFlowStrategy"]
