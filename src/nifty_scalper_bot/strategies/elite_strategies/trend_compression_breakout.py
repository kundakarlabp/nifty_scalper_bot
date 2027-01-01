"""Purpose: Futures continuation after completed local compression.

Responsibilities: Use bounded indicator history, canonical direction and regime,
and existing EliteSignal/manager/runner risk and execution contracts.
Require current completed futures evidence and the prepared option depth field.
LIVE uses the common execution mode and requires the distinct completed
retest, fresh rebreak and ordinary executable quote checks. The isolated
retest replay uses the same decision policy. Both retain breakout identity.
Safety: No broker access, second classifier, subscriptions or exit owner.
Deduplicate completed bars by timestamp (failing closed on conflicting OHLCV
within the active causal decision window and logging out-of-window conflicts),
fetch bounded headroom above the active window, and retain bounded accepted
setup IDs while OrderManager remains the durable restart-safe dedup owner.
Record bounded predicate failures for rejection diagnostics only.
The hypothesis and initial parameters are unvalidated.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.strategy_taxonomy import (
    regime_context_only_live_enabled,
    trend_compression_live_enabled,
    trend_compression_replay_enabled,
    trend_compression_retest_replay_enabled,
)
from nifty_scalper_bot.instruments.active_contracts import (
    canonical_nifty_future_symbol,
    canonical_nifty_option_symbol,
)
from nifty_scalper_bot.strategies.elite_strategies.base_elite import (
    EliteSignal,
    EliteStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    TrendCompressionBreakoutStrategyConfig,
)
from nifty_scalper_bot.strategies.elite_strategies.orb_pro import (
    _coerce_datetime,
    _safe_float,
)
from nifty_scalper_bot.utils.logging import get_logger, log_throttled

LOGGER = get_logger(__name__)
_IST = ZoneInfo("Asia/Kolkata")


def _note_structure_failure(
    failure: dict[str, Any] | None,
    predicate: str,
    observed: float | None = None,
    limit: float | None = None,
) -> None:
    """Record a diagnostic without changing the structural decision."""
    if failure is not None:
        failure.update(predicate=predicate, observed=observed, limit=limit)


def compression_breakout(
    rows: list[dict[str, Any]],
    side: str,
    config: TrendCompressionBreakoutStrategyConfig,
    *,
    failure: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Evaluate completed bars; optionally record the first failed predicate."""
    if failure is not None:
        failure.clear()
    n = config.compression_bars
    if not 3 <= n <= 6 or len(rows) != 16 + n or side not in {"CE", "PE"}:
        _note_structure_failure(failure, "invalid_window_or_side")
        return None
    if any(
        right["timestamp"] - left["timestamp"] != timedelta(minutes=1)
        for left, right in zip(rows, rows[1:])
    ):
        _note_structure_failure(failure, "noncontiguous_bars")
        return None
    if (
        rows[0]["timestamp"].astimezone(_IST).date()
        != rows[-1]["timestamp"].astimezone(_IST).date()
    ):
        _note_structure_failure(failure, "cross_session_window")
        return None
    prior, compression, breakout = rows[:15], rows[15:-1], rows[-1]
    atr = mean(
        max(
            row["high"] - row["low"],
            abs(row["high"] - previous["close"]),
            abs(row["low"] - previous["close"]),
        )
        for previous, row in zip(prior, prior[1:])
    )
    if atr <= 0 or any(row["volume"] <= 0 for row in rows):
        if atr <= 0:
            _note_structure_failure(failure, "underlying_atr_not_positive", atr, 0.0)
        else:
            _note_structure_failure(failure, "nonpositive_bar_volume")
        return None
    high = max(row["high"] for row in compression)
    low = min(row["low"] for row in compression)
    sign = 1 if side == "CE" else -1
    boundary = high if side == "CE" else low
    penetration = sign * (breakout["close"] - boundary) / atr
    impulse = sign * (prior[-1]["close"] - prior[-6]["close"]) / atr
    body = sign * (breakout["close"] - breakout["open"])
    span = breakout["high"] - breakout["low"]
    volume_ratio = breakout["volume"] / mean(row["volume"] for row in rows[:-1])
    width = (high - low) / atr
    # Compression must retain the directional impulse rather than retrace it.
    retained = sign * (compression[-1]["close"] - prior[-6]["close"]) / atr
    if not (
        0 < width <= config.max_width_atr
        and impulse >= config.min_impulse_atr
        and retained >= 0.5 * impulse
        and config.min_breakout_atr <= penetration <= config.max_breakout_atr
        and span > 0
        and body / span >= config.min_body_fraction
        and volume_ratio >= config.min_volume_ratio
    ):
        if not 0 < width <= config.max_width_atr:
            _note_structure_failure(
                failure, "compression_width_atr", width, config.max_width_atr
            )
        elif not impulse >= config.min_impulse_atr:
            _note_structure_failure(
                failure, "prior_impulse_atr", impulse, config.min_impulse_atr
            )
        elif not retained >= 0.5 * impulse:
            _note_structure_failure(
                failure, "retained_impulse_atr", retained, 0.5 * impulse
            )
        elif not config.min_breakout_atr <= penetration <= config.max_breakout_atr:
            limit = (
                config.min_breakout_atr
                if penetration < config.min_breakout_atr
                else config.max_breakout_atr
            )
            _note_structure_failure(
                failure, "breakout_penetration_atr", penetration, limit
            )
        elif not span > 0:
            _note_structure_failure(failure, "breakout_span", span, 0.0)
        elif not body / span >= config.min_body_fraction:
            _note_structure_failure(
                failure, "breakout_body_fraction", body / span, config.min_body_fraction
            )
        else:
            _note_structure_failure(
                failure, "breakout_volume_ratio", volume_ratio, config.min_volume_ratio
            )
        return None
    return {
        "underlying_atr": atr,
        "compression_high": high,
        "compression_low": low,
        "compression_width_atr": width,
        "prior_impulse_atr": impulse,
        "breakout_penetration_atr": penetration,
        "underlying_volume_ratio": volume_ratio,
        "underlying_invalidation": low if side == "CE" else high,
    }


def compression_retest(
    rows: list[dict[str, Any]],
    side: str,
    config: TrendCompressionBreakoutStrategyConfig,
    *,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Require a distinct completed retest immediately after a valid breakout.

    The tolerance is a research prior, not a live-calibrated threshold. A wick
    through the level beyond that tolerance invalidates the setup even if the
    close recovers. The subsequent executable quote must rebreak the retest.
    """
    if failure is not None:
        failure.clear()
    if not rows:
        _note_structure_failure(failure, "empty_retest_window")
        return None
    evidence = compression_breakout(rows[:-1], side, config, failure=failure)
    if evidence is None:
        return None
    breakout, retest = rows[-2:]
    if retest["timestamp"] - breakout["timestamp"] != timedelta(minutes=1):
        _note_structure_failure(failure, "retest_not_adjacent")
        return None
    values = [retest.get(key) for key in ("open", "high", "low", "close", "volume")]
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
        for value in values
    ):
        _note_structure_failure(failure, "invalid_retest_ohlcv")
        return None
    if not (
        retest["low"] <= retest["open"] <= retest["high"]
        and retest["low"] <= retest["close"] <= retest["high"]
    ):
        _note_structure_failure(failure, "invalid_retest_geometry")
        return None
    atr = evidence["underlying_atr"]
    boundary = evidence["compression_high" if side == "CE" else "compression_low"]
    sign = 1 if side == "CE" else -1
    wick = retest["low"] if side == "CE" else retest["high"]
    if not (
        abs(wick - boundary) <= 0.15 * atr
        and sign * (retest["close"] - boundary) > 0
        and sign * (retest["close"] - retest["open"]) > 0
    ):
        if not abs(wick - boundary) <= 0.15 * atr:
            _note_structure_failure(
                failure, "retest_wick_distance", abs(wick - boundary), 0.15 * atr
            )
        elif not sign * (retest["close"] - boundary) > 0:
            _note_structure_failure(
                failure,
                "retest_close_not_beyond_boundary",
                sign * (retest["close"] - boundary),
                0.0,
            )
        else:
            _note_structure_failure(
                failure,
                "retest_body_not_directional",
                sign * (retest["close"] - retest["open"]),
                0.0,
            )
        return None
    return {
        **evidence,
        "breakout_timestamp": breakout["timestamp"],
        "retest_trigger": retest["high"] if side == "CE" else retest["low"],
        "retest_invalidation": wick,
    }


class TrendCompressionBreakoutStrategy(EliteStrategy):
    """Emit through the canonical strategy lifecycle, with explicit mode gates."""

    ROLE = "trigger"
    MIN_BARS_REQUIRED = 5

    def __init__(
        self, config: TrendCompressionBreakoutStrategyConfig, indicator_engine: Any
    ) -> None:
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        self._last_accepted_setup: dict[str, str] = {}
        self._accepted_setup_ids: deque[str] = deque(maxlen=64)
        self.last_tcb_structure_failure: dict[str, Any] = {}

    def get_required_indicators(self) -> list[str]:
        """Request existing strategy context, not a second data pipeline."""
        return [
            "atr",
            "regime",
            "underlying_direction_bias",
            "futures_symbol",
            "spread_pct",
            "depth_available",
            "futures_ltp",
            "tradable_quote",
        ]

    def notify_entry_accepted(self, side: str, *, setup_id: str | None = None) -> None:
        """Consume an accepted underlying setup across selected option strikes."""
        if setup_id:
            self._last_accepted_setup[side] = setup_id
            if setup_id not in self._accepted_setup_ids:
                self._accepted_setup_ids.append(setup_id)

    def _evaluate_signal(
        self,
        symbol: str = "",
        indicators: dict[str, Any] | None = None,
        current_price: float = 0.0,
        position: Any | None = None,
    ) -> EliteSignal | None:
        del position
        self.last_tcb_structure_failure = {}
        live = trend_compression_live_enabled()
        retest_policy = live or trend_compression_retest_replay_enabled()
        self._no_vote("trend_compression_mode_not_enabled")
        if not (live or trend_compression_replay_enabled()) or indicators is None:
            return None
        self._no_vote("trend_compression_direction_or_regime_unverified")
        contract = canonical_nifty_option_symbol(symbol)
        future = canonical_nifty_future_symbol(
            indicators.get("active_futures_symbol")
            if retest_policy
            else indicators.get("futures_symbol")
        )
        if not contract or not future:
            return None
        side = contract[-2:]
        if (
            (
                not (
                    retest_policy
                    and indicators.get("regime_context_only") is True
                    and regime_context_only_live_enabled()
                )
                and normalize_regime(indicators.get("regime")) is not MarketRegime.TREND
            )
            or (retest_policy and indicators.get("regime_gate_allowed") is not True)
            or indicators.get("underlying_direction_bias") != side
            or indicators.get("direction_resolution_reason") != "spot_futures_agree"
            or indicators.get("context_fresh") is not True
            or indicators.get("stale_data_used")
            or indicators.get("direction_transition") is not False
        ):
            return None
        self._no_vote("trend_compression_quote_unverified")
        bid = _safe_float(indicators.get("bid"))
        ask = _safe_float(indicators.get("ask"))
        option_atr = _safe_float(indicators.get("atr"))
        if (
            bid is None
            or ask is None
            or not 0 < bid < ask
            or option_atr is None
            or option_atr <= 0
            or not math.isfinite(current_price)
            or current_price <= 0.05
            or indicators.get("depth_available") is not True
            or indicators.get("tradable_quote") is not True
        ):
            return None

        self._no_vote("trend_compression_completed_history_unverified")
        # Futures and option bars are timestamped by minute start. A forming
        # option candle cannot authorize a forming futures breakout; a stale
        # option anchor cannot authorize a historical breakout at today's quote.
        raw_decision = indicators.get("decision_at")
        decision_at = (
            _coerce_datetime(raw_decision)
            if raw_decision is not None
            else datetime.now(timezone.utc)
        )
        option_anchor = _coerce_datetime(indicators.get("latest_bar_ts"))
        if (
            decision_at is None
            or option_anchor is None
            or self._indicator_engine is None
        ):
            return None
        minute = decision_at.replace(second=0, microsecond=0)
        anchor = minute - timedelta(minutes=1)
        if not anchor <= option_anchor <= minute:
            return None
        local = anchor.astimezone(_IST)
        if not 9 * 60 + 15 <= local.hour * 60 + local.minute < 15 * 60 + 30:
            return None
        n = self._cfg.compression_bars
        if not 3 <= n <= 6:
            return None
        # One bounded history snapshot; no broker/history requests or full-session scan.
        from nifty_scalper_bot.data.normalizers import normalize_history_row

        # LIVE always requires a separate completed hold and fresh rebreak.
        retest_only = retest_policy
        required_bars = 16 + n + int(retest_only)
        # Bounded headroom absorbs a forming tail or retransmitted duplicates
        # without truncating a valid contiguous window.
        fetch_count = required_bars + 8
        distinct_by_ts: dict[datetime, dict[str, Any]] = {}
        conflicting_ts: set[datetime] = set()
        history = self._indicator_engine.get_history(
            future, count=fetch_count, field="bars"
        )
        for raw in history or ():
            if not isinstance(raw, Mapping) or raw.get("is_complete") is not True:
                continue
            stamp = _coerce_datetime(raw.get("timestamp"))
            if stamp is None or stamp > anchor:
                continue
            row = normalize_history_row(future, raw)
            if row is None:
                continue
            if not (
                row["low"]
                <= min(row["open"], row["close"])
                <= max(row["open"], row["close"])
                <= row["high"]
            ):
                continue
            row["timestamp"] = stamp
            existing = distinct_by_ts.get(stamp)
            if existing is not None:
                ohlcv = (
                    row["open"],
                    row["high"],
                    row["low"],
                    row["close"],
                    row["volume"],
                )
                prev_ohlcv = (
                    existing["open"],
                    existing["high"],
                    existing["low"],
                    existing["close"],
                    existing["volume"],
                )
                if ohlcv != prev_ohlcv:
                    conflicting_ts.add(stamp)
                continue
            distinct_by_ts[stamp] = row
        ordered_ts = sorted(distinct_by_ts)
        if not ordered_ts or ordered_ts[-1] != anchor:
            return None
        window_ts = ordered_ts[-required_bars:]
        window_conflicts = conflicting_ts.intersection(window_ts)
        if window_conflicts:
            self._no_vote("trend_compression_conflicting_bar")
            return None
        out_of_window_conflicts = conflicting_ts.difference(window_ts)
        if out_of_window_conflicts:
            log_throttled(
                LOGGER,
                f"tcb_out_of_window_bar_conflict:{future}",
                "TCB_OUT_OF_WINDOW_BAR_CONFLICT symbol=%s count=%s",
                future,
                len(out_of_window_conflicts),
                interval_sec=60.0,
            )
        rows = [distinct_by_ts[ts] for ts in window_ts]
        first = rows[0]["timestamp"].astimezone(_IST)
        if first.hour * 60 + first.minute < 9 * 60 + 15:
            return None
        self._no_vote("trend_compression_structure_not_confirmed")
        evidence = (
            compression_retest(
                rows, side, self._cfg, failure=self.last_tcb_structure_failure
            )
            if retest_only
            else compression_breakout(
                rows, side, self._cfg, failure=self.last_tcb_structure_failure
            )
        )
        if evidence is None:
            return None
        # Reject a failed breakout or chase beyond the existing penetration cap
        # using the canonical fresh futures quote, not a historical close.
        self._no_vote("trend_compression_breakout_no_longer_executable")
        futures_price = _safe_float(indicators.get("futures_ltp"))
        boundary = evidence["compression_high" if side == "CE" else "compression_low"]
        sign = 1 if side == "CE" else -1
        if futures_price is None:
            return None
        live_penetration = (
            sign * (futures_price - boundary) / evidence["underlying_atr"]
        )
        if not 0 < live_penetration <= self._cfg.max_breakout_atr:
            return None
        if retest_only and sign * (futures_price - evidence["retest_trigger"]) <= 0:
            return None
        breakout_timestamp = evidence.get("breakout_timestamp")
        if retest_only and not isinstance(breakout_timestamp, datetime):
            return None
        setup_anchor = (
            breakout_timestamp if isinstance(breakout_timestamp, datetime) else anchor
        )
        setup_id = f"tcb:{future}:{side}:{setup_anchor.isoformat()}"
        if (
            self._last_accepted_setup.get(side) == setup_id
            or setup_id in self._accepted_setup_ids
        ):
            self._no_vote("trend_compression_setup_consumed")
            return None

        # Provisional option-premium geometry, not a claim of attainable reward.
        # The existing selected-contract cost, risk and stop gates remain binding.
        distance = min(0.75 * option_atr, 0.08 * ask)
        stop = ask - distance
        target = ask + 2.0 * distance
        if not 0.05 <= stop < ask < target:
            self._no_vote("trend_compression_invalid_premium_geometry")
            return None
        return EliteSignal(
            symbol=symbol,
            signal="BUY",
            confidence=1.0,
            entry_price=ask,
            stop_loss=stop,
            target=target,
            quantity=self._cfg.quantity,
            strategy_name=self.name,
            metadata={
                "role": "trigger",
                "setup_pass": True,
                "setup_id": setup_id,
                "setup_type": (
                    "underlying_trend_compression_retest"
                    if retest_only
                    else "underlying_trend_compression_breakout"
                ),
                "source_domain": "futures_completed_bars",
                "side": side,
                "trade_side": side,
                "contract_side": side,
                "underlying_symbol": future,
                "setup_candle_timestamp": anchor.timestamp(),
                "latest_bar_ts": anchor.timestamp(),
                "underlying_entry": futures_price,
                "underlying_current_penetration_atr": live_penetration,
                "context_fresh": True,
                "direction_bias": side,
                "invalidation_level": stop,
                "depth_valid": True,
                "premium_stop_distance": distance,
                "premium_target_rr": 2.0,
                "invalidation_level_domain": "option_premium",
                "requires_runner_execution_validation": True,
                "required_data_present": True,
                "stale_data_used": False,
                **evidence,
                **(
                    {"breakout_timestamp": setup_anchor.isoformat()}
                    if retest_only
                    else {}
                ),
            },
        )
