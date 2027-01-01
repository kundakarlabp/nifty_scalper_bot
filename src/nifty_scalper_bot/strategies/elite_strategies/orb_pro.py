"""Causal, futures-led NIFTY opening-range breakout implementation.

Responsibilities:
- Build ORB evidence from completed futures candles and selected option quotes.
- Track one setup per breakout and admit momentum or a later confirmed retest.
- Attribute terminal rejection to underlying structure, context, or contract.
- Release a terminal event on an observed completed return inside the range,
  even when candidate evaluation skipped that bar. A prior resolved active
  setup must not suppress a distinct new crossover after a verified reset.
- Use the canonical taxonomy for guarded live RANGE breakout evaluation.
- Share immutable momentum proof between live detection and history recovery;
  structural/retest thresholds remain separately configured and binding.
- Re-evaluate a dynamic futures-VWAP slope conflict on the same completed
  retest candle without reviving permanently invalid breakouts.
- Preserve a valid underlying breakout for same-bar retries across previously
  untried sibling contracts when an earlier option fails only contract-local
  premium geometry, until one contract emits or a terminal failure occurs.

Boundaries: No spot-volume proxy, option-led direction, or future-candle access.
Safety: Missing data fail closed; immutable breakout failures remain terminal.

Attested live context-only routing still requires the native opening range and trigger.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, time, timedelta, timezone
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.strategy_taxonomy import strategy_regime_eligible
from nifty_scalper_bot.strategies.elite_strategies.base_elite import (
    EliteSignal,
    EliteStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    ORBProStrategyConfig,
)
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage, transition_setup
from nifty_scalper_bot.utils.logging import get_logger

LOGGER = get_logger(__name__)
_INDIA_TZ = ZoneInfo("Asia/Kolkata")
_MARKET_OPEN = time(hour=9, minute=15)


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)) or default)
        return value if math.isfinite(value) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _coerce_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number > 10_000_000_000:
            number /= 1000.0
        try:
            result = datetime.fromtimestamp(number, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(value, str) and value.strip():
        try:
            result = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc).replace(microsecond=0)


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


class ORBProStrategy(EliteStrategy):
    """Underlying-led NIFTY opening-range breakout trigger.

    Spot/futures remain context-only. The strategy evaluates the selected option
    symbol but derives opening-range structure and participation only from
    already-hydrated NIFTY futures history. Spot may still contribute to the
    external direction context, but it cannot authorize ORB structure because
    the NIFTY index itself has no traded volume. The strategy never selects or
    executes an underlying instrument.
    """

    MIN_BARS_REQUIRED = 5
    ROLE = "trigger"

    def __init__(self, config: ORBProStrategyConfig, indicator_engine: Any) -> None:
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        self._events: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._last_bar_by_key: dict[tuple[str, str, str], datetime] = {}
        # Diagnostic only; never changes whether a setup can generate a vote.
        self.last_structural_failure_reasons: tuple[str, ...] = ()

    def _recoverable_structural_context_gap(self) -> bool:
        """Only a dynamic slope disagreement may be retried on the same bar.

        Breakout volume, penetration and opening-range geometry are immutable
        completed-bar evidence. They must remain terminal rejections.
        """
        return self.last_structural_failure_reasons == ("futures_vwap_slope_alignment",)

    def _reject_unemitted_signal(
        self,
        event: dict[str, Any],
        *,
        setup_id: str,
        symbol: str,
        side: str,
    ) -> None:
        """Record the owning terminal stage without changing gate decisions."""
        reason = getattr(self, "last_no_vote_reason", None)
        if reason == "orb_structural_contract_not_passed":
            stage = SetupStage.INVALIDATED
            reason = "orb_structural_evidence_rejected"
        elif reason == "underlying_context_stale":
            stage = SetupStage.CONTEXT_VETOED
        else:
            stage = SetupStage.CONTRACT_REJECTED
            reason = reason or "orb_signal_build_rejected"
        event["status"] = stage.value
        if (
            reason == "orb_invalid_premium_stop_geometry"
            and "contract_retry_bar_ts" in event
        ):
            # Only this strike failed. The shared setup can still be accepted.
            return
        event.pop("contract_retry_bar_ts", None)
        event.pop("contract_retry_branch", None)
        transition_setup(
            stage,
            strategy="ORBPro",
            setup_id=setup_id,
            symbol=symbol,
            side=side,
            reason=reason,
        )

    def notify_entry_accepted(self, side: str, *, setup_id: str | None = None) -> None:
        """Consume an ORB setup only after the canonical entry-accepted callback."""
        if not setup_id:
            return
        for key, event in self._events.items():
            if key[2] != str(side or "").upper():
                continue
            breakout_ts = event.get("breakout_timestamp")
            if not isinstance(breakout_ts, datetime):
                continue
            event_id = f"orbv2:{key[0]}:{key[1]}:{key[2]}:{breakout_ts.isoformat()}"
            if setup_id == event_id:
                event["status"] = "EMITTED"
                return

    def get_required_indicators(self) -> set[str]:
        """Return strategy-facing option and underlying context requirements."""
        return {
            "close",
            "open",
            "high",
            "low",
            "atr",
            "direction_bias",
            "underlying_direction_bias",
            "regime",
            "spread_pct",
            "quote_depth_valid",
            "tradable_quote",
            "stale_data_used",
            "futures_symbol",
            "futures_price",
            "futures_vwap_slope",
        }

    def _read_completed_bars(self, symbol: str) -> list[dict[str, Any]]:
        engine = self._indicator_engine
        if engine is None or not symbol or not hasattr(engine, "get_history"):
            return []
        rows = engine.get_history(symbol, field="bars")
        completed: list[dict[str, Any]] = []
        for raw in rows or ():
            if not isinstance(raw, Mapping):
                continue
            if raw.get("is_provisional") is True or raw.get("is_complete") is False:
                continue
            ts = _coerce_datetime(raw.get("timestamp"))
            open_price = _safe_float(raw.get("open"))
            high = _safe_float(raw.get("high"))
            low = _safe_float(raw.get("low"))
            close = _safe_float(raw.get("close"))
            volume_value = _safe_float(raw.get("volume"))
            if raw.get("volume") is not None and volume_value is None:
                continue
            volume = volume_value if volume_value is not None else 0.0
            if ts is None or None in {open_price, high, low, close}:
                continue
            assert (
                open_price is not None
                and high is not None
                and low is not None
                and close is not None
            )
            if (
                min(open_price, high, low, close) <= 0
                or volume < 0
                or not (low <= open_price <= high and low <= close <= high)
            ):
                continue
            completed.append(
                {
                    "timestamp": ts,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": max(0.0, volume),
                }
            )
        completed.sort(key=lambda row: row["timestamp"])
        return completed

    @staticmethod
    def _underlying_atr(rows: list[dict[str, Any]], period: int = 14) -> float:
        if not rows:
            return 1.0
        sample = rows[-max(2, period + 1) :]
        true_ranges: list[float] = []
        previous_close: float | None = None
        for row in sample:
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            tr = high - low
            if previous_close is not None:
                tr = max(tr, abs(high - previous_close), abs(low - previous_close))
            true_ranges.append(max(0.0, tr))
            previous_close = close
        selected = true_ranges[-period:]
        average = sum(selected) / len(selected) if selected else 0.0
        return max(1.0, average)

    @staticmethod
    def _volume_ratio_at(rows: list[dict[str, Any]], index: int) -> float:
        if not rows or index < 0 or index >= len(rows):
            return 0.0
        current = float(rows[index].get("volume") or 0.0)
        prior = [
            float(row.get("volume") or 0.0)
            for row in rows[max(0, index - 20) : index]
            if float(row.get("volume") or 0.0) > 0.0
        ]
        if current <= 0 or not prior:
            return 0.0
        return current / (sum(prior) / len(prior))

    @classmethod
    def _volume_ratio(cls, rows: list[dict[str, Any]]) -> float:
        return cls._volume_ratio_at(rows, len(rows) - 1)

    def _underlying_snapshot(
        self, indicators: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        orb_minutes = max(1, int(self._cfg.orb_minutes or 1))
        underlying_symbol = str(indicators.get("futures_symbol") or "").strip()
        if not underlying_symbol:
            return None
        rows = self._read_completed_bars(underlying_symbol)
        raw_anchor = (
            indicators.get("latest_bar_ts")
            or indicators.get("bar_timestamp")
            or indicators.get("setup_candle_timestamp")
        )
        option_anchor = _coerce_datetime(raw_anchor)
        if raw_anchor not in (None, "") and option_anchor is None:
            return None
        if option_anchor is not None:
            # A faster futures feed cannot authorize an earlier option observation.
            rows = [row for row in rows if row["timestamp"] <= option_anchor]
            if not rows:
                return None
            lag_seconds = (option_anchor - rows[-1]["timestamp"]).total_seconds()
            max_lag_seconds = max(
                60.0, _env_float("ORB_UNDERLYING_MAX_LAG_SECONDS", 120.0)
            )
            if lag_seconds > max_lag_seconds:
                return None
        if len(rows) < 2:
            return None

        latest = rows[-1]
        latest_ts = latest["timestamp"]
        local_ts = latest_ts.astimezone(_INDIA_TZ)
        session_open_local = local_ts.replace(
            hour=_MARKET_OPEN.hour,
            minute=_MARKET_OPEN.minute,
            second=0,
            microsecond=0,
        )
        if local_ts.time() < _MARKET_OPEN:
            session_open_local -= timedelta(days=1)
        session_open = session_open_local.astimezone(timezone.utc)
        cutoff = session_open + timedelta(minutes=orb_minutes)

        # Normalize ORB features strictly within the active session. Carrying
        # prior-session closing bars into opening participation or ATR makes
        # today's breakout depend on yesterday's close/volume and creates live
        # versus daily-reset research drift.
        session_rows = [
            row for row in rows if session_open <= row["timestamp"] <= latest_ts
        ]
        if len(session_rows) < 2:
            return None
        # Replayed or rehydrated duplicate minutes can fabricate a previous
        # close and a breakout despite otherwise complete minute coverage.
        if len({row["timestamp"] for row in session_rows}) != len(session_rows):
            return None

        # Minute bars are timestamped by bar start, therefore a 15-minute OR
        # is [09:15, 09:30), not [09:15, 09:30].
        range_rows = [row for row in session_rows if row["timestamp"] < cutoff]
        # Elapsed time or row count cannot prove coverage: a missing minute
        # can hide the true range extreme, even when duplicates fill the count.
        expected_starts = {
            session_open + timedelta(minutes=minute) for minute in range(orb_minutes)
        }
        if {
            row["timestamp"] for row in range_rows
        } != expected_starts or latest_ts < cutoff:
            return None

        prior_rows = [row for row in session_rows if row["timestamp"] < latest_ts]
        if not prior_rows:
            return None
        previous = prior_rows[-1]
        orb_high = max(float(row["high"]) for row in range_rows)
        orb_low = min(float(row["low"]) for row in range_rows)
        if orb_high <= orb_low:
            return None

        atr = self._underlying_atr(session_rows)
        body_range = max(float(latest["high"]) - float(latest["low"]), 1e-9)
        body_ratio = abs(float(latest["close"]) - float(latest["open"])) / body_range
        return {
            "source": "futures",
            "symbol": underlying_symbol,
            "session_date": session_open_local.date().isoformat(),
            "session_open": session_open,
            "cutoff": cutoff,
            "orb_minutes": orb_minutes,
            "orb_high": orb_high,
            "orb_low": orb_low,
            "previous": previous,
            "current": latest,
            "current_ts": latest_ts,
            "atr": atr,
            "body_ratio": body_ratio,
            "volume_ratio": self._volume_ratio(session_rows),
            "rows": session_rows,
            "underlying_atr_basis": "same_session_completed_bars",
            "underlying_volume_ratio_basis": "same_session_prior_completed_bars",
            "minutes_after_range": max(
                0.0, (latest_ts - cutoff).total_seconds() / 60.0
            ),
        }

    def _recover_unconfirmed_breakout(
        self,
        snapshot: Mapping[str, Any],
        *,
        side: str,
        strict_retest_wick: bool,
    ) -> dict[str, Any] | None:
        """Recover only a breakout that could still be awaiting its first retest.

        The scan refuses momentum breakouts and any event already retested or
        invalidated before the current bar. This restores state lost between
        bars without replaying a signal that the previous process could have
        emitted.
        """
        rows = list(snapshot.get("rows") or ())
        if len(rows) < 3:
            return None
        current_ts = snapshot["current_ts"]
        cutoff = snapshot["cutoff"]
        boundary = float(snapshot["orb_high"] if side == "CE" else snapshot["orb_low"])
        max_age = max(60.0, _env_float("ORB_BREAKOUT_MAX_AGE_SECONDS", 600.0))

        for index in range(len(rows) - 2, 0, -1):
            breakout = rows[index]
            breakout_ts = breakout["timestamp"]
            if (
                breakout_ts < cutoff
                or (current_ts - breakout_ts).total_seconds() > max_age
            ):
                break
            previous_close = float(rows[index - 1]["close"])
            breakout_close = float(breakout["close"])
            breakout_atr = self._underlying_atr(rows[: index + 1])
            breakout_buffer = (
                max(0.0, _env_float("ORB_BREAKOUT_BUFFER_ATR", 0.05)) * breakout_atr
            )
            if side == "CE":
                fresh = (
                    previous_close <= boundary + breakout_buffer
                    and breakout_close > boundary + breakout_buffer
                )
            else:
                fresh = (
                    previous_close >= boundary - breakout_buffer
                    and breakout_close < boundary - breakout_buffer
                )
            if not fresh:
                continue

            bar_range = max(float(breakout["high"]) - float(breakout["low"]), 1e-9)
            body_ratio = (
                abs(float(breakout["close"]) - float(breakout["open"])) / bar_range
            )
            if body_ratio < max(0.0, _env_float("ORB_MIN_BREAKOUT_BODY_PCT", 0.35)):
                continue
            penetration_atr = abs(breakout_close - boundary) / max(breakout_atr, 1e-9)
            volume_ratio = self._volume_ratio_at(rows, index)
            breakout_tolerance = (
                max(0.0, _env_float("ORB_RETEST_TOLERANCE_ATR", 0.15)) * breakout_atr
            )
            momentum_emitted = self._momentum_breakout_confirmed(
                body_ratio, penetration_atr, volume_ratio
            )
            if momentum_emitted:
                return None

            for following in rows[index + 1 : -1]:
                if (
                    self._classify_retest_bar(
                        following,
                        side=side,
                        boundary=boundary,
                        tolerance=breakout_tolerance,
                        strict_retest_wick=strict_retest_wick,
                    )
                    is not None
                ):
                    return None

            return {
                "status": "AWAITING_RETEST",
                "boundary": boundary,
                "breakout_timestamp": breakout_ts,
                "body_ratio": body_ratio,
                "penetration_atr": penetration_atr,
                "volume_ratio": volume_ratio,
                "underlying_atr": breakout_atr,
                "recovered_from_history": True,
            }
        return None

    @staticmethod
    def _side_from_symbol(symbol: str) -> str:
        upper = str(symbol or "").strip().upper()
        if upper.endswith("CE"):
            return "CE"
        if upper.endswith("PE"):
            return "PE"
        return ""

    @staticmethod
    def _classify_retest_bar(
        row: Mapping[str, Any],
        *,
        side: str,
        boundary: float,
        tolerance: float,
        strict_retest_wick: bool = False,
    ) -> str | None:
        """Classify a completed bar; strict intrabar breach is research-only."""
        close = float(row["close"])
        if side == "CE":
            if strict_retest_wick and float(row["low"]) < boundary - tolerance:
                return "INVALIDATED"
            if close < boundary - tolerance:
                return "INVALIDATED"
            if float(row["low"]) <= boundary + tolerance and close >= boundary:
                return "RETESTED"
        else:
            if strict_retest_wick and float(row["high"]) > boundary + tolerance:
                return "INVALIDATED"
            if close > boundary + tolerance:
                return "INVALIDATED"
            if float(row["high"]) >= boundary - tolerance and close <= boundary:
                return "RETESTED"
        return None

    @staticmethod
    def _momentum_breakout_confirmed(
        body_ratio: float, penetration_atr: float, volume_ratio: float
    ) -> bool:
        """Use the same immutable breakout evidence in live and history recovery."""
        return bool(
            _env_bool("ORB_MOMENTUM_BRANCH_ENABLED", True)
            and body_ratio >= _env_float("ORB_MOMENTUM_MIN_BODY_PCT", 0.60)
            and penetration_atr >= _env_float("ORB_MOMENTUM_MIN_PENETRATION_ATR", 0.20)
            and volume_ratio >= _env_float("ORB_MOMENTUM_MIN_VOLUME_RATIO", 1.20)
        )

    def _structural_evidence(
        self,
        *,
        side: str,
        direction: str,
        penetration_atr: float,
        volume_ratio: float,
        opening_range_atr: float,
        indicators: Mapping[str, Any],
    ) -> tuple[bool, list[str], bool, float, float]:
        """Return explicit ORB structural setup evidence."""
        reasons = [
            "underlying_opening_range_complete",
            "fresh_underlying_breakout",
            "breakout_event_confirmed",
        ]
        direction_aligned = direction == side
        if direction_aligned:
            reasons.append("underlying_direction_alignment")
        volume_confirmed = volume_ratio >= _env_float("ORB_VOLUME_CONFIRM_RATIO", 1.2)
        if volume_confirmed:
            reasons.append("underlying_volume_confirmation")
        penetration_confirmed = penetration_atr >= _env_float(
            "ORB_PENETRATION_CONFIRM_ATR", 0.2
        )
        if penetration_confirmed:
            reasons.append("normalized_breakout_penetration")
        slope = _safe_float(indicators.get("futures_vwap_slope"))
        slope_aligned = bool(
            slope is not None
            and ((side == "CE" and slope > 0) or (side == "PE" and slope < 0))
        )
        if slope_aligned:
            reasons.append("futures_vwap_slope_alignment")
        balanced_min = max(0.05, _env_float("ORB_BALANCED_RANGE_MIN_ATR", 0.25))
        balanced_max = max(balanced_min, _env_float("ORB_BALANCED_RANGE_MAX_ATR", 2.0))
        balanced_range = balanced_min <= opening_range_atr <= balanced_max
        if balanced_range:
            reasons.append("balanced_opening_range")
        passed = bool(
            direction_aligned
            and volume_confirmed
            and penetration_confirmed
            and balanced_range
            and slope_aligned
        )
        return passed, reasons, balanced_range, balanced_min, balanced_max

    def _build_signal(
        self,
        *,
        symbol: str,
        side: str,
        current_price: float,
        indicators: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        event: Mapping[str, Any],
        branch: str,
        retest_timestamp: datetime | None,
        strict_retest_wick: bool,
    ) -> EliteSignal | None:
        self.last_structural_failure_reasons = ()
        option_atr = max(
            _safe_float(indicators.get("atr")) or 0.0, current_price * 0.01, 1.0
        )
        max_stop_pct = max(0.5, _env_float("ORB_PREMIUM_STOP_MAX_PCT", 8.0)) / 100.0
        atr_stop = max(0.5, _env_float("ORB_PREMIUM_STOP_ATR_MULT", 0.75) * option_atr)
        premium_stop_distance = min(atr_stop, max(0.5, current_price * max_stop_pct))
        stop_loss = max(0.05, current_price - premium_stop_distance)
        # The minimum tradable stop price may cap the actual risk distance.
        # Reward and metadata must use that distance, not the requested one.
        premium_stop_distance = current_price - stop_loss
        target_rr = max(1.0, _env_float("ORB_TARGET_RR", 1.8))
        target = current_price + premium_stop_distance * target_rr
        if not (0.0 < stop_loss < current_price < target and math.isfinite(target)):
            self._no_vote("orb_invalid_premium_stop_geometry")
            return None

        boundary = float(event["boundary"])
        current_underlying_atr = float(snapshot["atr"])
        event_underlying_atr = _safe_float(event.get("underlying_atr"))
        breakout_underlying_atr = max(
            1.0,
            (
                event_underlying_atr
                if event_underlying_atr is not None
                else current_underlying_atr
            ),
        )
        breakout_penetration_atr = float(event["penetration_atr"])
        event_volume_ratio = _safe_float(event.get("volume_ratio"))
        breakout_volume_ratio = (
            event_volume_ratio
            if event_volume_ratio is not None
            else float(snapshot["volume_ratio"])
        )
        invalidation_buffer = max(
            0.05 * breakout_underlying_atr,
            _env_float("ORB_RETEST_TOLERANCE_ATR", 0.15) * breakout_underlying_atr,
        )
        underlying_invalidation = (
            boundary - invalidation_buffer
            if side == "CE"
            else boundary + invalidation_buffer
        )
        current_underlying = float(snapshot["current"]["close"])
        current_penetration_atr = abs(current_underlying - boundary) / max(
            current_underlying_atr, 1e-9
        )
        opening_range_atr = (
            float(snapshot["orb_high"]) - float(snapshot["orb_low"])
        ) / max(breakout_underlying_atr, 1e-9)
        direction = str(
            indicators.get("underlying_direction_bias")
            or indicators.get("direction_bias")
            or ""
        ).upper()
        (
            setup_pass,
            reasons,
            balanced_range,
            balanced_min,
            balanced_max,
        ) = self._structural_evidence(
            side=side,
            direction=direction,
            penetration_atr=breakout_penetration_atr,
            volume_ratio=breakout_volume_ratio,
            opening_range_atr=opening_range_atr,
            indicators=indicators,
        )
        reasons.append("retest_hold" if branch == "retest" else "momentum_acceptance")
        # Report each independently missing prerequisite. The rejection and
        # trading policy remain unchanged; backtests can attribute the funnel.
        required_reasons = (
            "underlying_direction_alignment",
            "underlying_volume_confirmation",
            "normalized_breakout_penetration",
            "balanced_opening_range",
            "futures_vwap_slope_alignment",
        )
        self.last_structural_failure_reasons = tuple(
            reason for reason in required_reasons if reason not in reasons
        )
        context_fresh = indicators.get("context_fresh") is not False
        if not setup_pass or not context_fresh:
            failed_requirements = self.last_structural_failure_reasons
            if not context_fresh:
                failed_requirements += ("underlying_context_stale",)
            # Explain the first actual breakout/retest rejection with the
            # completed futures evidence. Do not change the admission gate.
            LOGGER.info(
                "ORB_STRUCTURAL_EVIDENCE_REJECTED symbol=%s side=%s underlying=%s "
                "bar_ts=%s failed_requirements=%s volume_ratio=%.4f "
                "penetration_atr=%.4f opening_range_atr=%.4f "
                "range_atr_bounds=(%.4f,%.4f) futures_vwap_slope=%s",
                symbol,
                side,
                snapshot["symbol"],
                snapshot["current_ts"].isoformat(),
                failed_requirements,
                breakout_volume_ratio,
                breakout_penetration_atr,
                opening_range_atr,
                balanced_min,
                balanced_max,
                indicators.get("futures_vwap_slope"),
                extra={
                    "event": "ORB_STRUCTURAL_EVIDENCE_REJECTED",
                    "symbol": symbol,
                    "side": side,
                    "underlying": snapshot["symbol"],
                    "failed_requirements": failed_requirements,
                    "volume_ratio": breakout_volume_ratio,
                    "penetration_atr": breakout_penetration_atr,
                    "opening_range_atr": opening_range_atr,
                    "futures_vwap_slope": indicators.get("futures_vwap_slope"),
                },
            )
            self._no_vote(
                "orb_structural_contract_not_passed"
                if not setup_pass
                else "underlying_context_stale"
            )
            return None

        breakout_ts = event["breakout_timestamp"]
        # Completed-bar excursion records the depth of the retest; it is
        # observable even in the unchanged baseline and is never a live gate.
        retest_excursion_atr: float | None = None
        if branch == "retest":
            excursion_points = (
                boundary - float(snapshot["current"]["low"])
                if side == "CE"
                else float(snapshot["current"]["high"]) - boundary
            )
            retest_excursion_atr = round(
                max(0.0, excursion_points) / breakout_underlying_atr, 4
            )
        source = str(snapshot["source"])
        setup_id = (
            f"orbv2:{snapshot['session_date']}:{snapshot['symbol']}:{side}:"
            f"{breakout_ts.isoformat()}"
        )
        metadata = {
            "strategy": "ORBPro",
            "strategy_name": "ORBPro",
            "role": "trigger",
            "trade_side": side,
            "side": side,
            "contract_side": side,
            "candidate_symbol": symbol,
            "setup_id": setup_id,
            "setup_type": "underlying_opening_range_breakout",
            "signal_domain": "NIFTY_FUTURES",
            "source_domain": "underlying_orb",
            "opening_range_source": source,
            "underlying_symbol": snapshot["symbol"],
            "orb_window_minutes": int(snapshot["orb_minutes"]),
            "opening_range_high": float(snapshot["orb_high"]),
            "opening_range_low": float(snapshot["orb_low"]),
            "opening_range_width_atr": round(opening_range_atr, 4),
            "opening_range_balanced": balanced_range,
            "opening_range_balanced_min_atr": balanced_min,
            "opening_range_balanced_max_atr": balanced_max,
            "opening_range_complete": True,
            "breakout_side": side,
            "breakout_timestamp": breakout_ts.timestamp(),
            "breakout_recovered_from_history": bool(
                event.get("recovered_from_history")
            ),
            "breakout_age_seconds": max(
                0.0,
                (snapshot["current_ts"] - breakout_ts).total_seconds(),
            ),
            "entry_branch": branch,
            "retest_confirmed": branch == "retest",
            "retest_wick_research_guard": strict_retest_wick,
            "underlying_retest_wick_excursion_atr": retest_excursion_atr,
            "retest_timestamp": (
                retest_timestamp.timestamp() if retest_timestamp else None
            ),
            "underlying_atr": breakout_underlying_atr,
            "underlying_breakout_body_pct": round(float(event["body_ratio"]), 4),
            "underlying_volume_ratio": round(breakout_volume_ratio, 4),
            "underlying_penetration_atr": round(breakout_penetration_atr, 4),
            "underlying_current_atr": current_underlying_atr,
            "underlying_current_volume_ratio": round(
                float(snapshot["volume_ratio"]), 4
            ),
            "underlying_current_penetration_atr": round(current_penetration_atr, 4),
            "underlying_atr_basis": snapshot["underlying_atr_basis"],
            "underlying_volume_ratio_basis": snapshot["underlying_volume_ratio_basis"],
            "underlying_entry": current_underlying,
            "underlying_invalidation": underlying_invalidation,
            "premium_stop_distance": premium_stop_distance,
            "premium_target_rr": target_rr,
            "setup_pass": True,
            "requires_runner_execution_validation": True,
            "setup_reasons": reasons,
            "context_fresh": context_fresh,
            "required_data_present": True,
            "stale_data_used": bool(indicators.get("stale_data_used")),
            "direction_bias": side,
            "invalidation_level": stop_loss,
            "latest_bar_ts": snapshot["current_ts"].timestamp(),
            "setup_candle_timestamp": snapshot["current_ts"].timestamp(),
            "rejection_reasons": [],
        }
        LOGGER.info(
            "STRATEGY_EVIDENCE strategy=ORBProV2 side=%s branch=%s "
            "source=%s underlying=%s opening_range_atr=%.3f",
            side,
            branch,
            source,
            snapshot["symbol"],
            opening_range_atr,
        )
        return EliteSignal(
            symbol=symbol,
            signal="BUY",
            confidence=1.0,
            entry_price=current_price,
            stop_loss=stop_loss,
            target=target,
            quantity=self._cfg.quantity or 1,
            strategy_name="ORBPro",
            metadata=metadata,
        )

    def _evaluate_signal(
        self,
        symbol: str,
        indicators: dict[str, Any],
        current_price: float,
        position: Any | None = None,
    ) -> EliteSignal | None:
        del position
        self.last_structural_failure_reasons = ()
        self._no_vote("stale_or_invalid_data")
        if (
            not math.isfinite(current_price)
            or current_price <= 0.05
            or bool(indicators.get("stale_data_used"))
        ):
            return None
        side = self._side_from_symbol(symbol)
        if not side:
            self._no_vote("invalid_option_contract_side")
            return None
        regime = normalize_regime(indicators.get("regime"))
        # A breakout can begin in a confirmed RANGE. Use the same routing
        # contract as StrategyManager; no exception to the canonical risk gate.
        if regime in {
            MarketRegime.RANGE,
            MarketRegime.LOW_ACTIVITY,
        } and not strategy_regime_eligible(
            "ORBPro", regime, symbol=symbol, context=indicators
        ):
            self._no_vote("non_breakout_regime")
            return None

        snapshot = self._underlying_snapshot(indicators)
        if snapshot is None:
            self._no_vote("underlying_orb_not_ready")
            return None
        key = (str(snapshot["session_date"]), str(snapshot["symbol"]), side)
        current_ts = snapshot["current_ts"]
        pending = self._events.get(key)
        if (
            pending is not None
            and pending.get("status") == "CONTRACT_REJECTED"
            and "contract_retry_bar_ts" in pending
            and current_ts > pending["contract_retry_bar_ts"]
        ):
            # No sibling succeeded before the retry bar closed. Attribute the
            # rejection to a failed strike, never to the next bar's candidate.
            pending.pop("contract_retry_bar_ts")
            pending.pop("contract_retry_branch", None)
            transition_setup(
                SetupStage.CONTRACT_REJECTED,
                strategy="ORBPro",
                setup_id=(
                    f"orbv2:{key[0]}:{key[1]}:{side}:"
                    f"{pending['breakout_timestamp'].isoformat()}"
                ),
                symbol=min(pending["contract_rejected_symbols"]),
                side=side,
                reason="orb_invalid_premium_stop_geometry",
            )
        if float(snapshot["minutes_after_range"]) > max(
            1.0, _env_float("ORB_MAX_ENTRY_MINUTES_AFTER_RANGE", 120.0)
        ):
            self._no_vote("orb_entry_window_expired")
            return None

        # Missing completed futures candles can manufacture an apparent
        # breakout or conceal a failed retest. A backfill may restore the
        # current bar without burning its once-per-bar evaluation identity.
        post_range_rows = {
            bar["timestamp"]
            for bar in snapshot["rows"]
            if snapshot["cutoff"] <= bar["timestamp"] <= snapshot["current_ts"]
        }
        elapsed_minutes = int(
            (snapshot["current_ts"] - snapshot["cutoff"]).total_seconds() // 60
        )
        if any(
            snapshot["cutoff"] + timedelta(minutes=minute) not in post_range_rows
            for minute in range(elapsed_minutes + 1)
        ):
            self._no_vote("orb_post_range_data_gap")
            return None

        last_bar = self._last_bar_by_key.get(key)
        contract_retry_branch: str | None = None
        if last_bar is not None and current_ts <= last_bar:
            retry_event = self._events.get(key)
            retry_branch = (
                retry_event.get("contract_retry_branch")
                if isinstance(retry_event, dict)
                and current_ts == last_bar
                and retry_event.get("status") == "CONTRACT_REJECTED"
                and retry_event.get("contract_retry_bar_ts") == current_ts
                and symbol not in retry_event.get("contract_rejected_symbols", ())
                else None
            )
            if retry_branch in {"momentum", "retest"}:
                contract_retry_branch = str(retry_branch)
            else:
                self._no_vote(
                    "orb_bar_already_evaluated"
                    if current_ts == last_bar
                    else "orb_bar_out_of_order"
                )
                return None
        existing_event = self._events.get(key)
        if (
            existing_event is not None
            and current_ts < existing_event["breakout_timestamp"]
        ):
            self._no_vote("orb_bar_out_of_order")
            return None
        direction = str(
            indicators.get("underlying_direction_bias")
            or indicators.get("direction_bias")
            or ""
        ).upper()
        if direction in {"CE", "PE"} and direction != side:
            self._no_vote("underlying_direction_conflict_fail_closed")
            return None
        if direction not in {"CE", "PE"}:
            self._no_vote("underlying_direction_unavailable")
            return None
        # Asynchronous required context can become usable later on this
        # completed bar. Do not consume its identity or invalidate the event.
        if indicators.get("context_fresh") is False:
            self._no_vote("underlying_context_stale")
            return None
        if _safe_float(indicators.get("futures_vwap_slope")) is None:
            self._no_vote("orb_futures_vwap_slope_unavailable")
            return None
        # This ablation is enabled only in offline SHADOW research, never by
        # a flag alone in LIVE/PAPER or in the normal SHADOW baseline.
        strict_retest_wick = os.getenv(
            "EXECUTION_MODE", "SHADOW"
        ).strip().upper() == "SHADOW" and _env_bool(
            "ORB_RESEARCH_STRICT_RETEST_WICK", False
        )
        # Do not burn this bar while asynchronous direction context is unusable.
        self._last_bar_by_key[key] = current_ts

        orb_high = float(snapshot["orb_high"])
        orb_low = float(snapshot["orb_low"])
        underlying_atr = float(snapshot["atr"])
        buffer = max(0.0, _env_float("ORB_BREAKOUT_BUFFER_ATR", 0.05)) * underlying_atr
        previous_close = float(snapshot["previous"]["close"])
        current_bar = snapshot["current"]
        current_close = float(current_bar["close"])

        event = self._events.get(key)
        if contract_retry_branch is not None and event is not None:
            setup_id = (
                f"orbv2:{snapshot['session_date']}:{snapshot['symbol']}:{side}:"
                f"{event['breakout_timestamp'].isoformat()}"
            )
            retry_signal = self._build_signal(
                symbol=symbol,
                side=side,
                current_price=current_price,
                indicators=indicators,
                snapshot=snapshot,
                event=event,
                branch=contract_retry_branch,
                retest_timestamp=(
                    current_ts if contract_retry_branch == "retest" else None
                ),
                strict_retest_wick=strict_retest_wick,
            )
            if retry_signal is None:
                if self._recoverable_structural_context_gap():
                    # Keep the same-bar retry until slope alignment returns.
                    self._no_vote("orb_futures_vwap_slope_not_aligned")
                    return None
                if (
                    getattr(self, "last_no_vote_reason", None)
                    == "orb_invalid_premium_stop_geometry"
                ):
                    event.setdefault("contract_rejected_symbols", set()).add(symbol)
                    return None
                event.pop("contract_retry_bar_ts", None)
                event.pop("contract_retry_branch", None)
                self._reject_unemitted_signal(
                    event,
                    setup_id=setup_id,
                    symbol=symbol,
                    side=side,
                )
                return None
            event.pop("contract_retry_bar_ts", None)
            event.pop("contract_retry_branch", None)
            event["status"] = "AWAITING_RETEST"
            return retry_signal
        if event is not None and event.get("status") in {
            "EMITTED",
            "INVALIDATED",
            "EXPIRED",
            "CONTRACT_REJECTED",
            "CONTEXT_VETOED",
        }:
            event.pop("contract_retry_bar_ts", None)
            event.pop("contract_retry_branch", None)
            # A completed return inside the opening range releases this
            # terminal event even if option evaluation skipped that bar.
            # Start after the prior evaluation and original breakout; never
            # reuse an earlier reset or a future bar to replay the same event.
            reset_after = max(
                last_bar or event["breakout_timestamp"], event["breakout_timestamp"]
            )
            back_inside = any(
                reset_after < bar["timestamp"] <= current_ts
                and (
                    float(bar["close"]) <= orb_high
                    if side == "CE"
                    else float(bar["close"]) >= orb_low
                )
                for bar in snapshot["rows"]
            )
            if back_inside:
                self._events.pop(key, None)
                event = None
            else:
                self._no_vote(
                    "orb_event_already_emitted"
                    if event.get("status") == "EMITTED"
                    else "orb_event_inactive"
                )
                return None

        if event is None:
            event = self._recover_unconfirmed_breakout(
                snapshot,
                side=side,
                strict_retest_wick=strict_retest_wick,
            )
            if event is not None:
                self._events[key] = event

        if event is not None:
            breakout_ts = event["breakout_timestamp"]
            max_age = max(60.0, _env_float("ORB_BREAKOUT_MAX_AGE_SECONDS", 600.0))
            boundary = float(event["boundary"])
            event_underlying_atr = _safe_float(event.get("underlying_atr"))
            event_atr = max(
                1.0,
                (
                    event_underlying_atr
                    if event_underlying_atr is not None
                    else underlying_atr
                ),
            )
            event_tolerance = (
                max(0.0, _env_float("ORB_RETEST_TOLERANCE_ATR", 0.15)) * event_atr
            )
            setup_id = (
                f"orbv2:{snapshot['session_date']}:{snapshot['symbol']}:{side}:"
                f"{breakout_ts.isoformat()}"
            )

            # Follow the completed-bar clock, not the option evaluation clock.
            # An observed prior expiry, invalidation or missed first retest
            # must terminate the old event in chronological order.
            terminal_at = None
            terminal_reason = ""
            terminal_stage = SetupStage.EXPIRED
            for following in snapshot["rows"]:
                following_ts = following["timestamp"]
                if not breakout_ts < following_ts < current_ts:
                    continue
                if (following_ts - breakout_ts).total_seconds() > max_age:
                    terminal_at = following_ts
                    terminal_reason = "orb_breakout_expired"
                    break
                resolution = self._classify_retest_bar(
                    following,
                    side=side,
                    boundary=boundary,
                    tolerance=event_tolerance,
                    strict_retest_wick=strict_retest_wick,
                )
                if resolution == "INVALIDATED":
                    terminal_at = following_ts
                    terminal_reason = "orb_breakout_invalidated"
                    terminal_stage = SetupStage.INVALIDATED
                    break
                if resolution == "RETESTED":
                    terminal_at = following_ts
                    terminal_reason = "orb_retest_missed"
                    break
            if (
                terminal_at is None
                and (current_ts - breakout_ts).total_seconds() > max_age
            ):
                terminal_at = current_ts
                terminal_reason = "orb_breakout_expired"

            if terminal_at is not None:
                event["status"] = terminal_stage.value
                transition_setup(
                    terminal_stage,
                    strategy="ORBPro",
                    setup_id=setup_id,
                    symbol=symbol,
                    side=side,
                    reason=terminal_reason,
                )
                # A fully resolved old event is never replayed. A genuine
                # completed inside-range reset can, however, release it for
                # a distinct current breakout. A missed retest requires a
                # later reset, not the retest itself.
                previous_ts = snapshot["previous"]["timestamp"]
                previous_inside = (
                    previous_close <= boundary
                    if side == "CE"
                    else previous_close >= boundary
                )
                current_inside = (
                    current_close <= boundary
                    if side == "CE"
                    else current_close >= boundary
                )
                reset_before_breakout = (
                    (
                        previous_ts > terminal_at
                        if terminal_reason == "orb_retest_missed"
                        else previous_ts >= terminal_at
                    )
                    and previous_inside
                    and (
                        current_close > boundary + buffer
                        if side == "CE"
                        else current_close < boundary - buffer
                    )
                )
                if reset_before_breakout:
                    self._events.pop(key, None)
                    event = None
                else:
                    if current_inside:
                        self._events.pop(key, None)
                    self._no_vote(terminal_reason)
                    return None

        if event is None:
            boundary = orb_high if side == "CE" else orb_low
            fresh_breakout = (
                previous_close <= boundary + buffer
                and current_close > boundary + buffer
                if side == "CE"
                else previous_close >= boundary - buffer
                and current_close < boundary - buffer
            )
            if not fresh_breakout:
                self._no_vote("no_fresh_underlying_breakout")
                return None

            body_ratio = float(snapshot["body_ratio"])
            if body_ratio < max(0.0, _env_float("ORB_MIN_BREAKOUT_BODY_PCT", 0.35)):
                self._no_vote("wick_only_underlying_breakout")
                return None
            penetration_atr = abs(current_close - boundary) / max(underlying_atr, 1e-9)
            volume_ratio = float(snapshot["volume_ratio"])
            event = {
                "status": "AWAITING_RETEST",
                "boundary": boundary,
                "breakout_timestamp": current_ts,
                "body_ratio": body_ratio,
                "penetration_atr": penetration_atr,
                "volume_ratio": volume_ratio,
                "underlying_atr": underlying_atr,
            }
            self._events[key] = event

            momentum_confirmed = self._momentum_breakout_confirmed(
                body_ratio, penetration_atr, volume_ratio
            )
            setup_id = (
                f"orbv2:{snapshot['session_date']}:{snapshot['symbol']}:{side}:"
                f"{current_ts.isoformat()}"
            )
            transition_setup(
                SetupStage.ARMED,
                strategy="ORBPro",
                setup_id=setup_id,
                symbol=symbol,
                side=side,
                reason="underlying_breakout",
            )
            if momentum_confirmed:
                transition_setup(
                    SetupStage.CONFIRMING,
                    strategy="ORBPro",
                    setup_id=setup_id,
                    symbol=symbol,
                    side=side,
                    reason="orb_momentum_confirmation",
                )
                signal = self._build_signal(
                    symbol=symbol,
                    side=side,
                    current_price=current_price,
                    indicators=indicators,
                    snapshot=snapshot,
                    event=event,
                    branch="momentum",
                    retest_timestamp=None,
                    strict_retest_wick=strict_retest_wick,
                )
                if signal is None:
                    if self._recoverable_structural_context_gap():
                        # Keep this completed-bar event awaiting a future causal
                        # retest; never re-emit same-bar momentum on recovery.
                        if last_bar is None:
                            self._last_bar_by_key.pop(key, None)
                        else:
                            self._last_bar_by_key[key] = last_bar
                        self._no_vote("orb_futures_vwap_slope_not_aligned")
                        return None
                    if (
                        getattr(self, "last_no_vote_reason", None)
                        == "orb_invalid_premium_stop_geometry"
                    ):
                        event.setdefault("contract_rejected_symbols", set()).add(symbol)
                        event["contract_retry_bar_ts"] = current_ts
                        event["contract_retry_branch"] = "momentum"
                    self._reject_unemitted_signal(
                        event,
                        setup_id=setup_id,
                        symbol=symbol,
                        side=side,
                    )
                    return None
                return signal
            transition_setup(
                SetupStage.CONFIRMING,
                strategy="ORBPro",
                setup_id=setup_id,
                symbol=symbol,
                side=side,
                reason="awaiting_orb_retest",
            )
            self._no_vote("awaiting_orb_retest")
            return None

        current_resolution = self._classify_retest_bar(
            current_bar,
            side=side,
            boundary=boundary,
            tolerance=event_tolerance,
            strict_retest_wick=strict_retest_wick,
        )
        invalidated = current_resolution == "INVALIDATED"
        retest = current_ts > breakout_ts and current_resolution == "RETESTED"
        if invalidated:
            event["status"] = "INVALIDATED"
            # An invalidating return inside the range releases this event;
            # only a later, fresh crossing can form another breakout.
            self._events.pop(key, None)
            transition_setup(
                SetupStage.INVALIDATED,
                strategy="ORBPro",
                setup_id=setup_id,
                symbol=symbol,
                side=side,
                reason="orb_breakout_invalidated",
            )
            self._no_vote("orb_breakout_invalidated")
            return None
        if not retest:
            self._no_vote("awaiting_orb_retest")
            return None

        signal = self._build_signal(
            symbol=symbol,
            side=side,
            current_price=current_price,
            indicators=indicators,
            snapshot=snapshot,
            event=event,
            branch="retest",
            retest_timestamp=current_ts,
            strict_retest_wick=strict_retest_wick,
        )
        if signal is None:
            if self._recoverable_structural_context_gap():
                # Recheck only this same completed retest bar as asynchronous
                # context arrives; never replay the retest on a later bar.
                if last_bar is None:
                    self._last_bar_by_key.pop(key, None)
                else:
                    self._last_bar_by_key[key] = last_bar
                self._no_vote("orb_futures_vwap_slope_not_aligned")
                return None
            if (
                getattr(self, "last_no_vote_reason", None)
                == "orb_invalid_premium_stop_geometry"
            ):
                event.setdefault("contract_rejected_symbols", set()).add(symbol)
                event["contract_retry_bar_ts"] = current_ts
                event["contract_retry_branch"] = "retest"
            self._reject_unemitted_signal(
                event,
                setup_id=setup_id,
                symbol=symbol,
                side=side,
            )
            return None
        return signal


__all__ = ["ORBProStrategy"]
