"""Underlying-led SMC liquidity-sweep, reclaim and displacement strategy.

Runtime role: discover causal futures-based structural setups for tradable
options and emit candidates only when directional, temporal and local
confirmation conditions hold. Safety boundary: manager enrichment must
timestamp every live local indicator used to corroborate the sweep;
StrategyManager and the live-safety guard independently own final admission.
Live sweep age includes elapsed decision time even without a quote timestamp.
Live history recovery excludes expired sweeps before assigning the current bar.
A trend sweep needs distinct volume, timed structure, or retest/reclaim proof;
price displacement alone is not sufficient.
Recovered sweeps enter the same lifecycle as newly observed sweeps.
Expiry and invalidation close the shared SETUP_LIFECYCLE record immediately so
a later basket rotation cannot relabel a dead setup as contract-rotated.
A completed post-sweep close through the extreme invalidates the setup even
when candidate evaluation skipped that candle. Pre-entry premium invalidation
retires only the breaching option contract while preserving the shared
underlying sweep (with its original age and invalidation) for sibling strikes.

Attested context-only evaluation requires independent sweep corroboration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import os
import time
from typing import Any, Mapping

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.execution.readiness import HistoryReadinessPolicy
from nifty_scalper_bot.strategies.elite_strategies.base_elite import (
    EliteSignal,
    EliteStrategy,
)
from nifty_scalper_bot.strategies.elite_strategies.config_models import (
    SMCStrategyConfig,
)
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage, transition_setup
from nifty_scalper_bot.strategies.smc_entry_quality import assess_smc_entry_extension
from nifty_scalper_bot.strategies.runtime_context_contract import (
    resolve_context_age_seconds,
)
from nifty_scalper_bot.utils.logging import get_logger, log_throttled

LOGGER = get_logger(__name__)


def _safe_history_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_not_none(*values: int | None) -> int | None:
    return next((value for value in values if value is not None), None)


def safe_float_env(name: str, default: float) -> float:
    from nifty_scalper_bot.config.env_utils import parse_float_env

    return parse_float_env(os.getenv(name), default)


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(float(os.getenv(name, str(default)) or default)))
    except (TypeError, ValueError):
        return max(minimum, int(default))


def _coerce_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, (int, float)):
        number = float(value)
        if number > 10_000_000_000:
            number /= 1000.0
        result = datetime.fromtimestamp(number, tz=timezone.utc)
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


class SMCStrategy(EliteStrategy):
    """Underlying-led liquidity sweep/reclaim trigger for selected NIFTY options.

    The executable symbol remains the selected option. NIFTY futures are the
    primary market-structure source, with spot as a context-only fallback.
    Option-premium structure may add confirmation but cannot manufacture a
    liquidity sweep in LIVE trading.
    """

    # Only a small option history is needed for premium/quality context. The
    # SMC-specific 30-bar requirement is enforced on the underlying structure
    # source inside _underlying_snapshot.
    MIN_BARS_REQUIRED = 5
    ROLE = "trigger"
    TRIGGER_KEY = "smc_liquidity_v2"

    def __init__(self, config: SMCStrategyConfig, indicator_engine: Any) -> None:
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        self._events: dict[tuple[str, str], dict[str, Any]] = {}
        self._last_emitted_bar: dict[tuple[str, str], datetime] = {}
        self.last_sweep_diagnostics: dict[str, Any] = {}

    def get_required_indicators(self) -> set[str]:
        return {
            "high",
            "low",
            "close",
            "open",
            "atr",
            "direction_bias",
            "underlying_direction_bias",
            "regime",
            "market_regime",
            "bos_confirmed",
            "choch_confirmed",
            "retest_confirmed",
            "premium_reclaim",
            "spread_pct",
            "tradable_quote",
            "quote_depth_valid",
            "stale_data_used",
            "futures_symbol",
            "spot_symbol",
        }

    def _read_completed_bars(self, symbol: str) -> list[dict[str, Any]]:
        engine = self._indicator_engine
        if engine is None or not symbol or not hasattr(engine, "get_history"):
            return []
        try:
            rows = engine.get_history(symbol, field="bars")
        except TypeError:
            rows = engine.get_history(symbol)
        except Exception:
            return []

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
        distinct: list[dict[str, Any]] = []
        for row in completed:
            if distinct and row["timestamp"] == distinct[-1]["timestamp"]:
                # Replayed/retransmitted candles cannot increase structural
                # warm-up, pivot density, ATR or relative-volume sample size.
                # Contradictory finalized OHLCV is untrusted, not an alternate
                # market-structure observation.
                if row != distinct[-1]:
                    return []
                continue
            distinct.append(row)
        return distinct

    @staticmethod
    def _atr(rows: list[dict[str, Any]], period: int = 14) -> float:
        if not rows:
            return 1.0
        sample = rows[-max(2, period + 1) :]
        true_ranges: list[float] = []
        previous_close: float | None = None
        for row in sample:
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            true_range = high - low
            if previous_close is not None:
                true_range = max(
                    true_range,
                    abs(high - previous_close),
                    abs(low - previous_close),
                )
            true_ranges.append(max(0.0, true_range))
            previous_close = close
        selected = true_ranges[-period:]
        average = sum(selected) / len(selected) if selected else 0.0
        return max(1.0, average)

    @staticmethod
    def _volume_ratio(rows: list[dict[str, Any]]) -> float:
        if not rows:
            return 0.0
        current = float(rows[-1].get("volume") or 0.0)
        prior = [
            float(row.get("volume") or 0.0)
            for row in rows[-21:-1]
            if float(row.get("volume") or 0.0) > 0.0
        ]
        if current <= 0 or not prior:
            return 0.0
        average = sum(prior) / len(prior)
        return current / average if average > 0 else 0.0

    @staticmethod
    def _confirmed_pivot_candidates(
        rows: list[dict[str, Any]], *, strength: int, lookback: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return look-ahead-safe confirmed pivot candidates before the current bar."""
        if len(rows) < (strength * 2) + 2:
            return [], []
        history = rows[:-1]
        start = max(strength, len(history) - max(lookback, strength * 2 + 1))
        stop = len(history) - strength
        lows: list[dict[str, Any]] = []
        highs: list[dict[str, Any]] = []

        for index in range(start, stop):
            left = history[index - strength : index]
            right = history[index + 1 : index + 1 + strength]
            if len(left) < strength or len(right) < strength:
                continue
            row = history[index]
            low = float(row["low"])
            high = float(row["high"])
            neighbor_lows = [float(item["low"]) for item in (*left, *right)]
            neighbor_highs = [float(item["high"]) for item in (*left, *right)]
            if low <= min(neighbor_lows) and low < max(neighbor_lows):
                lows.append({**row, "_pivot_index": index})
            if high >= max(neighbor_highs) and high > min(neighbor_highs):
                highs.append({**row, "_pivot_index": index})
        return lows, highs

    def _sweep_geometry_limits(self, atr: float) -> dict[str, float]:
        """Return the single SMC sweep/reclaim geometry contract."""
        atr = max(1.0, float(atr))
        min_sweep_atr = max(0.0, safe_float_env("SMC_MIN_SWEEP_ATR", 0.08))
        max_sweep_atr = max(
            min_sweep_atr,
            safe_float_env("SMC_MAX_SWEEP_ATR", 0.75),
        )
        reclaim_buffer_atr = max(
            0.0,
            safe_float_env("SMC_RECLAIM_BUFFER_ATR", 0.03),
        )
        configured_cap = max(0.05, float(self._cfg.sweep_distance_points or 0.05))
        return {
            "atr": atr,
            "min_sweep_atr": min_sweep_atr,
            "max_sweep_atr": max_sweep_atr,
            "reclaim_buffer_atr": reclaim_buffer_atr,
            "configured_cap": configured_cap,
            "effective_min": max(0.05, min(configured_cap, atr * min_sweep_atr)),
            "max_depth": atr * max_sweep_atr,
            "reclaim_buffer": atr * reclaim_buffer_atr,
        }

    def _rank_liquidity_pivots(
        self,
        rows: list[dict[str, Any]],
        *,
        strength: int,
        lookback: int,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Prefer visible multi-touch/major levels among those the current bar tests."""
        lows, highs = self._confirmed_pivot_candidates(
            rows, strength=strength, lookback=lookback
        )
        major_strength = max(4, strength + 1)
        major_lows, major_highs = self._confirmed_pivot_candidates(
            rows,
            strength=major_strength,
            lookback=max(lookback, (major_strength * 2) + 1),
        )
        major_low_indexes = {
            int(item["_pivot_index"]) for item in major_lows if "_pivot_index" in item
        }
        major_high_indexes = {
            int(item["_pivot_index"]) for item in major_highs if "_pivot_index" in item
        }
        atr = self._atr(rows)
        limits = self._sweep_geometry_limits(atr)
        equal_tolerance = max(0.05, atr * 0.08)
        current = rows[-1]

        def _select(
            candidates: list[dict[str, Any]],
            *,
            level_key: str,
            major_indexes: set[int],
            is_low: bool,
        ) -> dict[str, Any] | None:
            if not candidates:
                return None
            enriched: list[dict[str, Any]] = []
            for candidate in candidates:
                level = float(candidate[level_key])
                touches = sum(
                    1
                    for other in candidates
                    if abs(float(other[level_key]) - level) <= equal_tolerance
                )
                index = int(candidate["_pivot_index"])
                major = index in major_indexes
                equal_cluster = touches >= 2
                kind = (
                    f"equal_{'low' if is_low else 'high'}"
                    if equal_cluster
                    else (
                        f"major_swing_{'low' if is_low else 'high'}"
                        if major
                        else f"swing_{'low' if is_low else 'high'}"
                    )
                )
                priority = 3 if equal_cluster else (2 if major else 1)
                enriched.append(
                    {
                        **candidate,
                        "liquidity_level_type": kind,
                        "liquidity_touch_count": touches,
                        "liquidity_level_priority": priority,
                        "liquidity_level_age_bars": max(1, len(rows) - 1 - index),
                        "liquidity_major_pivot": major,
                    }
                )

            tested: list[dict[str, Any]] = []
            valid_tested: list[dict[str, Any]] = []
            for item in enriched:
                level = float(item[level_key])
                breached = (
                    float(current["low"]) < level
                    if is_low
                    else float(current["high"]) > level
                )
                if not breached:
                    continue
                depth = (
                    level - float(current["low"])
                    if is_low
                    else float(current["high"]) - level
                )
                reclaim = (
                    float(current["close"]) - level
                    if is_low
                    else level - float(current["close"])
                )
                tested.append(item)
                if (
                    depth >= limits["effective_min"]
                    and depth <= limits["max_depth"]
                    and reclaim >= limits["reclaim_buffer"]
                ):
                    valid_tested.append(item)

            # A distant visible level that was decisively broken must not mask
            # a nearer level with valid sweep/reclaim geometry. If no tested
            # level is valid, diagnose the nearest breach instead of allowing
            # significance ranking to change shallow/deep failure semantics.
            if valid_tested:
                return max(
                    valid_tested,
                    key=lambda item: (
                        int(item["liquidity_level_priority"]),
                        int(item["liquidity_touch_count"]),
                        -int(item["liquidity_level_age_bars"]),
                    ),
                )
            if tested:
                return min(
                    tested,
                    key=lambda item: (
                        (
                            float(item[level_key]) - float(current["low"])
                            if is_low
                            else float(current["high"]) - float(item[level_key])
                        ),
                        -int(item["liquidity_level_priority"]),
                        int(item["liquidity_level_age_bars"]),
                    ),
                )
            return max(
                enriched,
                key=lambda item: (
                    int(item["liquidity_level_priority"]),
                    int(item["liquidity_touch_count"]),
                    -int(item["liquidity_level_age_bars"]),
                ),
            )

        return (
            _select(
                lows,
                level_key="low",
                major_indexes=major_low_indexes,
                is_low=True,
            ),
            _select(
                highs,
                level_key="high",
                major_indexes=major_high_indexes,
                is_low=False,
            ),
        )

    def _latest_confirmed_pivots(
        self, rows: list[dict[str, Any]], *, strength: int, lookback: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return the highest-significance confirmed liquidity levels in play."""
        return self._rank_liquidity_pivots(
            rows,
            strength=strength,
            lookback=lookback,
        )

    def _underlying_snapshot(
        self, indicators: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        required = max(10, int(HistoryReadinessPolicy.from_env().smc_min_bars))
        strength = _env_int("SMC_PIVOT_STRENGTH", 2)
        lookback = _env_int("SMC_PIVOT_LOOKBACK", 30, minimum=(strength * 2) + 1)
        candidates = (
            (str(indicators.get("futures_symbol") or "").strip(), "futures"),
            (str(indicators.get("spot_symbol") or "").strip(), "spot_fallback"),
        )
        raw_option_anchor = (
            indicators.get("latest_bar_ts")
            or indicators.get("bar_timestamp")
            or indicators.get("setup_candle_timestamp")
        )
        option_anchor = _coerce_datetime(raw_option_anchor)
        # An explicitly malformed option clock cannot be treated as missing:
        # doing so would allow the latest futures bar to authorize past votes.
        if raw_option_anchor not in (None, "") and option_anchor is None:
            return None
        max_lag_seconds = max(
            60.0,
            safe_float_env("SMC_UNDERLYING_MAX_LAG_SECONDS", 120.0),
        )

        for underlying_symbol, source in candidates:
            if not underlying_symbol:
                continue
            rows = self._read_completed_bars(underlying_symbol)
            if option_anchor is not None:
                # Both the latest candle AND pivot/ATR/volume history must be
                # causal relative to the selected option's completed bar.
                # A futures feed ahead of that bar must not hide earlier valid
                # completed futures context or supply future confirmations.
                rows = [row for row in rows if row["timestamp"] <= option_anchor]
            if len(rows) < required:
                continue
            current = rows[-1]
            current_ts = current["timestamp"]
            if option_anchor is not None:
                lag_seconds = (option_anchor - current_ts).total_seconds()
                if lag_seconds < 0 or lag_seconds > max_lag_seconds:
                    continue
            pivot_low, pivot_high = self._latest_confirmed_pivots(
                rows, strength=strength, lookback=lookback
            )
            return {
                "source": source,
                "symbol": underlying_symbol,
                "rows": rows,
                "current": current,
                "current_ts": current_ts,
                "atr": self._atr(rows),
                "volume_ratio": self._volume_ratio(rows),
                "pivot_low": pivot_low,
                "pivot_high": pivot_high,
                "history_count": len(rows),
            }

        # Backward-compatible diagnostic/replay path only. It is deliberately
        # unavailable in LIVE, so option-premium OHLC can never become the
        # authoritative SMC structure source.
        execution_mode = str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").upper()
        source_symbol = str(indicators.get("source_symbol") or "").strip()
        source_upper = source_symbol.upper()
        explicit_underlying = bool(
            source_symbol
            and not source_upper.endswith(("CE", "PE"))
            and (
                source_upper.startswith("NSE:")
                or "FUT" in source_upper
                or str(indicators.get("history_domain_used") or "").lower()
                in {"spot", "underlying"}
            )
        )
        if execution_mode != "LIVE" and explicit_underlying:
            current_ts = option_anchor or datetime.now(timezone.utc).replace(
                microsecond=0
            )
            current = {
                "timestamp": current_ts,
                "open": float(indicators.get("open") or 0.0),
                "high": float(indicators.get("high") or 0.0),
                "low": float(indicators.get("low") or 0.0),
                "close": float(indicators.get("close") or 0.0),
                "volume": float(indicators.get("volume") or 0.0),
            }
            pivot_low_value = _safe_float(
                indicators.get("prior_swing_low")
                if indicators.get("prior_swing_low") is not None
                else indicators.get("swing_low")
            )
            pivot_high_value = _safe_float(
                indicators.get("prior_swing_high")
                if indicators.get("prior_swing_high") is not None
                else indicators.get("swing_high")
            )
            pivot_low = (
                {"timestamp": current_ts, "low": pivot_low_value}
                if pivot_low_value is not None
                else None
            )
            pivot_high = (
                {"timestamp": current_ts, "high": pivot_high_value}
                if pivot_high_value is not None
                else None
            )
            if (
                min(
                    float(current["open"]),
                    float(current["high"]),
                    float(current["low"]),
                    float(current["close"]),
                )
                > 0
            ):
                return {
                    "source": "legacy_shadow_underlying_payload",
                    "symbol": source_symbol,
                    "rows": [current],
                    "current": current,
                    "current_ts": current_ts,
                    "atr": max(
                        1.0,
                        float(
                            indicators.get("underlying_atr")
                            or indicators.get("atr")
                            or 1.0
                        ),
                    ),
                    "volume_ratio": float(indicators.get("volume_spike_ratio") or 0.0),
                    "pivot_low": pivot_low,
                    "pivot_high": pivot_high,
                    "history_count": int(
                        indicators.get("underlying_history_count") or 0
                    ),
                }
        return None

    def _sweep_diagnostics(
        self, snapshot: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        current = snapshot["current"]
        limits = self._sweep_geometry_limits(float(snapshot["atr"]))
        atr = limits["atr"]
        min_sweep_atr = limits["min_sweep_atr"]
        max_sweep_atr = limits["max_sweep_atr"]
        reclaim_buffer_atr = limits["reclaim_buffer_atr"]
        configured_cap = limits["configured_cap"]
        effective_min = limits["effective_min"]
        reclaim_buffer = limits["reclaim_buffer"]

        def _diagnose(
            pivot: Any,
            *,
            level_key: str,
            bullish: bool,
        ) -> dict[str, Any]:
            if not isinstance(pivot, Mapping) or pivot.get(level_key) is None:
                return {"exists": False, "valid": False, "reason": "missing_pivot"}
            level = float(pivot[level_key])
            depth = (
                level - float(current["low"])
                if bullish
                else float(current["high"]) - level
            )
            reclaim = (
                float(current["close"]) - level
                if bullish
                else level - float(current["close"])
            )
            return {
                "exists": depth > 0,
                "valid": bool(
                    depth >= effective_min
                    and depth <= atr * max_sweep_atr
                    and reclaim >= reclaim_buffer
                ),
                "level": level,
                "depth_points": max(0.0, depth),
                "depth_atr": max(0.0, depth) / atr,
                "reclaim_points": reclaim,
                "reclaim_atr": reclaim / atr,
                "too_shallow": bool(0 < depth < effective_min),
                "too_deep": bool(depth > atr * max_sweep_atr),
                "reclaim_failed": bool(depth > 0 and reclaim < reclaim_buffer),
                "liquidity_level_type": str(
                    pivot.get("liquidity_level_type") or f"swing_{level_key}"
                ),
                "liquidity_touch_count": int(pivot.get("liquidity_touch_count") or 1),
                "liquidity_level_priority": int(
                    pivot.get("liquidity_level_priority") or 1
                ),
                "liquidity_level_age_bars": int(
                    pivot.get("liquidity_level_age_bars") or 0
                ),
                "liquidity_major_pivot": bool(pivot.get("liquidity_major_pivot")),
            }

        bullish = _diagnose(
            snapshot.get("pivot_low"),
            level_key="low",
            bullish=True,
        )
        bearish = _diagnose(
            snapshot.get("pivot_high"),
            level_key="high",
            bullish=False,
        )

        self.last_sweep_diagnostics = {
            "effective_min_sweep_points": effective_min,
            "min_sweep_atr": min_sweep_atr,
            "max_sweep_atr": max_sweep_atr,
            "reclaim_buffer_atr": reclaim_buffer_atr,
            "configured_sweep_distance_points": configured_cap,
            "underlying_atr": atr,
            "bullish": dict(bullish),
            "bearish": dict(bearish),
        }
        return bullish, bearish

    def _build_sweep_event(
        self,
        snapshot: Mapping[str, Any],
        side: str,
        desired: Mapping[str, Any],
        *,
        recovered_from_history: bool = False,
    ) -> dict[str, Any]:
        """Build the canonical persisted SMC sweep-state payload."""
        current = snapshot["current"]
        volume_ratio = float(snapshot["volume_ratio"])
        volume_threshold = max(0.0, float(self._cfg.volume_spike_mult or 0.0))
        volume_confirmation = bool(
            volume_threshold > 0 and volume_ratio >= volume_threshold
        )
        sweep_extreme = (
            float(current["low"]) if side == "CE" else float(current["high"])
        )
        return {
            "side": side,
            "sweep_ts": snapshot["current_ts"],
            "sweep_level": float(desired["level"]),
            "sweep_extreme": sweep_extreme,
            "sweep_bar_high": float(current["high"]),
            "sweep_bar_low": float(current["low"]),
            "depth_points": float(desired["depth_points"]),
            "depth_atr": float(desired["depth_atr"]),
            "reclaim_points": float(desired["reclaim_points"]),
            "reclaim_atr": float(desired["reclaim_atr"]),
            "volume_ratio": volume_ratio,
            "volume_confirmation": volume_confirmation,
            "effective_min_sweep_points": float(
                self.last_sweep_diagnostics["effective_min_sweep_points"]
            ),
            "liquidity_level_type": str(desired.get("liquidity_level_type") or "swing"),
            "liquidity_touch_count": int(desired.get("liquidity_touch_count") or 1),
            "liquidity_level_priority": int(
                desired.get("liquidity_level_priority") or 1
            ),
            "liquidity_level_age_bars": int(
                desired.get("liquidity_level_age_bars") or 0
            ),
            "liquidity_major_pivot": bool(desired.get("liquidity_major_pivot")),
            "recovered_from_history": bool(recovered_from_history),
        }

    @staticmethod
    def _setup_id(underlying_symbol: str, side: str, sweep_ts: datetime) -> str:
        return f"smcv2:{underlying_symbol}:{side}:{sweep_ts.isoformat()}"

    def _record_sweep_start(
        self,
        event_key: tuple[str, str],
        sweep_ts: datetime,
        symbol: str,
        *,
        recovered: bool,
    ) -> None:
        """Record one shared sweep before any contract confirmation."""
        underlying_symbol, side = event_key
        setup_id = self._setup_id(underlying_symbol, side, sweep_ts)
        reason = "smc_recovered_sweep" if recovered else "underlying_liquidity_sweep"
        for stage, detail in (
            (SetupStage.ARMED, reason),
            (SetupStage.CONFIRMING, "smc_awaiting_confirmation"),
        ):
            transition_setup(
                stage,
                strategy="SMC",
                setup_id=setup_id,
                symbol=symbol,
                side=side,
                reason=detail,
            )

    def _terminalize_setup(
        self,
        event_key: tuple[str, str],
        event: Mapping[str, Any],
        *,
        symbol: str,
        stage: SetupStage,
        reason: str,
    ) -> None:
        """Close SETUP_LIFECYCLE when a native SMC event is expired or invalidated."""
        sweep_ts = event.get("sweep_ts")
        if not isinstance(sweep_ts, datetime):
            return
        underlying_symbol, side = event_key
        transition_setup(
            stage,
            strategy="SMC",
            setup_id=self._setup_id(underlying_symbol, side, sweep_ts),
            symbol=symbol,
            side=side,
            reason=reason,
        )

    def notify_entry_accepted(self, side: str, *, setup_id: str | None = None) -> None:
        """Consume only the exact SMC setup whose entry reached broker acceptance."""
        resolved_side = str(side or "").strip().upper()
        resolved_setup_id = str(setup_id or "").strip()
        if resolved_side not in {"CE", "PE"} or not resolved_setup_id:
            return
        for event_key, event in tuple(self._events.items()):
            underlying_symbol, event_side = event_key
            if event_side != resolved_side:
                continue
            event_setup_id = self._setup_id(
                underlying_symbol,
                event_side,
                event["sweep_ts"],
            )
            if event_setup_id != resolved_setup_id:
                continue
            self._events.pop(event_key, None)
            confirmation_ts = event.get("confirmation_ts")
            if isinstance(confirmation_ts, datetime):
                self._last_emitted_bar[event_key] = confirmation_ts
            return

    def notify_entry_rejected(
        self,
        side: str,
        *,
        setup_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Require a later completed-bar confirmation after capacity rejection."""
        if str(reason or "").strip() != "no_affordable_execution_candidate":
            return
        resolved_side = str(side or "").strip().upper()
        resolved_setup_id = str(setup_id or "").strip()
        if resolved_side not in {"CE", "PE"} or not resolved_setup_id:
            return
        for event_key, event in self._events.items():
            underlying_symbol, event_side = event_key
            if event_side != resolved_side:
                continue
            event_setup_id = self._setup_id(
                underlying_symbol,
                event_side,
                event["sweep_ts"],
            )
            if event_setup_id != resolved_setup_id:
                continue
            confirmation_ts = event.get("confirmation_ts")
            if isinstance(confirmation_ts, datetime):
                event["retry_after_confirmation_ts"] = confirmation_ts
            return

    def _bar_terminates_event(
        self,
        rows: list[dict[str, Any]],
        index: int,
        event: Mapping[str, Any],
    ) -> bool:
        """Return whether one completed bar invalidates or confirms an SMC event."""
        row = rows[index]
        side = str(event["side"])
        close = float(row["close"])
        extreme = float(event["sweep_extreme"])
        if (side == "CE" and close <= extreme) or (side == "PE" and close >= extreme):
            return True

        atr = max(1.0, self._atr(rows[: index + 1]))
        body = abs(close - float(row["open"]))
        displacement_min = max(
            0.05,
            safe_float_env("SMC_CONFIRMATION_DISPLACEMENT_ATR", 0.25),
        )
        price_confirmation = (
            close > float(event["sweep_bar_high"])
            if side == "CE"
            else close < float(event["sweep_bar_low"])
        )
        return bool(price_confirmation and (body / atr) >= displacement_min)

    def _recover_recent_sweep_event(
        self,
        snapshot: Mapping[str, Any],
        contract_side: str,
        *,
        max_age_minutes: float,
        observed_epoch: float,
    ) -> dict[str, Any] | None:
        """Replay the bounded completed-bar SMC lifecycle after state loss.

        Recovery follows the same one-event-at-a-time semantics as uninterrupted
        runtime. A bar used to expire, invalidate, or confirm an active setup
        cannot simultaneously arm a new recovered setup.
        """
        rows = [
            dict(row) for row in snapshot.get("rows", []) if isinstance(row, Mapping)
        ]
        if len(rows) < 2 or contract_side not in {"CE", "PE"}:
            return None

        current_ts = snapshot["current_ts"]
        recovery_bars = min(_env_int("SMC_RECOVERY_LOOKBACK_BARS", 5), 20)
        strength = _env_int("SMC_PIVOT_STRENGTH", 2)
        lookback = _env_int(
            "SMC_PIVOT_LOOKBACK",
            30,
            minimum=(strength * 2) + 1,
        )
        earliest = max((strength * 2) + 1, len(rows) - 1 - recovery_bars)
        active_event: dict[str, Any] | None = None

        for index in range(earliest, len(rows) - 1):
            candidate = rows[index]
            candidate_ts = candidate["timestamp"]

            if active_event is not None:
                age_minutes = (
                    candidate_ts - active_event["sweep_ts"]
                ).total_seconds() / 60.0
                if age_minutes > max_age_minutes or self._bar_terminates_event(
                    rows,
                    index,
                    active_event,
                ):
                    active_event = None
                # The active setup owned this bar even when it terminated here.
                continue

            prefix = rows[: index + 1]
            pivot_low, pivot_high = self._latest_confirmed_pivots(
                prefix,
                strength=strength,
                lookback=lookback,
            )
            candidate_snapshot = {
                "source": snapshot["source"],
                "symbol": snapshot["symbol"],
                "rows": prefix,
                "current": candidate,
                "current_ts": candidate_ts,
                "atr": self._atr(prefix),
                "volume_ratio": self._volume_ratio(prefix),
                "pivot_low": pivot_low,
                "pivot_high": pivot_high,
                "history_count": len(prefix),
            }
            bullish, bearish = self._sweep_diagnostics(candidate_snapshot)
            desired = bullish if contract_side == "CE" else bearish
            if bool(desired.get("valid")):
                active_event = self._build_sweep_event(
                    candidate_snapshot,
                    contract_side,
                    desired,
                    recovered_from_history=True,
                )

        if active_event is None:
            return None
        age_minutes = (observed_epoch - active_event["sweep_ts"].timestamp()) / 60.0
        if current_ts <= active_event["sweep_ts"] or age_minutes > max_age_minutes:
            return None

        LOGGER.info(
            "SMC_SWEEP_RECOVERED structure_symbol=%s option_side=%s "
            "sweep_ts=%s current_ts=%s source=%s",
            snapshot["symbol"],
            contract_side,
            active_event["sweep_ts"],
            current_ts,
            snapshot["source"],
            extra={
                "event": "SMC_SWEEP_RECOVERED",
                "structure_symbol": snapshot["symbol"],
                "side": contract_side,
                "sweep_timestamp": active_event["sweep_ts"],
                "current_timestamp": current_ts,
                "structure_source": snapshot["source"],
            },
        )
        return active_event

    @staticmethod
    def _side_from_symbol(symbol: str) -> str:
        upper = str(symbol or "").strip().upper()
        if upper.endswith("CE"):
            return "CE"
        if upper.endswith("PE"):
            return "PE"
        return ""

    def _evaluate_signal(
        self,
        symbol: str,
        indicators: dict[str, Any],
        current_price: float,
        position: Any | None = None,
    ) -> EliteSignal | None:
        del position
        try:
            self._no_vote("stale_or_invalid_data")
            direction = str(indicators.get("direction_bias") or "").upper()
            underlying_direction = str(
                indicators.get("underlying_direction_bias") or ""
            ).upper()
            effective_direction = underlying_direction or direction
            raw_direction_confidence = _safe_float(
                indicators.get("underlying_direction_confidence")
            )
            underlying_direction_confidence = max(
                0.0, min(1.0, raw_direction_confidence or 0.0)
            )
            context_fresh = indicators.get("context_fresh") is not False
            execution_mode = (
                str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
            )
            is_live = execution_mode == "LIVE"

            if is_live and not effective_direction:
                self._no_vote("direction_context_not_ready")
                log_throttled(
                    LOGGER,
                    f"smc_direction_context_not_ready:{symbol}",
                    "STRATEGY_NO_VOTE strategy=SMC symbol=%s reason=direction_context_not_ready direction_bias=%s underlying_direction_bias=%s",
                    symbol,
                    direction,
                    underlying_direction,
                    interval_sec=float(
                        os.getenv(
                            "SMC_DIRECTION_CONTEXT_NO_VOTE_LOG_THROTTLE_SECONDS",
                            "45",
                        )
                        or "45"
                    ),
                    level=logging.WARNING,
                    extra={
                        "event": "STRATEGY_NO_VOTE",
                        "strategy": "SMC",
                        "symbol": symbol,
                        "reason": "direction_context_not_ready",
                    },
                )
                return None

            stale_data = (
                bool(indicators.get("stale_data_used"))
                or float(indicators.get("data_age_seconds") or 0.0) > 120.0
            )
            if stale_data or current_price <= 0:
                self._no_vote("stale_or_invalid_data")
                return None

            contract_side = self._side_from_symbol(symbol)
            if contract_side not in {"CE", "PE"}:
                self._no_vote("smc_executable_symbol_not_option")
                return None

            snapshot = self._underlying_snapshot(indicators)
            if snapshot is None:
                self._no_vote("underlying_context_not_ready")
                return None

            underlying_symbol = str(snapshot["symbol"])
            current = snapshot["current"]
            current_ts = snapshot["current_ts"]
            event_key = (underlying_symbol, contract_side)
            last_emitted = self._last_emitted_bar.get(event_key)
            if last_emitted is not None and current_ts <= last_emitted:
                self._no_vote(
                    "smc_duplicate_confirmation_bar"
                    if current_ts == last_emitted
                    else "smc_observation_out_of_order"
                )
                return None

            max_age_minutes = max(
                1.0, safe_float_env("SMC_CONFIRMATION_MAX_MINUTES", 5.0)
            )
            if is_live:
                max_age_minutes = min(5.0, max_age_minutes)
            quote_ts = _coerce_datetime(
                indicators.get("last_tick_ts_ms")
                or indicators.get("timestamp_ms")
                or indicators.get("last_tick_timestamp")
            )
            observed_epoch = current_ts.timestamp()
            if quote_ts is not None:
                observed_epoch = max(observed_epoch, quote_ts.timestamp())
            if is_live and "smc_evaluation_epoch" in indicators:
                epoch = _safe_float(indicators["smc_evaluation_epoch"])
                if epoch is None or epoch <= 0:
                    self._no_vote("live_smc_clock_unavailable")
                    return None
                observed_epoch = max(observed_epoch, epoch)

            event = self._events.get(event_key)
            current_sweep_diagnostics: tuple[dict[str, Any], dict[str, Any]] | None = (
                None
            )
            if event is None:
                event = self._recover_recent_sweep_event(
                    snapshot,
                    contract_side,
                    max_age_minutes=max_age_minutes,
                    observed_epoch=observed_epoch,
                )
                if event is not None:
                    recovered_side = str(event["side"])
                    recovered_invalidated = (
                        recovered_side == "CE"
                        and float(current["close"]) <= float(event["sweep_extreme"])
                    ) or (
                        recovered_side == "PE"
                        and float(current["close"]) >= float(event["sweep_extreme"])
                    )
                    if recovered_invalidated:
                        current_sweep_diagnostics = self._sweep_diagnostics(snapshot)
                        current_desired = (
                            current_sweep_diagnostics[0]
                            if contract_side == "CE"
                            else current_sweep_diagnostics[1]
                        )
                        if bool(current_desired.get("valid")):
                            event = None
                    if event is not None:
                        self._events[event_key] = event
                        self._record_sweep_start(
                            event_key, event["sweep_ts"], symbol, recovered=True
                        )
                else:
                    current_sweep_diagnostics = self._sweep_diagnostics(snapshot)
            if event is not None:
                age_minutes = (observed_epoch - event["sweep_ts"].timestamp()) / 60.0
                if age_minutes > max_age_minutes:
                    self._terminalize_setup(
                        event_key,
                        event,
                        symbol=symbol,
                        stage=SetupStage.EXPIRED,
                        reason="smc_sweep_expired",
                    )
                    self._events.pop(event_key, None)
                    self._no_vote("smc_sweep_expired")
                    return None

                # The first confirmed vote is an execution opportunity, not
                # permission to keep buying the same sweep minutes later.
                # Preserve retries while independent OrderFlow evidence matures.
                first_confirmation_ts = event.get("first_vote_confirmation_ts")
                first_vote_mono = event.get("first_vote_monotonic")
                retry_window_seconds = max(
                    30.0, safe_float_env("SMC_CONFIRMED_VOTE_MAX_SECONDS", 120.0)
                )
                confirmation_age = (
                    max(0.0, (current_ts - first_confirmation_ts).total_seconds())
                    if isinstance(first_confirmation_ts, datetime)
                    else 0.0
                )
                runtime_age = (
                    max(0.0, time.monotonic() - float(first_vote_mono))
                    if is_live and isinstance(first_vote_mono, (int, float))
                    else 0.0
                )
                if max(confirmation_age, runtime_age) > retry_window_seconds:
                    self._terminalize_setup(
                        event_key,
                        event,
                        symbol=symbol,
                        stage=SetupStage.EXPIRED,
                        reason="smc_confirmed_vote_expired",
                    )
                    self._events.pop(event_key, None)
                    self._last_emitted_bar[event_key] = current_ts
                    self._no_vote("smc_confirmed_vote_expired")
                    return None

                # A broker rejection must not turn an already-invalidated
                # premium thesis into a cheap late entry. This uses the
                # original 1.5-ATR/3%-premium risk band, not a score gate.
                # A sweep can be evaluated on multiple eligible CE/PE
                # contracts. Preserve each contract's original premium risk
                # anchor; another contract must never rebase it.
                invalidated_symbols = event.setdefault("invalidated_symbols", set())
                if is_live and symbol in invalidated_symbols:
                    self._no_vote("smc_pre_entry_premium_invalidated")
                    return None
                premiums = event.get("first_vote_premiums_by_symbol")
                first_vote = None
                if isinstance(premiums, dict):
                    first_vote = premiums.get(symbol)
                if is_live and first_vote is not None:
                    first_premium, first_risk = first_vote
                    if first_risk > 0 and current_price <= first_premium - first_risk:
                        # Record a contract rejection without creating a second
                        # structural lifecycle identity for the same sweep.
                        shared_id = self._setup_id(
                            underlying_symbol,
                            event["side"],
                            event["sweep_ts"],
                        )
                        LOGGER.info(
                            "SMC_CONTRACT_INVALIDATED setup_id=%s symbol=%s reason=%s",
                            shared_id,
                            symbol,
                            "smc_pre_entry_premium_invalidated",
                            extra={
                                "event": "SMC_CONTRACT_INVALIDATED",
                                "setup_id": shared_id,
                                "symbol": symbol,
                                "reason": "smc_pre_entry_premium_invalidated",
                            },
                        )
                        invalidated_symbols.add(symbol)
                        self._no_vote("smc_pre_entry_premium_invalidated")
                        return None

                # A lagging option observation must not invalidate a newer
                # underlying sweep or replay an earlier confirmation. Quote
                # expiry and premium risk checks above remain authoritative.
                if current_ts < event["sweep_ts"] or (
                    isinstance(first_confirmation_ts, datetime)
                    and current_ts < first_confirmation_ts
                ):
                    self._no_vote("smc_observation_out_of_order")
                    return None

                side = str(event["side"])
                # A blocked candidate evaluation can skip one or more completed
                # underlying bars. Their observed invalidation remains binding
                # even if the latest close has recovered through the sweep level.
                extreme = float(event["sweep_extreme"])
                invalidated = False
                for bar in reversed(snapshot["rows"]):
                    if bar["timestamp"] < event["sweep_ts"]:
                        break
                    close = float(bar["close"])
                    if (side == "CE" and close <= extreme) or (
                        side == "PE" and close >= extreme
                    ):
                        invalidated = True
                        break
                if invalidated:
                    self._terminalize_setup(
                        event_key,
                        event,
                        symbol=symbol,
                        stage=SetupStage.INVALIDATED,
                        reason="smc_sweep_invalidated",
                    )
                    self._events.pop(event_key, None)
                    self._no_vote("smc_sweep_invalidated")
                    return None

                if current_ts <= event["sweep_ts"]:
                    self._no_vote("smc_awaiting_confirmation")
                    return None

                rejected_confirmation_ts = event.get("retry_after_confirmation_ts")
                if (
                    isinstance(rejected_confirmation_ts, datetime)
                    and current_ts <= rejected_confirmation_ts
                ):
                    self._no_vote("smc_retry_requires_fresh_confirmation")
                    return None

                atr = max(1.0, float(snapshot["atr"]))
                body = abs(float(current["close"]) - float(current["open"]))
                displacement_atr = body / atr
                displacement_min = max(
                    0.05,
                    safe_float_env("SMC_CONFIRMATION_DISPLACEMENT_ATR", 0.25),
                )
                if side == "CE":
                    price_confirmation = float(current["close"]) > float(
                        event["sweep_bar_high"]
                    )
                else:
                    price_confirmation = float(current["close"]) < float(
                        event["sweep_bar_low"]
                    )
                displacement_confirmed = bool(
                    price_confirmation and displacement_atr >= displacement_min
                )
                if not displacement_confirmed:
                    self._no_vote("smc_awaiting_confirmation")
                    return None

                if (
                    effective_direction in {"CE", "PE"}
                    and effective_direction != contract_side
                ):
                    # Recovery excludes the current bar, so a sibling could
                    # otherwise resurrect this invalidated sweep on the same bar.
                    self._terminalize_setup(
                        event_key,
                        event,
                        symbol=symbol,
                        stage=SetupStage.INVALIDATED,
                        reason="smc_direction_conflict",
                    )
                    self._events.pop(event_key, None)
                    self._last_emitted_bar[event_key] = current_ts
                    self._no_vote("smc_direction_conflict")
                    return None

                # Enrichment supplies a side for each structure event. A break
                # against the option being bought cannot confirm that entry.
                # Older providers without side metadata retain their vote.
                # Manager-derived option features are usable for THIS sweep
                # only if their completed-bar event happened afterwards and
                # no later than the underlying confirmation bar. An older BOS,
                # retest or reclaim is not independent current corroboration.
                manager_enriched = (
                    indicators.get("smc_enrichment_source")
                    == "strategy_manager_pre_strategy"
                )

                sweep_epoch = event["sweep_ts"].timestamp()
                confirmation_epoch = current_ts.timestamp()

                def _feature_after_sweep(feature: str, timestamp_key: str) -> bool:
                    if not bool(indicators.get(feature)):
                        return False
                    if not manager_enriched:
                        # An unversioned prepared indicator may be historical.
                        # Only non-live research/replay keeps this compatibility.
                        # Real LIVE entries require sweep-relative event time
                        # provenance from the canonical enrichment pass.
                        return not is_live
                    evidence_ts = _safe_float(indicators.get(timestamp_key))
                    return bool(
                        evidence_ts is not None
                        and sweep_epoch < evidence_ts <= confirmation_epoch
                    )

                bos_confirmed = (
                    _feature_after_sweep("bos_confirmed", "bos_ts_epoch")
                    and str(indicators.get("bos_side") or contract_side).upper()
                    == contract_side
                )
                choch_confirmed = (
                    _feature_after_sweep("choch_confirmed", "choch_ts_epoch")
                    and str(indicators.get("choch_side") or contract_side).upper()
                    == contract_side
                )
                structure_confirmed = bool(bos_confirmed or choch_confirmed)
                structure_domains = {
                    str(
                        indicators.get(
                            "smc_bos_source_domain"
                            if name == "bos"
                            else "smc_choch_source_domain"
                        )
                        or "prepared_indicator_unverified"
                    )
                    for name, confirmed in (
                        ("bos", bos_confirmed),
                        ("choch", choch_confirmed),
                    )
                    if confirmed
                }
                if not structure_confirmed:
                    structure_domain: str | None = None
                elif manager_enriched and structure_domains == {"option_premium"}:
                    structure_domain = "option_premium"
                elif manager_enriched and "option_premium" in structure_domains:
                    structure_domain = "mixed_or_unverified"
                else:
                    structure_domain = "prepared_indicator_unverified"
                retest_confirmed = bool(
                    _feature_after_sweep("retest_confirmed", "retest_ts_epoch")
                    or (
                        not manager_enriched
                        and bool(indicators.get("mitigation_confirmed"))
                    )
                )
                premium_reclaim = _feature_after_sweep(
                    "premium_reclaim", "premium_reclaim_ts_epoch"
                )
                direction_aligned = (
                    effective_direction in {"CE", "PE"}
                    and effective_direction == contract_side
                )

                depth_atr = float(event["depth_atr"])
                reasons = [
                    "underlying_liquidity_sweep",
                    "reclaim",
                    "displacement_confirmation",
                ]
                if direction_aligned:
                    reasons.append("direction_alignment")
                if bool(event["volume_confirmation"]):
                    reasons.append("volume_confirmation")
                if structure_confirmed:
                    reasons.append("structure_confirmation")
                if retest_confirmed:
                    reasons.append("retest_mitigation")
                if premium_reclaim:
                    reasons.append("premium_reclaim_support")
                balanced_sweep_depth = 0.12 <= depth_atr <= 0.50
                if balanced_sweep_depth:
                    reasons.append("balanced_sweep_depth")
                # Weak sweeps need an independently meaningful structural
                # or volume corroboration; a simple retest/premium feature
                # alone is insufficient to validate a shallow liquidity grab.
                if depth_atr < 0.12 and not (
                    structure_confirmed or bool(event["volume_confirmation"])
                ):
                    self._no_vote("smc_shallow_sweep_unconfirmed")
                    return None

                local_support_sources = [
                    name
                    for name, present in (
                        ("volume", bool(event["volume_confirmation"])),
                        ("structure", structure_confirmed),
                        ("retest", retest_confirmed),
                        ("premium_reclaim", premium_reclaim),
                    )
                    if present
                ]
                local_support_present = bool(local_support_sources)
                raw_regime = indicators.get("regime") or indicators.get("market_regime")
                regime = normalize_regime(raw_regime)
                independent_context = bool(
                    indicators.get("regime_context_only") is True
                    and indicators.get("regime_gate_allowed") is True
                )
                if (
                    not independent_context
                    and raw_regime is not None
                    and regime
                    in {
                        MarketRegime.UNKNOWN,
                        MarketRegime.LOW_ACTIVITY,
                    }
                ):
                    self._no_vote("smc_regime_unverified_or_inactive")
                    return None
                # A single BOS/CHOCH generated from the option premium is
                # correlated with the same option's flow/price observation.
                # In RANGE it cannot independently validate the futures sweep.
                # Accept a distinct futures-volume expansion OR a causally
                # timestamped option retest plus reclaim. TREND retains its
                # existing structural-confirmation contract.
                range_quality_support = bool(
                    event["volume_confirmation"]
                    or (retest_confirmed and premium_reclaim)
                )
                # Under uncertain/background contexts, use independent futures
                # participation or a native retest plus reclaim, not a label
                # or a correlated option-only BOS as a shortcut.
                native_direction_proven = bool(
                    direction_aligned
                    and context_fresh
                    and indicators.get("direction_resolution_reason")
                    == "spot_futures_agree"
                    and underlying_direction_confidence >= 0.80
                )
                conservative_context = (
                    not native_direction_proven
                    if independent_context
                    else regime == MarketRegime.RANGE
                )
                quality_corroborated = bool(
                    range_quality_support
                    or (not conservative_context and structure_confirmed)
                )
                if conservative_context and not range_quality_support:
                    self._no_vote(
                        "smc_range_correlated_structure_only"
                        if structure_confirmed
                        else "smc_range_corroboration_missing"
                    )
                    return None
                # In TREND, price displacement by itself is not independent
                # proof of a lasting reversal. Require the existing distinct
                # traded-volume, causally dated BOS/CHOCH, or retest-and-reclaim
                # evidence. No additional OrderFlow vote is manufactured here.
                if not conservative_context and not quality_corroborated:
                    self._no_vote("smc_trend_corroboration_missing")
                    return None
                # SMC owns the structural setup. StrategyManager already owns
                # independent confirmation (fresh OrderFlow or another trigger);
                # do not duplicate that gate with correlated option features here.
                structural_failures: list[str] = []
                if not direction_aligned:
                    structural_failures.append("smc_direction_conflict")
                if not context_fresh:
                    structural_failures.append("underlying_context_stale")
                if structural_failures:
                    self._no_vote(structural_failures[0])
                    LOGGER.info(
                        "SMC_STRUCTURAL_SETUP_REJECTED symbol=%s side=%s failures=%s",
                        symbol,
                        contract_side,
                        structural_failures,
                        extra={
                            "event": "SMC_STRUCTURAL_SETUP_REJECTED",
                            "symbol": symbol,
                            "side": contract_side,
                            "failures": structural_failures,
                        },
                    )
                    return None

                option_atr = max(
                    float(indicators.get("atr") or 0.0),
                    current_price * 0.01,
                    1.0,
                )
                invalidation_buffer = atr * max(
                    0.02,
                    safe_float_env("SMC_INVALIDATION_BUFFER_ATR", 0.05),
                )
                if contract_side == "CE":
                    underlying_invalidation = (
                        float(event["sweep_extreme"]) - invalidation_buffer
                    )
                else:
                    underlying_invalidation = (
                        float(event["sweep_extreme"]) + invalidation_buffer
                    )

                feature_names = (
                    "premium_reclaim",
                    "bullish_reversal",
                    "bearish_reversal",
                    "choch_confirmed",
                    "bos_confirmed",
                    "retest_confirmed",
                )
                feature_completeness = sum(
                    1 for name in feature_names if indicators.get(name) is not None
                ) / float(len(feature_names))
                context_age_seconds = resolve_context_age_seconds(indicators)
                # Observational only: a confirmed sweep can still be very late
                # or premium-extended. Do not transplant the VWAP entry veto.
                vwap_source, option_vwap = next(
                    (
                        (key, indicators[key])
                        for key in ("exchange_vwap", "session_vwap", "vwap")
                        if indicators.get(key) is not None
                    ),
                    ("unavailable", None),
                )
                smc_extension_audit = assess_smc_entry_extension(
                    premium=current_price,
                    premium_vwap=option_vwap,
                    option_atr=option_atr,
                    sweep_age_minutes=age_minutes,
                    vwap_source=vwap_source,
                )
                capacity_rejection_retry = isinstance(
                    event.get("retry_after_confirmation_ts"),
                    datetime,
                )
                metadata = {
                    "strategy": "SMC",
                    "strategy_name": "SMC",
                    "role": "trigger",
                    "signal_family": "directional_trigger",
                    "trade_side": contract_side,
                    "side": contract_side,
                    "contract_side": contract_side,
                    "direction_bias": contract_side,
                    "underlying_direction_bias": (
                        underlying_direction
                        if underlying_direction in {"CE", "PE"}
                        else None
                    ),
                    "underlying_direction_confidence": underlying_direction_confidence,
                    "context_age_seconds": context_age_seconds,
                    "context_fresh": context_fresh,
                    "source_domain": "underlying_price",
                    "structure_source": snapshot["source"],
                    "structure_symbol": underlying_symbol,
                    # Identity belongs to the underlying sweep, not option swings
                    # or the later confirmation bar; history recovery preserves it.
                    "setup_id": self._setup_id(
                        underlying_symbol,
                        contract_side,
                        event["sweep_ts"],
                    ),
                    "requires_runner_execution_validation": True,
                    "requires_independent_confirmation": True,
                    "confirmation_owner": "StrategyManager",
                    "setup_pass": True,
                    "setup_reasons": reasons,
                    "setup_type": "liquidity_sweep_reclaim_confirmation",
                    "required_data_present": True,
                    "stale_data_used": stale_data,
                    "candidate_symbol": symbol,
                    "rejection_reasons": [],
                    "sweep_level": float(event["sweep_level"]),
                    "sweep_extreme": float(event["sweep_extreme"]),
                    "sweep_depth_points": float(event["depth_points"]),
                    "sweep_depth_atr": depth_atr,
                    "reclaim_distance_points": float(event["reclaim_points"]),
                    "reclaim_distance_atr": float(event["reclaim_atr"]),
                    "displacement_atr": round(displacement_atr, 3),
                    "structure_confirmed": structure_confirmed,
                    # The sweep/displacement is underlying-led, but the
                    # manager's BOS/CHOCH can be computed from option OHLC.
                    # This origin label is diagnostic, not an extra vote.
                    "structure_confirmation_domain": structure_domain,
                    "momentum_confirmed": True,
                    "structure_or_momentum_confirmed": True,
                    "smc_sweep_type": (
                        "bullish" if contract_side == "CE" else "bearish"
                    ),
                    "structure_confirmation_used": structure_confirmed,
                    "premium_reclaim_used": premium_reclaim,
                    "retest_confirmed": retest_confirmed,
                    "volume_ratio": float(event["volume_ratio"]),
                    "volume_confirmation": bool(event["volume_confirmation"]),
                    "volume_spike_threshold": float(self._cfg.volume_spike_mult),
                    "effective_min_sweep_points": float(
                        event["effective_min_sweep_points"]
                    ),
                    "liquidity_level_type": str(event["liquidity_level_type"]),
                    "liquidity_touch_count": int(event["liquidity_touch_count"]),
                    "liquidity_level_priority": int(event["liquidity_level_priority"]),
                    "liquidity_level_age_bars": int(event["liquidity_level_age_bars"]),
                    "liquidity_major_pivot": bool(event["liquidity_major_pivot"]),
                    "underlying_atr": atr,
                    "underlying_invalidation_level": underlying_invalidation,
                    "premium_stop_distance": max(
                        option_atr,
                        current_price * 0.02,
                        1.0,
                    ),
                    "premium_target_rr": 2.0,
                    "partial_features_used": False,
                    "feature_completeness": feature_completeness,
                    "smc_local_support_present": local_support_present,
                    "smc_local_support_sources": local_support_sources,
                    "smc_regime": regime.value,
                    "smc_quality_corroborated": quality_corroborated,
                    "sweep_age_minutes": round(age_minutes, 4),
                    "smc_entry_extension_audit": smc_extension_audit,
                    "smc_block_reason": "",
                    "latest_bar_ts": current_ts,
                    "setup_candle_timestamp": current_ts,
                    "sweep_timestamp": event["sweep_ts"],
                    "sweep_recovered_from_history": bool(
                        event.get("recovered_from_history")
                    ),
                    "capacity_rejection_retry": capacity_rejection_retry,
                }
                # Generating a preliminary vote must not consume the structural
                # setup. StrategyManager may still be waiting for asynchronous
                # OrderFlow confirmation. Broker-accepted entry owns consumption.
                # A deterministic capacity rejection can, however, require the
                # same sweep to earn a fresh completed-bar confirmation.
                event.pop("retry_after_confirmation_ts", None)
                event["confirmation_ts"] = current_ts
                if "first_vote_confirmation_ts" not in event:
                    event["first_vote_confirmation_ts"] = current_ts
                    event["first_vote_monotonic"] = time.monotonic()
                premium_anchors = event.setdefault("first_vote_premiums_by_symbol", {})
                premium_anchors.setdefault(
                    symbol,
                    (
                        current_price,
                        max(1.0, option_atr * 1.5, current_price * 0.03),
                    ),
                )
                log_throttled(
                    LOGGER,
                    f"smc_extension_audit:{symbol}:{metadata['setup_id']}",
                    "SMC_ENTRY_EXTENSION_AUDIT symbol=%s setup_id=%s result=%s",
                    symbol,
                    metadata["setup_id"],
                    smc_extension_audit,
                    interval_sec=30.0,
                )
                LOGGER.info(
                    "STRATEGY_EVIDENCE strategy=SMC side=%s source=%s "
                    "sweep_depth_atr=%.3f displacement_atr=%.3f",
                    contract_side,
                    snapshot["source"],
                    depth_atr,
                    displacement_atr,
                )
                return EliteSignal(
                    symbol=symbol,
                    signal="BUY",
                    confidence=1.0,
                    entry_price=current_price,
                    stop_loss=None,
                    target=None,
                    quantity=self._cfg.quantity or 1,
                    strategy_name="SMC",
                    metadata=metadata,
                )

            if (
                is_live
                and observed_epoch - current_ts.timestamp() > max_age_minutes * 60
            ):
                self._no_vote("smc_stale_sweep_bar")
                return None
            if current_sweep_diagnostics is None:
                bullish, bearish = self._sweep_diagnostics(snapshot)
            else:
                bullish, bearish = current_sweep_diagnostics
            desired = bullish if contract_side == "CE" else bearish
            opposite = bearish if contract_side == "CE" else bullish

            if bool(desired.get("too_shallow")):
                self._no_vote("smc_sweep_too_shallow")
                return None
            if bool(desired.get("too_deep")):
                self._no_vote("smc_sweep_too_deep")
                return None
            if bool(desired.get("reclaim_failed")):
                self._no_vote("smc_reclaim_failed")
                return None
            if not bool(desired.get("valid")):
                if bool(opposite.get("valid")):
                    self._no_vote("smc_underlying_side_mismatch")
                else:
                    self._no_vote("underlying_no_liquidity_sweep")
                return None

            side = contract_side
            if effective_direction in {"CE", "PE"} and effective_direction != side:
                self._no_vote("smc_direction_conflict")
                return None

            self._events[event_key] = self._build_sweep_event(
                snapshot,
                side,
                desired,
            )
            event = self._events[event_key]
            self._record_sweep_start(
                event_key, event["sweep_ts"], symbol, recovered=False
            )
            self._no_vote("smc_awaiting_confirmation")
            LOGGER.info(
                "SMC_SWEEP_ARMED symbol=%s option_side=%s "
                "structure_symbol=%s source=%s sweep_level=%.2f "
                "depth_points=%.2f depth_atr=%.3f reclaim_points=%.2f "
                "volume_ratio=%.2f",
                symbol,
                side,
                underlying_symbol,
                snapshot["source"],
                float(event["sweep_level"]),
                float(event["depth_points"]),
                float(event["depth_atr"]),
                float(event["reclaim_points"]),
                float(event["volume_ratio"]),
                extra={
                    "event": "SMC_SWEEP_ARMED",
                    "symbol": symbol,
                    "side": side,
                    "structure_symbol": underlying_symbol,
                    "structure_source": snapshot["source"],
                    "sweep_level": float(event["sweep_level"]),
                    "sweep_depth_points": float(event["depth_points"]),
                    "sweep_depth_atr": float(event["depth_atr"]),
                    "reclaim_points": float(event["reclaim_points"]),
                    "volume_ratio": float(event["volume_ratio"]),
                    "volume_confirmation": bool(event["volume_confirmation"]),
                },
            )
            return None
        except Exception as exc:
            LOGGER.error(
                "Failure in SMCStrategy._evaluate_signal symbol=%s "
                "last_no_vote_reason=%s error=%s",
                symbol,
                getattr(self, "last_no_vote_reason", None),
                exc,
                exc_info=exc,
            )
            self._no_vote("evaluation_failed")
            return None


__all__ = ["SMCStrategy"]
