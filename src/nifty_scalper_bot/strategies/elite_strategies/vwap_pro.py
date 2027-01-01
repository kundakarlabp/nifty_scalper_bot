# fmt: off
# ruff: noqa: E501,I001,F841
# mypy: ignore-errors
"""Purpose: Evaluate causally confirmed VWAPPro continuation/pullback signals.

Responsibilities: Calculate premium and underlying evidence, scope VWAP thesis
to the originating option contract, and report effective context gate settings.
Continuation rejection evidence includes the first failed test and decision book.
In isolated guarded replay a completed hold may defer body-size proof to
the mandatory prior VWAP retest and executable rebreak.
One normalized regime and executable quote serve all continuation checks.
Strict continuation reuses the momentum profile’s completed direction checks.
Context-only VWAP uses strict native proof independent of background labels.
Explicit canonical direction confidence cannot be replaced by component values.
Chronological thesis resets cannot rewind a newer same-session anchor.
A cached LIVE TREND thesis can recover the latest missed completed session-VWAP
touch within its existing three-minute window using verified as-of references.
This preserves setup identity without renewing an above-VWAP pullback or
approximating historical exchange VWAP.
Safety: Reject invalid explicit quote ages and non-observed history before
arming or confirming a thesis. Never bypass bid/ask quality, trend proof, risk geometry or
live trade safeguards merely to increase candidate frequency. The default-on
continuation-quality profile checks completed-bar breakout/retest provenance
and distinguishes expired otherwise-qualified TREND structure from generic
quality failure without admitting the expired thesis.
Throttled rejection diagnostics expose the existing extension caps and exact
completed continuation proof, without changing entry decisions.
The live retest extension requires a held breakout bid and an ask within the
existing extension and rebreak distance limits.
Isolated no-network/no-broker replay uses the same LIVE entry policy and may
opt into research-only continuation or directional VOLATILE eligibility.
Directional VOLATILE admission in LIVE and replay requires a completed VWAP retest and rebreak,
causal option volume and an executable quote within the continuation band.
Strict TREND and momentum reuse the completed-bar volume baseline and proof.
Native context direction is verified once against the resolved contract side.
Native context rejections identify the first failed proof without changing
the entry conditions, so a directional conflict is distinguishable from a
stale source, insufficient confidence or an unconfirmed executable book.
Continuation retains its stricter distance cap and current executable-ask check.
Preceding-candle retests require finite, positive and coherent OHLC geometry;
an unavailable as-of VWAP cannot prove a retest or invalidate independent momentum.
Finalized-bar proof requires matching OHLC and positive observed volume;
structural decisions cannot combine different candle snapshots. Strict LIVE
thesis touches require the same observed completed bar before mutating state.
LIVE continuations require a fresh bid above the rebreak and an in-band ask.
The ordinary TREND executable distance check uses the ask's own ATR floor,
consistent with the false-LTP-veto recovery. A recovered ask does not change
the pre-quote ATR used for the completed-candle and protective geometry.
Accepted ordinary LIVE TREND continuations emit that verified ask and its
entry-band metrics, preserving the existing structural target and risk distance.
A strict TREND continuation can correct an outlying LTP distance veto using
an in-band executable ask, without widening either distance limit.
The existing distance-rejection branch attributes a known thesis reset or
fresh opposing underlying direction without changing admission or state.
Eligible VOLATILE setups report insufficient futures slope separately from regime rejection.
The neutral-slope exception remains TREND-only. An isolated continuation-distance
trial reuses the existing adaptive ATR ceiling and requires an executable breakout.
Its v2 fraction extension challenges only the outer percentage veto for a
completed pullback/rebreak within that ceiling; live and other setups are unchanged.
An isolated local-anchor trial can replace only an expired TREND thesis after
independent completed pullback, causal volume and executable rebreak proof.
LIVE still requires session VWAP slope alignment. Isolated replay may evaluate
a reliable session-bias versus current-structure disagreement without treating
that lag as missing slope data.
The scoped transition/ambiguity pilot and broker-free trial require
canonical permission, joint
fresh direction, a genuine retest/rebreak and verified executable ask.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import os
from typing import Any, Mapping

from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.strategy_taxonomy import (
    _isolated_broker_replay,
    guarded_vwap_pilot_policy_enabled,
    horizon_disagreement_research_enabled,
    strategy_regime_eligible,
)
from nifty_scalper_bot.strategies.elite_strategies.base_elite import EliteSignal, EliteStrategy
from nifty_scalper_bot.strategies.elite_strategies.config_models import VWAPProStrategyConfig
from nifty_scalper_bot.strategies.setup_lifecycle import SetupStage, transition_setup
from nifty_scalper_bot.strategies.entry_evidence import (
    canonical_max_spread_pct,
    resolve_signal_domain,
)
from nifty_scalper_bot.strategies.runtime_context_contract import resolve_context_age_seconds
from nifty_scalper_bot.utils.logging import get_logger, log_throttled

LOGGER = get_logger(__name__)


def _fmt_optional(value: float | None, digits: int) -> str:
    """Format an optional metric for logging without crashing on None."""
    if value is None:
        return "unavailable"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "unavailable"


def _normalize_thesis_anchor(value: Any) -> str:
    """Use one UTC representation for live and recovered bar identities."""
    text = str(value).strip()
    try:
        if isinstance(value, datetime):
            timestamp = value
        elif len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
            timestamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        else:
            seconds = float(text)
            if seconds > 100_000_000_000:
                seconds /= 1000.0
            timestamp = datetime.fromtimestamp(seconds, tz=timezone.utc)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return str(timestamp.astimezone(timezone.utc))
    except (TypeError, ValueError, OverflowError, OSError):
        return text


def _resolve_session_token(indicators: dict[str, Any], bar_anchor: Any) -> str:
    """Resolve a stable trading-session identity without broker access."""
    explicit = indicators.get("session_date")
    if explicit not in (None, ""):
        return str(explicit).strip()

    if bar_anchor not in (None, ""):
        text = str(bar_anchor).strip()
        if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
            return text[:10]
        try:
            timestamp = float(text)
            if timestamp > 100_000_000_000:
                timestamp /= 1000.0
            if timestamp > 0:
                return datetime.fromtimestamp(timestamp, tz=timezone.utc).date().isoformat()
        except (TypeError, ValueError, OverflowError, OSError):
            pass

    # No session proof means no previously armed, dated thesis can match this
    # scope. This is deliberately fail-closed rather than reusing another day.
    return "unknown"


class VWAPProStrategy(EliteStrategy):
    """VWAP continuation/pullback strategy emitting structural entry evidence."""

    MIN_BARS_REQUIRED = 10
    ROLE = "trigger"
    TRIGGER_KEY = "vwap_pro"

    def __init__(self, config: VWAPProStrategyConfig, indicator_engine: Any) -> None:
        """Args: config, indicator_engine. Returns: None. Raises: Exception."""
        super().__init__(config=config, indicator_engine=indicator_engine)
        self._cfg = config
        # The exposed EMA period has one native role: warm-up/history sufficiency.
        # Direction remains owned by the underlying context engine; there is no
        # second EMA direction calculation inside VWAPPro.
        self.MIN_BARS_REQUIRED = max(10, int(self._cfg.ema_period or 10))
        self._allow_pullback = str(os.getenv("VWAP_ALLOW_PULLBACK_ENTRY", "1")).lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._allow_penetration_only = str(
            os.getenv("VWAP_ALLOW_PENETRATION_ONLY_ENTRY", "0")
        ).lower() in {"1", "true", "yes", "on"}

        # Keep the historical option-distance environment value as a fraction
        # (0.18 == 18%) to avoid silently tightening live option-premium
        # geometry.  The new name makes the unit explicit; the old name remains
        # a compatibility fallback.
        max_distance_raw = os.getenv("VWAP_MAX_OPTION_DISTANCE_FRACTION")
        if max_distance_raw in (None, ""):
            max_distance_raw = os.getenv("VWAP_MAX_OPTION_DISTANCE_PCT", "0.18")
        self._max_distance_fraction = max(0.0, float(max_distance_raw or 0.18))

        self._max_atr_distance_mult = float(
            os.getenv("VWAP_MAX_ATR_DISTANCE_MULT", "1.5") or 1.5
        )
        self._quality_max_distance_atr = max(
            0.5, float(os.getenv("VWAP_QUALITY_MAX_DISTANCE_ATR", "2.0") or 2.0)
        )
        self._trend_quality_max_distance_atr = max(
            self._quality_max_distance_atr,
            float(os.getenv("VWAP_TREND_QUALITY_MAX_DISTANCE_ATR", "3.0") or 3.0),
        )
        self._min_penetration_atr = max(
            0.0,
            float(os.getenv("VWAP_MIN_PENETRATION_ATR_MULT", "0.15") or 0.15),
        )

        # Express reclaim depth directly in ATR units.  Preserve the legacy
        # VWAP_SLACK_ATR_MULT contract as a fallback (1.5 * 0.2 == 0.30 ATR).
        reclaim_depth_raw = os.getenv("VWAP_RECLAIM_MIN_DEPTH_ATR")
        if reclaim_depth_raw in (None, ""):
            legacy_slack = float(os.getenv("VWAP_SLACK_ATR_MULT", "1.5") or 1.5)
            reclaim_depth_raw = str(legacy_slack * 0.2)
        self._reclaim_min_depth_atr = max(0.0, float(reclaim_depth_raw))

        self._option_volume_min_ratio = max(
            0.0, float(os.getenv("VWAP_OPTION_VOLUME_MIN_RATIO", "0.6") or 0.6)
        )
        self._futures_volume_min_ratio = max(
            0.0, float(os.getenv("VWAP_FUTURES_VOLUME_MIN_RATIO", "1.0") or 1.0)
        )
        # Research-only admission profile. Do not silently change live VWAPPro.
        self._trend_momentum_enabled = str(
            os.getenv("VWAP_TREND_MOMENTUM_ENABLED", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        # This selects signal policy only; it never grants order permissions.
        execution_mode = os.getenv("EXECUTION_MODE", "SHADOW").strip().upper()
        isolated_replay = (
            execution_mode == "LIVE_SIMULATION"
            and os.getenv("REPLAY_ISOLATED_PROCESS") == "true"
            and os.getenv("BROKER_SIMULATION") == "true"
            and all(
                os.getenv(flag) == "false"
                for flag in (
                    "ALLOW_NETWORK",
                    "ALLOW_REAL_BROKER",
                    "ENABLE_LIVE",
                    "ENABLE_LIVE_TRADING",
                    "ORDERS__ENABLE_LIVE",
                )
            )
        )
        self._uses_live_entry_policy = execution_mode == "LIVE" or isolated_replay
        self._guarded_vwap_replay = _isolated_broker_replay()
        self._guarded_vwap_pilot = guarded_vwap_pilot_policy_enabled()
        # LIVE near-neutral-slope candidate (independent opt-out switch).
        # Default-on is limited to the strict trend/premium/volume evidence
        # path, not a global relaxation of the ordinary VWAP setup.
        self._live_neutral_slope_enabled = bool(
            self._uses_live_entry_policy
            and str(os.getenv("VWAP_LIVE_NEUTRAL_SLOPE_ENABLED", "true"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        # Existing SHADOW research arm and comparisons remain isolated.
        self._neutral_slope_research_enabled = bool(
            os.getenv("EXECUTION_MODE", "SHADOW").strip().upper() == "SHADOW"
            and str(os.getenv("VWAP_RESEARCH_NEUTRAL_FUTURES_SLOPE", "false"))
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )
        self._trend_momentum_option_rvol_min = max(
            0.0,
            float(os.getenv("VWAP_TREND_MOMENTUM_OPTION_RVOL_MIN", "1.5")),
        )
        self._trend_require_retest = str(
            os.getenv("VWAP_TREND_REQUIRE_RETEST", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        # Alternative to chasing stretched premiums: only a completed,
        # bullish pullback-and-rebreak event may challenge the ATR band.
        # Existing thesis, direction, quote and risk authorities stay intact.
        # Default OFF pending matched bid/ask replay and economic validation.
        self._trend_retest_extension_enabled = str(
            os.getenv("VWAP_TREND_RETEST_EXTENSION_ENABLED", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._trend_retest_extension_max_atr = max(
            self._trend_quality_max_distance_atr,
            min(4.0, float(os.getenv("VWAP_TREND_RETEST_EXTENSION_MAX_ATR", "3.5"))),
        )
        # Research-only: demand proof that the signal OHLC is the latest
        # finalized option candle. Existing LIVE candidacy is unchanged.
        self._require_finalized_signal_bar = str(
            os.getenv("VWAP_REQUIRE_FINALIZED_SIGNAL_BAR", "false")
        ).strip().lower() in {"1", "true", "yes", "on"}

        # Active by default for LIVE and SHADOW, with one explicit rollback.
        # Only continuation candidates are affected; other VWAP subtypes retain
        # their existing proof and completed-bar policies.
        self._strict_continuation_enabled = str(
            os.getenv("VWAP_STRICT_CONTINUATION_ENABLED", "true")
        ).strip().lower() in {"1", "true", "yes", "on"}
        # Causal ablation on the existing continuation proof, never a second
        # entry path. SHADOW and guarded offline replay only; LIVE/PAPER ignore
        # the flag even if it leaks into their environment.
        self._research_retest_rebreak_only = bool(
            (execution_mode == "SHADOW" or isolated_replay)
            and str(os.getenv("VWAP_RESEARCH_RETEST_REBREAK_ONLY", "false"))
            .strip().lower() in {"1", "true", "yes", "on"}
        )

        # One-variable replay trial, never enabled in real-money or paper modes.
        self._research_adaptive_continuation_distance = bool(
            isolated_replay
            and str(os.getenv("VWAP_ADAPTIVE_CONTINUATION_DISTANCE_REPLAY", "false"))
            .strip().lower() in {"1", "true", "yes", "on"}
        )

        self._research_local_anchor = bool(
            isolated_replay
            and str(os.getenv("VWAP_LOCAL_ANCHOR_REPLAY", "false"))
            .strip().lower() in {"1", "true", "yes", "on"}
        )
        # Capture before evaluate-time settings import can normalize replay mode.
        self._horizon_disagreement_research_enabled = (
            horizon_disagreement_research_enabled()
        )

        # get_session_vwap_slope() returns percentage change over finalized
        # bars. Convert percentage points to basis points for a scale-readable
        # threshold. Preserve the legacy epsilon if explicitly configured.
        slope_bps_raw = os.getenv("VWAP_FUTURES_SLOPE_MIN_BPS")
        if slope_bps_raw in (None, ""):
            legacy_slope_eps = os.getenv("VWAP_FUTURES_SLOPE_NEUTRAL_EPS")
            slope_bps_raw = (
                str(float(legacy_slope_eps) * 100.0)
                if legacy_slope_eps not in (None, "")
                else "1.0"
            )
        self._futures_slope_min_bps = max(0.0, float(slope_bps_raw))

        # A reclaim thesis belongs to one concrete option contract in one
        # trading session. Keying only by CE/PE allowed ATM rotations to inherit
        # another contract's structural state.
        self._thesis_anchor_by_scope: dict[tuple[str, str], str] = {}
        self._early_trend_min_context_conf = float(
            os.getenv("VWAP_EARLY_TREND_MIN_CONTEXT_CONF", "0.80") or 0.80
        )
        self._early_trend_max_context_age = float(
            os.getenv("VWAP_EARLY_TREND_MAX_CONTEXT_AGE", "2.0") or 2.0
        )

        # Read-only operating evidence: report effective settings, including
        # deployment-local overrides, without changing candidate admission.
        LOGGER.info(
            "VWAP_EARLY_TREND_CONTEXT_GATE_CONFIG min_conf=%.2f max_age_s=%.2f trend_momentum_enabled=%s live_neutral_slope_enabled=%s strict_continuation=%s live_rebreak_quote_required=%s guarded_retest_pilot=%s",
            self._early_trend_min_context_conf,
            self._early_trend_max_context_age,
            self._trend_momentum_enabled,
            self._live_neutral_slope_enabled,
            self._strict_continuation_enabled,
            self._strict_continuation_enabled and self._uses_live_entry_policy,
            self._guarded_vwap_pilot,
            extra={"event": "VWAP_EARLY_TREND_CONTEXT_GATE_CONFIG"},
        )

    def get_required_indicators(self) -> set[str]:
        """Args: none. Returns: indicators set. Raises: Exception."""
        return {
            "vwap",
            "exchange_vwap",
            "session_vwap",
            "vwap_std",
            "vwap_stddev",
            "atr",
            "close",
            "open",
            "high",
            "low",
            "volume",
            "avg_volume",
            "direction_bias",
            "underlying_direction_bias",
            "underlying_direction_confidence",
            "context_age_seconds",
            "futures_vwap_slope",
            "futures_volume_ratio",
            "spread_pct",
            "quote_depth_valid",
            "tradable_quote",
            "spot_context",
            "futures_context",
            "stale_data_used",
            "data_age_seconds",
            "days_to_expiry",
            "strike_distance_from_atm",
            "minutes_since_open",
        }

    def _recover_thesis_anchor_from_history(
        self,
        symbol: str,
        *,
        session_scope: str,
        vwap: float,
        observation_anchor: Any,
    ) -> str | None:
        """Reconstruct same-contract VWAP state after restart/ATM rotation.

        Only completed bars belonging to the executable option contract and the
        current trading session are considered. This restores state that was
        already observable before process restart; it does not create a new
        trigger, relax a structural prerequisite, or borrow state from another strike.
        """
        from nifty_scalper_bot.data.normalizers import is_observed_completed_row

        if session_scope == "unknown" or vwap <= 0 or observation_anchor in (None, ""):
            return None
        try:
            observation_ts = datetime.fromisoformat(
                _normalize_thesis_anchor(observation_anchor)
            )
        except (TypeError, ValueError, OverflowError):
            return None
        engine = self._indicator_engine
        getter = getattr(engine, "get_history", None)
        if not callable(getter):
            return None
        try:
            rows = getter(symbol, field="bars")
        except TypeError:
            try:
                rows = getter(symbol)
            except Exception:
                return None
        except Exception:
            return None
        if not rows:
            return None

        def _bar_timestamp(raw: Any) -> datetime:
            """Order replay chronologically; never let a later bar change earlier VWAP."""
            if isinstance(raw, Mapping):
                value = raw.get("timestamp") or raw.get("date") or raw.get("time")
                if value not in (None, ""):
                    try:
                        return datetime.fromisoformat(_normalize_thesis_anchor(value))
                    except (TypeError, ValueError, OverflowError):
                        pass
            return datetime.max.replace(tzinfo=timezone.utc)

        raw_lookback = os.getenv("VWAP_THESIS_RECOVERY_LOOKBACK_BARS")
        lookback: int | None = None
        if raw_lookback not in (None, ""):
            try:
                lookback = int(float(raw_lookback))
            except (TypeError, ValueError):
                lookback = None
            if lookback is not None:
                lookback = max(5, min(120, lookback))
        session_rows: list[tuple[Any, float, float, float, float]] = []
        # A repeated candle must not receive extra VWAP weight. Conflicting
        # completed versions make cumulative recovery ambiguous: fail closed.
        seen_bars: dict[datetime, tuple[float, float, float, float, float]] = {}
        cumulative_turnover = 0.0
        cumulative_volume = 0.0
        for raw in sorted(rows, key=_bar_timestamp):
            if not isinstance(raw, Mapping):
                continue
            if not is_observed_completed_row(raw):
                continue
            timestamp = raw.get("timestamp") or raw.get("date") or raw.get("time")
            if timestamp in (None, ""):
                continue
            if _resolve_session_token({}, timestamp) != session_scope:
                continue
            try:
                row_ts = datetime.fromisoformat(_normalize_thesis_anchor(timestamp))
            except (TypeError, ValueError, OverflowError):
                continue
            if row_ts > observation_ts:
                continue
            try:
                row_open = float(raw.get("open") or 0.0)
                row_high = float(raw.get("high") or raw.get("close") or 0.0)
                row_low = float(raw.get("low") or 0.0)
                row_close = float(raw.get("close") or 0.0)
                row_volume = float(raw.get("volume") or 0.0)
            except (TypeError, ValueError):
                continue
            if (
                not all(
                    math.isfinite(value)
                    for value in (row_open, row_high, row_low, row_close, row_volume)
                )
                or min(row_open, row_high, row_low, row_close) <= 0
                or row_volume < 0
                or not (
                    row_low <= row_open <= row_high
                    and row_low <= row_close <= row_high
                )
            ):
                continue
            values = (row_open, row_high, row_low, row_close, row_volume)
            previous = seen_bars.get(row_ts)
            if previous is not None:
                if previous != values:
                    LOGGER.debug(
                        "VWAP_THESIS_RECOVERY_CONFLICT symbol=%s bar=%s",
                        symbol,
                        row_ts,
                    )
                    return None
                continue
            seen_bars[row_ts] = values
            # A candle without traded volume cannot establish a VWAP touch.
            if row_volume == 0:
                continue
            typical_price = (row_high + row_low + row_close) / 3.0
            cumulative_turnover += typical_price * row_volume
            cumulative_volume += row_volume
            session_rows.append(
                (
                    timestamp,
                    row_open,
                    row_low,
                    row_close,
                    cumulative_turnover / cumulative_volume,
                )
            )
        recovery_rows = session_rows if lookback is None else session_rows[-lookback:]
        for timestamp, row_open, row_low, row_close, row_vwap in reversed(
            recovery_rows
        ):
            if (
                row_close < row_vwap
                or row_open < row_vwap
                or row_low < row_vwap
            ):
                return _normalize_thesis_anchor(timestamp)
        return None

    def _evaluate_signal(
        self,
        symbol: str,
        indicators: dict[str, Any],
        current_price: float,
        position: Any | None = None,
    ) -> EliteSignal | None:
        """Args: symbol, indicators, current_price, position. Returns: EliteSignal|None. Raises: Exception."""
        # Keep the data package out of strategy/config bootstrap.
        from nifty_scalper_bot.data.normalizers import is_observed_completed_row

        del position
        try:
            self._no_vote("stale_or_invalid_data")
            # Use the same finite, positive reference priority as SMC.
            # Nonzero NaN/Inf/negative values must not hide a valid fallback.
            vwap = 0.0
            vwap_source = None
            for key, value in (
                ("exchange_vwap", indicators.get("exchange_vwap")),
                ("session_vwap", indicators.get("session_vwap")),
                ("vwap", indicators.get("vwap")),
            ):
                try:
                    candidate = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(candidate) and candidate > 0:
                    vwap = candidate
                    vwap_source = key
                    break
            atr = float(indicators.get("atr") or 0.0)
            close = float(indicators.get("close") or current_price)
            open_price = float(indicators.get("open") or current_price)
            high = float(indicators.get("high") or current_price)
            low = float(indicators.get("low") or current_price)
            vol = float(indicators.get("volume") or 0.0)
            avg_vol = float(indicators.get("avg_volume") or 0.0)
            spread_pct = float(indicators.get("spread_pct") or 0.0)
            # Non-finite market observations are not low-spread, high-volume
            # or momentum confirmation. Missing optional fields retain their
            # previous defaults; explicitly malformed values cannot vote.
            if not all(
                math.isfinite(value)
                for value in (
                    current_price,
                    atr,
                    close,
                    open_price,
                    high,
                    low,
                    vol,
                    avg_vol,
                    spread_pct,
                )
            ):
                self._no_vote("invalid_option_market_data")
                return None
            # Completed premium OHLC must describe a possible candle before
            # its high/low can arm a VWAP reclaim or its body a continuation.
            # Flat-price traded bars remain valid (low == high).
            if (
                min(open_price, high, low, close) <= 0
                or not (low <= open_price <= high and low <= close <= high)
            ):
                self._no_vote("invalid_option_candle_geometry")
                return None
            # Futures volume can corroborate a traded option setup, but cannot
            # create a premium reclaim/continuation from an untraded candle.
            # Check before arming a thesis to avoid carrying stale price state
            # into a later legitimate option bar.
            if vol <= 0:
                self._no_vote("option_candle_no_trades")
                return None
            spot_ctx = (
                indicators.get("spot_context")
                if isinstance(indicators.get("spot_context"), dict)
                else {}
            )
            fut_ctx = (
                indicators.get("futures_context")
                if isinstance(indicators.get("futures_context"), dict)
                else {}
            )
            direction = str(
                indicators.get("direction_bias")
                or indicators.get("underlying_direction_bias")
                or spot_ctx.get("direction_bias")
                or fut_ctx.get("direction_bias")
                or ""
            ).upper()
            underlying_direction = str(
                indicators.get("underlying_direction_bias")
                or indicators.get("direction_bias")
                or spot_ctx.get("underlying_direction_bias")
                or spot_ctx.get("direction_bias")
                or fut_ctx.get("underlying_direction_bias")
                or fut_ctx.get("direction_bias")
                or ""
            ).upper()
            # Never let generic option bias impersonate explicit underlying evidence.
            explicit_underlying_direction = str(
                indicators.get("underlying_direction_bias")
                or spot_ctx.get("underlying_direction_bias")
                or fut_ctx.get("underlying_direction_bias")
                or ""
            ).upper()
            context_age_seconds = resolve_context_age_seconds(indicators)
            # An explicit canonical zero or invalid value must not be
            # replaced by a stronger, potentially older component observation.
            raw_confidence = indicators.get(
                "underlying_direction_confidence",
                spot_ctx.get(
                    "underlying_direction_confidence",
                    fut_ctx.get("underlying_direction_confidence", 0.0),
                ),
            )
            try:
                underlying_direction_confidence = float(raw_confidence)
                if isinstance(raw_confidence, bool) or not 0.0 <= underlying_direction_confidence <= 1.0:
                    underlying_direction_confidence = 0.0
            except (TypeError, ValueError, OverflowError):
                underlying_direction_confidence = 0.0

            def _optional_float(value: Any) -> float | None:
                try:
                    if value is None:
                        return None
                    number = float(value)
                    return number if math.isfinite(number) else None
                except (TypeError, ValueError, OverflowError):
                    return None

            def prior_premium_geometry(row: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
                # The same completed candle geometry is required by the strict
                # breakout, optional VWAP retest and pullback extension paths.
                try:
                    row_open, row_high, row_low, row_close = (
                        float(row[key]) for key in ("open", "high", "low", "close")
                    )
                except (KeyError, TypeError, ValueError, OverflowError):
                    return None
                if not all(
                    math.isfinite(value) and value > 0
                    for value in (row_open, row_high, row_low, row_close)
                ):
                    return None
                if not (row_low <= row_open <= row_high and row_low <= row_close <= row_high):
                    return None
                return row_open, row_high, row_low, row_close

            futures_vwap_slope = _optional_float(indicators.get("futures_vwap_slope"))
            # Keep quote-counter deltas for diagnostics, never silently treat
            # them as a verified completed-minute volume confirmation.
            quote_counter_volume_ratio = _optional_float(indicators.get("futures_volume_ratio"))
            futures_volume_ratio = quote_counter_volume_ratio
            futures_volume_source = "legacy_quote_counter" if futures_volume_ratio is not None else "unavailable"
            futures_completed_bar_age_s: float | None = None
            vwap_stddev = _optional_float(indicators.get("vwap_stddev"))
            if vwap_stddev is None:
                vwap_stddev = _optional_float(indicators.get("vwap_std"))
            futures_slope_bps = (
                None if futures_vwap_slope is None else futures_vwap_slope * 100.0
            )
            option_volume_ratio = vol / avg_vol if avg_vol > 0 else None
            if self._trend_momentum_enabled and (
                vwap_source not in {"exchange_vwap", "session_vwap"}
                or not math.isfinite(vwap)
                or vwap <= 0
            ):
                self._no_vote("trend_momentum_session_vwap_unavailable")
                return None
            if current_price <= 0 or vwap <= 0:
                self._no_vote("missing_vwap")
                LOGGER.debug("STRATEGY_NO_VOTE strategy=VWAPPro reason=missing_vwap")
                return None

            required_data_present = bool(vwap > 0 and atr >= 0)
            max_data_age = 45.0 if self._uses_live_entry_policy else 120.0
            raw_data_age = indicators.get("data_age_seconds", 0.0)
            data_age = _optional_float(raw_data_age)
            stale_data = (
                bool(indicators.get("stale_data_used"))
                or isinstance(raw_data_age, bool)
                or data_age is None
                or not 0.0 <= data_age <= max_data_age
            )
            # A stale premium candle must not prime a VWAP thesis. The runner
            # has a separate safety veto, but this strategy is responsible for
            # qualifying its own evidence before creating a candidate.
            if stale_data:
                self._no_vote("stale_or_invalid_data")
                return None
            # The authoritative context resolver can explicitly mark otherwise
            # recent snapshots unusable (e.g., stale source tick/provenance).
            # Never override that negative verdict with a small numeric age.
            if indicators.get("context_fresh") is False:
                self._no_vote(
                    "underlying_direction_unavailable"
                    if indicators.get("direction_resolution_reason")
                    == "fresh_underlying_direction_unresolved"
                    else "underlying_context_stale"
                )
                return None
            symbol_upper = str(symbol or "").upper()
            preliminary_side = (
                "CE"
                if symbol_upper.endswith("CE")
                else "PE"
                if symbol_upper.endswith("PE")
                else ""
            )
            strong_fresh_trend_context = bool(
                preliminary_side in {"CE", "PE"}
                and underlying_direction == preliminary_side
                and underlying_direction_confidence
                >= self._early_trend_min_context_conf
                and context_age_seconds <= self._early_trend_max_context_age
            )
            effective_quality_max_distance_atr = (
                self._trend_quality_max_distance_atr
                if strong_fresh_trend_context
                else self._quality_max_distance_atr
            )
            # The buy-side book, not an earlier last trade, owns an executable
            # continuation price. Recover only an otherwise false LTP veto:
            # the ask must satisfy the original (stricter) continuation limits
            # with its own ATR floor, and every subsequent proof still applies.
            observed_ltp = current_price
            # Use one quote and one spread policy from recovery through emission.
            bid = _optional_float(indicators.get("bid"))
            ask = _optional_float(indicators.get("ask"))
            max_spread_pct = canonical_max_spread_pct()
            rebreak_quote_valid = (
                bid is not None and ask is not None
                and 0 < bid < ask
                and indicators.get("data_age_seconds") is not None
                and data_age is not None
                and 0 <= data_age <= self._early_trend_max_context_age
                and indicators.get("tradable_quote") is not False
                and indicators.get("quote_depth_valid") is not False
                and (ask - bid) / bid * 100.0 <= max_spread_pct
            )
            trend_momentum_regime = normalize_regime(
                indicators.get("regime") or indicators.get("market_regime")
            )
            pilot_pending = bool(
                self._guarded_vwap_pilot
                and trend_momentum_regime is MarketRegime.TREND
                and indicators.get("regime_transition_pending") is True
                and normalize_regime(indicators.get("regime_stable")) in {MarketRegime.RANGE, MarketRegime.UNKNOWN}
                and normalize_regime(indicators.get("regime_raw")) is MarketRegime.TREND
            )
            context_native = bool(
                indicators.get("regime_context_only") is True
                and indicators.get("regime_gate_allowed") is True
            )
            if context_native and not (
                self._strict_continuation_enabled
                and indicators.get("context_fresh") is True
                and indicators.get("direction_transition") is False
                and indicators.get("direction_resolution_reason") == "spot_futures_agree"
                and explicit_underlying_direction == preliminary_side
                and strong_fresh_trend_context
                and indicators.get("tradable_quote") is True
                and indicators.get("quote_depth_valid") is True
                and rebreak_quote_valid
            ):
                # Keep the same admission predicate, but identify its first
                # failed proof. A single direction-or-book label concealed
                # whether an apparent reversal was actually side-conflicted.
                if not self._strict_continuation_enabled:
                    reason = "vwap_native_strict_proof_disabled"
                elif indicators.get("context_fresh") is not True:
                    reason = "vwap_native_context_unconfirmed"
                elif indicators.get("direction_transition") is not False:
                    reason = "vwap_native_direction_transition"
                elif indicators.get("direction_resolution_reason") != "spot_futures_agree":
                    reason = "vwap_native_source_unconfirmed"
                elif explicit_underlying_direction not in {"CE", "PE"}:
                    reason = "vwap_native_direction_unconfirmed"
                elif explicit_underlying_direction != preliminary_side:
                    reason = "vwap_native_direction_conflict"
                elif not strong_fresh_trend_context:
                    reason = "vwap_native_direction_quality_unconfirmed"
                else:
                    reason = "vwap_native_quote_unconfirmed"
                self._no_vote(reason)
                return None
            guarded_retest = bool(
                (
                    (self._guarded_vwap_replay or self._guarded_vwap_pilot)
                    and trend_momentum_regime is MarketRegime.UNKNOWN
                    or pilot_pending
                )
                and indicators.get("regime_guarded_vwap_retest_only") is True
                and indicators.get("regime_gate_allowed") is True
                and self._strict_continuation_enabled
                and not self._research_adaptive_continuation_distance
                and not self._research_local_anchor
                and indicators.get("context_fresh") is True
                and indicators.get("direction_transition") is False
                and indicators.get("direction_resolution_reason") == "spot_futures_agree"
                and explicit_underlying_direction == preliminary_side
                and strong_fresh_trend_context
                and indicators.get("tradable_quote") is True
                and indicators.get("quote_depth_valid") is True
                and rebreak_quote_valid
            )
            guarded_unknown = guarded_retest and trend_momentum_regime is MarketRegime.UNKNOWN
            if indicators.get("regime_guarded_vwap_retest_only") is True and not guarded_retest:
                self._no_vote("vwap_guarded_unknown_evidence_unconfirmed")
                return None
            if guarded_unknown:
                # Local strategy proof only; canonical raw regime remains UNKNOWN.
                trend_momentum_regime = MarketRegime.TREND
            native_trend_context = (
                trend_momentum_regime is MarketRegime.TREND or context_native
            )
            executable_distance_recovered = False
            atr_safe = max(atr, observed_ltp * 0.01, 1.0)
            distance_atr_reference = atr_safe
            if (
                self._uses_live_entry_policy
                and self._strict_continuation_enabled
                and native_trend_context
                and vwap_source in {"exchange_vwap", "session_vwap"}
                and strong_fresh_trend_context
                and explicit_underlying_direction == preliminary_side
                and close > open_price >= vwap
                and low >= vwap
                and rebreak_quote_valid
                and vwap < bid and ask < observed_ltp
            ):
                ask_atr = max(atr, ask * 0.01, 1.0)
                ltp_band = max(
                    self._max_distance_fraction,
                    self._max_atr_distance_mult * atr_safe / vwap,
                )
                ask_band = max(
                    self._max_distance_fraction,
                    self._max_atr_distance_mult * ask_atr / vwap,
                )
                executable_distance_recovered = bool(
                    (
                        (observed_ltp - vwap) / vwap > ltp_band
                        or (observed_ltp - vwap) / atr_safe > self._quality_max_distance_atr
                    )
                    and (ask - vwap) / vwap <= ask_band
                    and (ask - vwap) / ask_atr <= self._quality_max_distance_atr
                )
                if executable_distance_recovered:
                    current_price = ask
                    distance_atr_reference = ask_atr
            distance_points = abs(current_price - vwap)
            distance_pct = distance_points / max(vwap, 1e-9)
            distance_atr = distance_points / distance_atr_reference
            configured_proximity_pct = max(0.0, float(self._cfg.proximity_pct))
            configured_proximity_fraction = configured_proximity_pct / 100.0
            near_configured_vwap = distance_pct <= configured_proximity_fraction
            allowed_distance = max(
                self._max_distance_fraction,
                self._max_atr_distance_mult * distance_atr_reference / max(vwap, 1e-9),
            )
            vwap_distance_sigma = (
                distance_points / vwap_stddev
                if vwap_stddev is not None and vwap_stddev > 0
                else None
            )
            bar_anchor = next(
                (
                    indicators.get(key)
                    for key in (
                        "latest_bar_ts",
                        "bar_timestamp",
                        "setup_candle_timestamp",
                    )
                    if indicators.get(key) not in (None, "")
                ),
                None,
            )
            symbol_scope = str(symbol or "").strip().upper()
            if "futures_completed_bar_volume_ready" in indicators:
                # This production contract supersedes the per-callback quote
                # delta only when the futures identity, source, completed bar
                # and its causal relationship to the option bar are verified.
                futures_volume_ratio = None
                futures_volume_source = "completed_bar_unavailable"
                provenance = indicators.get("futures_completed_bar_volume_provenance")
                volume_future = str(
                    indicators.get("futures_completed_bar_volume_symbol") or ""
                ).strip().upper()
                active_future = str(
                    indicators.get("active_futures_symbol") or ""
                ).strip().upper()
                if (
                    indicators.get("futures_completed_bar_volume_ready") is True
                    and isinstance(provenance, Mapping)
                    and provenance.get("ready") is True
                    and provenance.get("reason") == "verified"
                    and provenance.get("source") == "completed_futures_1m_bars"
                    and (provenance.get("baseline_count") or 0) >= 5
                    and volume_future
                    and (not active_future or volume_future == active_future)
                    and bar_anchor is not None
                ):
                    try:
                        future_bar_ts = datetime.fromisoformat(
                            _normalize_thesis_anchor(provenance.get("bar_timestamp"))
                        )
                        option_bar_ts = datetime.fromisoformat(
                            _normalize_thesis_anchor(bar_anchor)
                        )
                        futures_completed_bar_age_s = (
                            option_bar_ts - future_bar_ts
                        ).total_seconds()
                        verified_ratio = _optional_float(provenance.get("ratio"))
                        if (
                            verified_ratio is not None
                            and verified_ratio >= 0
                            and 0 <= futures_completed_bar_age_s <= 120
                        ):
                            futures_volume_ratio = verified_ratio
                            futures_volume_source = "verified_completed_futures_1m"
                        else:
                            futures_volume_source = "completed_bar_stale_or_future"
                    except (TypeError, ValueError, OverflowError, OSError):
                        futures_volume_source = "completed_bar_timestamp_invalid"
            # A touch may change the durable setup identity before any entry
            # gate is reached. Load the same canonical completed-bar proof for
            # that state change and reuse it later if the entry profile needs it.
            def completed_signal_history() -> list[Mapping[str, Any]]:
                getter = getattr(self._indicator_engine, "get_history", None)
                try:
                    bars = getter(symbol, count=21, field="bars") if callable(getter) else []
                    bar = bars[-1] if bars else None
                    if not (
                        isinstance(bar, Mapping)
                        and is_observed_completed_row(bar)
                        and bar.get("is_complete") is True
                        and bar_anchor is not None
                        and bar.get("timestamp") is not None
                        and _normalize_thesis_anchor(bar["timestamp"])
                        == _normalize_thesis_anchor(bar_anchor)
                        and is_observed_completed_row(indicators)
                        and float(bar["open"]) == open_price
                        and float(bar["close"]) == close
                        and float(bar["high"]) == high
                        and float(bar["low"]) == low
                    ):
                        return []
                    observed_volume = float(bar["volume"])
                    if not math.isfinite(observed_volume) or observed_volume <= 0:
                        return []
                    return list(bars)
                except (TypeError, ValueError, AttributeError, IndexError, KeyError, OverflowError):
                    return []

            last_bars = []
            confirmed_bar = None
            thesis_touch = bool(
                bar_anchor is not None and (close < vwap or open_price < vwap or low < vwap)
            )
            if thesis_touch and self._uses_live_entry_policy and self._strict_continuation_enabled:
                last_bars = completed_signal_history()
                if not last_bars:
                    self._no_vote(
                        "trend_momentum_bar_unconfirmed"
                        if self._trend_momentum_enabled else "vwap_signal_bar_unconfirmed"
                    )
                    return None

            session_scope = _resolve_session_token(indicators, bar_anchor)
            thesis_scope = (symbol_scope, session_scope)
            thesis_recovered_from_history = False
            thesis_anchor = self._thesis_anchor_by_scope.get(thesis_scope)
            if not thesis_anchor:
                recovered_anchor = self._recover_thesis_anchor_from_history(
                    symbol,
                    session_scope=session_scope,
                    vwap=vwap,
                    observation_anchor=bar_anchor,
                )
                if recovered_anchor:
                    thesis_anchor = recovered_anchor
                    thesis_recovered_from_history = True
                    self._thesis_anchor_by_scope[thesis_scope] = recovered_anchor
                    LOGGER.info(
                        "VWAP_THESIS_RECOVERED symbol=%s session=%s anchor=%s source=own_completed_history",
                        symbol_scope,
                        session_scope,
                        recovered_anchor,
                        extra={
                            "event": "VWAP_THESIS_RECOVERED",
                            "symbol": symbol_scope,
                            "session": session_scope,
                            "anchor": recovered_anchor,
                            "source": "own_completed_history",
                        },
                    )
            # Neither a delayed reset nor a delayed continuation may use a
            # thesis established after its own completed observation.
            if bar_anchor is not None and thesis_anchor:
                try:
                    observation_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(bar_anchor)
                    )
                    armed_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(thesis_anchor)
                    )
                except (TypeError, ValueError, OverflowError):
                    # Legacy non-temporal anchors retain their old behavior.
                    pass
                else:
                    if observation_ts < armed_ts:
                        self._no_vote("vwap_thesis_observation_out_of_order")
                        return None
            if thesis_touch:
                reset_anchor = _normalize_thesis_anchor(bar_anchor)
                self._thesis_anchor_by_scope[thesis_scope] = reset_anchor
                thesis_anchor = reset_anchor

            overextended = bool(
                distance_pct > allowed_distance
                or distance_atr > effective_quality_max_distance_atr
            )
            retest_extension_candidate = bool(
                overextended
                and self._trend_retest_extension_enabled
                and vwap_source in {"exchange_vwap", "session_vwap"}
                and strong_fresh_trend_context
                and distance_atr <= self._trend_retest_extension_max_atr
                and distance_pct <= allowed_distance * 1.25
            )
            # Research v2: the existing adaptive ATR trial must be able to
            # challenge the earlier percentage veto, but only for strict
            # TREND continuation and never for an extended reclaim.
            fraction_extension_candidate = bool(
                self._research_adaptive_continuation_distance
                and self._strict_continuation_enabled
                and not retest_extension_candidate
                and vwap_source in {"exchange_vwap", "session_vwap"}
                and native_trend_context
                and strong_fresh_trend_context
                and explicit_underlying_direction == preliminary_side
                and current_price > vwap
                and low >= vwap
                and close > open_price >= vwap
                and distance_pct > allowed_distance
                and distance_atr <= effective_quality_max_distance_atr
            )
            continuation_allowed_distance = (
                max(allowed_distance, effective_quality_max_distance_atr * atr_safe / vwap)
                if fraction_extension_candidate else allowed_distance
            )
            # Explicit underlying direction owns alignment; generic bias is a
            # fallback only when no usable underlying direction is available.
            bias = (
                underlying_direction
                if underlying_direction in {"CE", "PE"}
                else direction
            )
            is_live = self._uses_live_entry_policy
            require_alignment_live = str(
                os.getenv("VWAP_PRO_REQUIRE_UNDERLYING_ALIGNMENT_LIVE", "true")
            ).lower() in {"1", "true", "yes", "on"}
            require_alignment_shadow = str(
                os.getenv("VWAP_PRO_REQUIRE_UNDERLYING_ALIGNMENT_SHADOW", "false")
            ).lower() in {"1", "true", "yes", "on"}
            context_fresh = (
                indicators.get("context_fresh") is not False
                and context_age_seconds
                <= float(os.getenv("VWAP_CONTEXT_MAX_AGE_SECONDS", "120") or "120")
            )
            if overextended and not (retest_extension_candidate or fraction_extension_candidate):
                # This branch already returns None. Attribute only a proven
                # structural conflict; keep the same hard distance limits,
                # anchor updates and extension-candidate behavior.
                if close < vwap:
                    self._no_vote("vwap_thesis_reset")
                    return None
                if (
                    ((is_live and require_alignment_live)
                     or (not is_live and require_alignment_shadow))
                    and preliminary_side in {"CE", "PE"}
                    and bias in {"CE", "PE"}
                    and bias != preliminary_side
                    and context_fresh
                ):
                    self._no_vote("underlying_direction_conflict")
                    return None
                # Preserve the strict entry veto, but make repeated live
                # rejections quantitatively auditable without logging every
                # quote update. A 60-second per-contract sample distinguishes
                # the percentage band from the independent ATR quality limit.
                log_throttled(
                    LOGGER,
                    f"vwap_distance_outside_band:{symbol_scope}",
                    "VWAP_DISTANCE_REJECTED symbol=%s premium=%.4f vwap=%.4f distance_fraction=%.4f allowed_fraction=%.4f distance_atr=%.3f allowed_atr=%.3f fraction_failed=%s atr_failed=%s trend_confirmed=%s futures_volume_source=%s completed_ratio=%s quote_counter_ratio=%s "
                    "vwap_source=%s retest_extension_enabled=%s extension_max_atr=%.3f extension_max_fraction=%.4f extension_atr_failed=%s extension_fraction_failed=%s bid=%s ask=%s",
                    symbol_scope,
                    current_price,
                    vwap,
                    distance_pct,
                    allowed_distance,
                    distance_atr,
                    effective_quality_max_distance_atr,
                    distance_pct > allowed_distance,
                    distance_atr > effective_quality_max_distance_atr,
                    strong_fresh_trend_context,
                    futures_volume_source,
                    _fmt_optional(futures_volume_ratio, 4),
                    _fmt_optional(quote_counter_volume_ratio, 4),
                    vwap_source,
                    self._trend_retest_extension_enabled,
                    self._trend_retest_extension_max_atr,
                    allowed_distance * 1.25,
                    distance_atr > self._trend_retest_extension_max_atr,
                    distance_pct > allowed_distance * 1.25,
                    _fmt_optional(bid, 4),
                    _fmt_optional(ask, 4),
                    interval_sec=60.0,
                    extra={
                        "event": "VWAP_DISTANCE_REJECTED",
                        "symbol": symbol_scope,
                        "option_premium": current_price,
                        "option_vwap": vwap,
                        "vwap_source": vwap_source,
                        "distance_fraction": distance_pct,
                        "allowed_fraction": allowed_distance,
                        "distance_atr": distance_atr,
                        "allowed_atr": effective_quality_max_distance_atr,
                        "fraction_failed": distance_pct > allowed_distance,
                        "atr_failed": distance_atr > effective_quality_max_distance_atr,
                        "underlying_trend_confirmed": strong_fresh_trend_context,
                        "futures_volume_source": futures_volume_source,
                        "futures_completed_bar_ratio": futures_volume_ratio,
                        "futures_completed_bar_age_s": futures_completed_bar_age_s,
                        "futures_quote_counter_ratio": quote_counter_volume_ratio,
                        "retest_extension_enabled": self._trend_retest_extension_enabled,
                        "extension_max_atr": self._trend_retest_extension_max_atr,
                        "extension_max_fraction": allowed_distance * 1.25,
                        "extension_atr_failed": distance_atr > self._trend_retest_extension_max_atr,
                        "extension_fraction_failed": distance_pct > allowed_distance * 1.25,
                        "bid": bid,
                        "ask": ask,
                    },
                )
                self._no_vote("distance_outside_band")
                LOGGER.debug("STRATEGY_NO_VOTE strategy=VWAPPro reason=overextended")
                return None
            if spread_pct > max_spread_pct:
                self._no_vote("wide_spread")
                LOGGER.debug("STRATEGY_NO_VOTE strategy=VWAPPro reason=wide_spread")
                return None

            reasons: list[str] = []
            contract_side, option_premium_domain, _ = resolve_signal_domain(
                symbol, indicators
            )
            trend_alignment = False
            pullback_flag = False
            continuation_confirmed = False

            if contract_side not in {"CE", "PE"}:
                fallback_side = str(indicators.get("direction_bias") or "").upper()
                if fallback_side in {"CE", "PE"}:
                    contract_side = fallback_side
                elif symbol.upper().endswith("CE"):
                    contract_side = "CE"
                    reasons.append("symbol_side_fallback")
                elif symbol.upper().endswith("PE"):
                    contract_side = "PE"
                    reasons.append("symbol_side_fallback")
                else:
                    self._no_vote("unknown_contract_side")
                    LOGGER.debug(
                        "STRATEGY_NO_VOTE strategy=VWAPPro reason=unknown_contract_side"
                    )
                    return None
            if not option_premium_domain:
                self._no_vote("invalid_price_domain")
                return None
            # The native context check above is bound to the symbol suffix.
            # Do not reuse it for a differently resolved contract side.
            if context_native and contract_side != preliminary_side:
                self._no_vote("vwap_native_contract_side_mismatch")
                return None

            if close < vwap:
                self._no_vote("vwap_thesis_reset")
                return None
            thesis_anchor = self._thesis_anchor_by_scope.get(thesis_scope) or thesis_anchor
            if not thesis_anchor:
                self._no_vote("vwap_thesis_not_armed")
                return None

            premium_above_vwap = close >= vwap
            candle_body = abs(close - open_price)
            momentum_continuation_confirmed = bool(
                close > open_price and candle_body >= (0.35 * atr_safe)
            )
            reclaim_from_below = bool(
                low <= (vwap - (atr_safe * self._reclaim_min_depth_atr))
                and close >= vwap
            )
            if self._allow_pullback and reclaim_from_below:
                pullback_flag = True

            penetration_atr = max(0.0, close - vwap) / atr_safe
            penetration_confirmed = bool(
                premium_above_vwap
                and penetration_atr >= self._min_penetration_atr
            )
            # A static hold above VWAP does not prove bullish continuation
            # when the traded premium candle closes flat or bearish.
            continuation_hold_confirmed = bool(
                close > open_price
                and open_price >= vwap
                and low >= vwap
                and close >= vwap
                and penetration_confirmed
            )
            continuation_confirmed = bool(
                momentum_continuation_confirmed or continuation_hold_confirmed
            )

            vol_support = bool(
                option_volume_ratio is not None
                and option_volume_ratio >= self._option_volume_min_ratio
            )
            fut_vol_support = bool(
                futures_volume_ratio is not None
                and futures_volume_ratio >= self._futures_volume_min_ratio
            )
            log_throttled(
                LOGGER,
                f"vwap_futures_volume_evidence:{symbol_scope}",
                "VWAP_FUTURES_VOLUME_EVIDENCE symbol=%s source=%s completed_ratio=%s quote_counter_ratio=%s completed_bar_age_s=%s snapshot_option_volume_support=%s futures_volume_support=%s",
                symbol_scope,
                futures_volume_source,
                _fmt_optional(futures_volume_ratio, 4),
                _fmt_optional(quote_counter_volume_ratio, 4),
                _fmt_optional(futures_completed_bar_age_s, 1),
                vol_support,
                fut_vol_support,
                interval_sec=60.0,
                extra={
                    "event": "VWAP_FUTURES_VOLUME_EVIDENCE",
                    "symbol": symbol_scope,
                    "volume_source": futures_volume_source,
                    "volume_confirmation_stage": "completed_bar_corroboration",
                    "volume_confirmation_eligible": fut_vol_support,
                },
            )
            if bias in {"CE", "PE"}:
                trend_alignment = bias == contract_side
                if not trend_alignment:
                    reasons.append("direction_conflict")

            if futures_slope_bps is None:
                slope_support = False
                reasons.append("futures_slope_unavailable")
            elif abs(futures_slope_bps) < self._futures_slope_min_bps:
                slope_support = False
                reasons.append("futures_slope_below_floor")
            else:
                slope_support = (
                    (contract_side == "CE" and futures_slope_bps > 0)
                    or (contract_side == "PE" and futures_slope_bps < 0)
                )
                if not slope_support:
                    reasons.append("futures_slope_conflict")
            horizon_research_candidate = bool(
                self._horizon_disagreement_research_enabled
                and indicators.get("horizon_disagreement") is True
                and indicators.get("horizon_data_reliable") is True
                and futures_slope_bps is not None
                and not slope_support
                and "futures_slope_conflict" in reasons
            )
            if horizon_research_candidate:
                # Session slope lag is background bias, not missing data.
                # Pullback/rebreak, quote, volume and opposing-flow gates stay.
                slope_support = True
                reasons.append("horizon_disagreement_research_candidate")

            hard_conflict = bool(
                (
                    (is_live and require_alignment_live)
                    or ((not is_live) and require_alignment_shadow)
                )
                and not trend_alignment
                and context_fresh
            )
            if hard_conflict:
                self._no_vote("underlying_direction_conflict")
                return None

            trend_regime_eligible = strategy_regime_eligible(
                "VWAPPro", trend_momentum_regime, symbol=symbol, context=indicators
            )
            directional_volatile = trend_momentum_regime == MarketRegime.VOLATILE
            if directional_volatile and not trend_regime_eligible:
                self._no_vote(
                    "trend_momentum_regime_not_trend"
                    if self._trend_momentum_enabled else "vwap_quality_regime_not_trend"
                )
                return None
            if directional_volatile and (
                not self._strict_continuation_enabled
                or retest_extension_candidate
                or pullback_flag
                or not continuation_confirmed
            ):
                self._no_vote("vwap_volatile_retest_required")
                return None
            live_neutral_slope_candidate = bool(
                is_live
                and self._live_neutral_slope_enabled
                and not slope_support
                and futures_slope_bps is not None
                and abs(futures_slope_bps) < self._futures_slope_min_bps
                and (
                    (contract_side == "CE" and futures_slope_bps >= 0)
                    or (contract_side == "PE" and futures_slope_bps <= 0)
                )
            )
            premium_momentum_required = bool(
                self._trend_momentum_enabled
                or directional_volatile
                or live_neutral_slope_candidate
                or retest_extension_candidate
            )
            if (
                live_neutral_slope_candidate
                or retest_extension_candidate
                or directional_volatile
            ) and vwap_source not in {
                "exchange_vwap",
                "session_vwap",
            }:
                self._no_vote("trend_momentum_session_vwap_unavailable")
                return None
            trend_momentum_close_location: float | None = None
            completed_option_rvol: float | None = None
            trend_momentum_volume_baseline_bars: int | None = None
            trend_momentum_retest_confirmed: bool | None = None
            trend_momentum_prior_session_vwap: float | None = None
            if premium_momentum_required:
                if not trend_regime_eligible:
                    self._no_vote("trend_momentum_regime_not_trend")
                    return None
                if not native_trend_context and not slope_support:
                    self._no_vote("futures_slope_not_aligned")
                    return None
                # The native context path already proved the exact resolved
                # side and the same fresh explicit direction/confidence above.
                if not context_native:
                    if explicit_underlying_direction != contract_side:
                        self._no_vote("trend_momentum_underlying_not_confirmed")
                        return None
                    if not strong_fresh_trend_context:
                        self._no_vote("trend_momentum_underlying_quality_unconfirmed")
                        return None

            strict_continuation_bar_required = bool(
                self._strict_continuation_enabled
                and continuation_confirmed
                and not pullback_flag
            )
            if premium_momentum_required or self._require_finalized_signal_bar or strict_continuation_bar_required or context_native:
                # One completed-bar proof owns both thesis mutation and entry.
                if not last_bars:
                    last_bars = completed_signal_history()
                confirmed_bar = last_bars[-1] if last_bars else None
                if confirmed_bar is None or low >= high:
                    self._no_vote(
                        "trend_momentum_bar_unconfirmed"
                        if premium_momentum_required
                        else "vwap_signal_bar_unconfirmed"
                    )
                    return None
                confirmed_high = float(confirmed_bar["high"])
                confirmed_low = float(confirmed_bar["low"])
                confirmed_volume = float(confirmed_bar["volume"])

            trend_retest_extension_confirmed = False
            if premium_momentum_required:
                # Defer only the body-size floor. The guarded path below
                # cannot emit without a completed retest and executable rebreak.
                if not momentum_continuation_confirmed and not (
                    guarded_retest and continuation_hold_confirmed
                    and slope_support and not retest_extension_candidate
                ):
                    self._no_vote("trend_momentum_premium_not_confirmed")
                    return None
                trend_momentum_close_location = (
                    (close - confirmed_low) / (confirmed_high - confirmed_low)
                )
                if trend_momentum_close_location < 0.70:
                    self._no_vote("trend_momentum_weak_close")
                    return None

            # A strong slope can skip the optional momentum profile, but a
            # strict breakout still needs the same causal volume observations.
            if premium_momentum_required or (
                strict_continuation_bar_required and native_trend_context
            ):
                # Current signal volume must never inflate its own reference mean.
                # Only completed option bars from the same recent session qualify.
                try:
                    current_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(confirmed_bar["timestamp"])
                    )
                    prior_bars = []
                    previous_volume_ts = None
                    for prior in last_bars[:-1]:
                        if (
                            not isinstance(prior, Mapping)
                            or prior.get("is_complete") is not True
                            or prior.get("is_provisional") is True
                        ):
                            continue
                        ts = datetime.fromisoformat(
                            _normalize_thesis_anchor(prior.get("timestamp"))
                        )
                        age = (current_ts - ts).total_seconds()
                        volume = float(prior["volume"])
                        if (
                            ts.date() == current_ts.date()
                            and 0 < age <= 1800
                            and math.isfinite(volume)
                            and volume > 0
                        ):
                            if not is_observed_completed_row(prior) or (
                                previous_volume_ts is not None and ts <= previous_volume_ts
                            ):
                                self._no_vote(
                                    "vwap_volatile_volume_history_invalid"
                                    if directional_volatile
                                    else "trend_momentum_volume_history_invalid"
                                )
                                return None
                            previous_volume_ts = ts
                            prior_bars.append(volume)
                except (KeyError, TypeError, ValueError, OverflowError):
                    prior_bars = []
                trend_momentum_volume_baseline_bars = len(prior_bars)
                if trend_momentum_volume_baseline_bars < 5:
                    self._no_vote("trend_momentum_volume_history_insufficient")
                    return None
                prior_avg_volume = sum(prior_bars) / len(prior_bars)
                completed_option_rvol = confirmed_volume / prior_avg_volume

            if premium_momentum_required:
                if completed_option_rvol < self._trend_momentum_option_rvol_min:
                    log_throttled(
                        LOGGER,
                        f"vwap_option_rvol_rejected:{symbol_scope}",
                        "VWAP_OPTION_RVOL_REJECTED symbol=%s bar_ts=%s "
                        "completed_volume=%s prior_mean=%s prior_bars=%d "
                        "completed_rvol=%s required_rvol=%s",
                        symbol_scope,
                        current_ts.isoformat(),
                        confirmed_volume,
                        prior_avg_volume,
                        trend_momentum_volume_baseline_bars,
                        completed_option_rvol,
                        self._trend_momentum_option_rvol_min,
                        interval_sec=60.0,
                        extra={"event": "VWAP_OPTION_RVOL_REJECTED", "symbol": symbol_scope},
                    )
                    self._no_vote("trend_momentum_option_volume_not_confirmed")
                    return None
                if retest_extension_candidate:
                    # Only finalized, adjacent option-premium candles count.
                    # The previous candle must actually retrace, and the current
                    # completed candle must retest its close then reclaim its high.
                    try:
                        previous = last_bars[-2]
                        previous_ts = datetime.fromisoformat(
                            _normalize_thesis_anchor(previous["timestamp"])
                        )
                        previous_geometry = prior_premium_geometry(previous)
                        if previous_geometry is None:
                            self._no_vote("trend_retest_structure_unconfirmed")
                            return None
                        previous_open, previous_high, previous_low, previous_close = previous_geometry
                        previous_volume = float(previous["volume"])
                        trend_retest_extension_confirmed = bool(
                            previous.get("is_complete") is True
                            and is_observed_completed_row(previous)
                            and current_ts - previous_ts == timedelta(minutes=1)
                            and previous_ts.date() == current_ts.date()
                            and math.isfinite(previous_volume)
                            and previous_volume > 0
                            and previous_close < previous_open
                            and confirmed_low >= vwap
                            and confirmed_low <= previous_close
                            and close > previous_high
                            and close <= previous_high + 1.25 * atr_safe
                        )
                    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
                        trend_retest_extension_confirmed = False
                    if not trend_retest_extension_confirmed:
                        self._no_vote("trend_retest_structure_unconfirmed")
                        return None
                    if is_live:
                        # Apply the same rebreak and VWAP bands to the executable
                        # quote, not only to the completed close or last price.
                        if (
                            bid is None or ask is None
                            or not previous_high <= bid < ask
                        ):
                            self._no_vote("trend_retest_breakout_bid_unconfirmed")
                            return None
                        if (
                            (ask - vwap) / atr_safe > self._trend_retest_extension_max_atr
                            or (ask - vwap) / vwap > allowed_distance * 1.25
                            or ask > previous_high + 1.25 * atr_safe
                        ):
                            self._no_vote("trend_retest_ask_outside_band")
                            return None
                if self._trend_require_retest:
                    trend_momentum_retest_confirmed = False
                    if len(last_bars) >= 2:
                        prior = last_bars[-2]
                        try:
                            prior_ts = datetime.fromisoformat(
                                _normalize_thesis_anchor(prior["timestamp"])
                            )
                            contiguous = bool(
                                prior.get("is_complete") is True
                                and is_observed_completed_row(prior)
                                and current_ts - prior_ts == timedelta(minutes=1)
                            )
                            if contiguous:
                                # A candle without traded premium cannot prove
                                # a genuine reclaim, even with finalized OHLC.
                                prior_volume = float(prior["volume"])
                                if not math.isfinite(prior_volume) or prior_volume <= 0:
                                    self._no_vote("trend_momentum_prior_bar_no_trades")
                                    return None
                                prior_geometry = prior_premium_geometry(prior)
                                if prior_geometry is None:
                                    self._no_vote("trend_momentum_prior_geometry_invalid")
                                    return None
                                _, _, prior_low, prior_close = prior_geometry
                                # This research-only retest must not compare a
                                # prior candle to today's *current* VWAP.
                                at_vwap = getattr(
                                    self._indicator_engine, "get_session_vwap_at", None
                                )
                                reference = _optional_float(
                                    at_vwap(symbol, prior_ts)
                                    if callable(at_vwap) else None
                                )
                                if reference is None or reference <= 0:
                                    self._no_vote(
                                        "trend_momentum_prior_vwap_unavailable"
                                    )
                                    return None
                                trend_momentum_prior_session_vwap = reference
                                trend_momentum_retest_confirmed = bool(
                                    prior_low
                                    < trend_momentum_prior_session_vwap
                                    and prior_close
                                    >= trend_momentum_prior_session_vwap
                                    and confirmed_low >= vwap
                                    and open_price >= vwap
                                )
                        except (KeyError, TypeError, ValueError, OverflowError):
                            self._no_vote("trend_momentum_prior_vwap_unavailable")
                            return None
                    if not trend_momentum_retest_confirmed:
                        self._no_vote("trend_momentum_retest_unconfirmed")
                        return None

            # Once the strategy has a completed-bar baseline, a
            # rolling average that includes the signal must not decide again.
            if completed_option_rvol is not None:
                option_volume_ratio = completed_option_rvol
                vol_support = option_volume_ratio >= self._option_volume_min_ratio
            # A strict continuation and the general volume check consume the
            # same completed option bar. Reuse the causal ratio, while keeping
            # the independently configured general/futures floors intact.
            completed_breakout_volume = bool(
                completed_option_rvol is not None and completed_option_rvol >= 1.0
            )
            if vol_support and fut_vol_support:
                volume_confirmation_source = "option_and_futures"
            elif vol_support:
                volume_confirmation_source = "option"
            elif fut_vol_support:
                volume_confirmation_source = "futures"
            else:
                volume_confirmation_source = None

            setup_type: str | None = None
            if trend_retest_extension_confirmed:
                setup_type = "vwap_trend_pullback_retest"
            elif pullback_flag and continuation_confirmed:
                setup_type = "vwap_reclaim_momentum"
            elif pullback_flag:
                setup_type = "vwap_reclaim"
            elif continuation_confirmed:
                setup_type = "vwap_continuation"
            elif penetration_confirmed:
                if not self._allow_penetration_only:
                    self._no_vote("vwap_penetration_only_disabled")
                    return None
                setup_type = "vwap_penetration"

            if executable_distance_recovered and setup_type != "vwap_continuation":
                self._no_vote("vwap_executable_distance_not_continuation")
                return None
            if fraction_extension_candidate and setup_type != "vwap_continuation":
                self._no_vote("vwap_fraction_extension_not_continuation")
                return None

            event_confirmed = setup_type is not None
            setup_lifecycle_id = (
                f"vwap:{contract_side}:{thesis_anchor}:{session_scope}:{symbol_scope}"
            )
            if is_live:
                transition_setup(
                    SetupStage.ARMED,
                    strategy="VWAPPro",
                    setup_id=setup_lifecycle_id,
                    symbol=symbol,
                    side=contract_side,
                    reason="vwap_thesis_armed",
                )
            if not event_confirmed:
                if is_live:
                    transition_setup(
                        SetupStage.CONFIRMING,
                        strategy="VWAPPro",
                        setup_id=setup_lifecycle_id,
                        symbol=symbol,
                        side=contract_side,
                        reason="vwap_event_unconfirmed",
                    )
                self._no_vote("vwap_event_unconfirmed")
                return None

            # Default-on quality profile: a bullish candle above VWAP is insufficient by
            # itself. Require a recent structural thesis, finalized breakout
            # bar and either a genuine as-of-VWAP retest or strong momentum.
            # OFI remains a separate context vote and cannot waive this proof.
            continuation_proof = None
            verified_continuation_ask = None
            verified_continuation_atr = None
            original_thesis_anchor = thesis_anchor
            missed_touch_recovered = False
            local_anchor_admitted = False
            if self._strict_continuation_enabled and setup_type == "vwap_continuation":
                # The momentum profile already checked both immutable inputs.
                if not premium_momentum_required:
                    if not trend_regime_eligible:
                        self._no_vote("vwap_quality_regime_not_trend")
                        return None
                    if not context_native and not strong_fresh_trend_context:
                        self._no_vote("vwap_quality_underlying_unconfirmed")
                        return None
                try:
                    current_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(confirmed_bar["timestamp"])
                    )
                    anchor_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(thesis_anchor)
                    )
                    prior = last_bars[-2]
                    prior_ts = datetime.fromisoformat(
                        _normalize_thesis_anchor(prior["timestamp"])
                    )
                    prior_geometry = prior_premium_geometry(prior)
                    if prior_geometry is None:
                        self._no_vote("vwap_continuation_prior_geometry_invalid")
                        return None
                    prior_open, prior_high, prior_low, prior_close = prior_geometry
                    prior_volume = float(prior["volume"])
                    current_high = float(confirmed_bar["high"])
                    current_low = float(confirmed_bar["low"])
                    current_vol = float(confirmed_bar["volume"])
                    thesis_age = (current_ts - anchor_ts).total_seconds()
                    contiguous = current_ts - prior_ts == timedelta(minutes=1)
                    valid_prior = (
                        prior.get("is_complete") is True
                        and is_observed_completed_row(prior)
                        and math.isfinite(prior_volume)
                        and prior_volume > 0
                    )
                    close_location = (close - current_low) / (current_high - current_low)
                    # Strict rebreaks use the continuation cap, not the
                    # wider preliminary context/reclaim allowance.
                    continuation_distance_limit = self._quality_max_distance_atr
                    if (
                        self._research_adaptive_continuation_distance
                        and native_trend_context
                        and vwap_source in {"exchange_vwap", "session_vwap"}
                        and (distance_atr > continuation_distance_limit or fraction_extension_candidate)
                    ):
                        # Do not admit an extension that is only affordable at LTP.
                        if (
                            bid is not None and ask is not None
                            and current_high <= bid < ask
                            and 0 < ask - vwap <= effective_quality_max_distance_atr * atr_safe
                            and (ask - vwap) / vwap <= continuation_allowed_distance
                        ):
                            continuation_distance_limit = effective_quality_max_distance_atr
                        elif fraction_extension_candidate:
                            self._no_vote("vwap_fraction_extension_quote_unconfirmed")
                            return None
                    structure_failure = None
                    if current_ts.date() != anchor_ts.date():
                        structure_failure = "session_mismatch"
                    elif not contiguous:
                        structure_failure = "bar_gap"
                    elif not valid_prior:
                        structure_failure = "invalid_prior"
                    elif not current_vol > 0:
                        structure_failure = "untraded_bar"
                    elif not close > prior_high:
                        structure_failure = "prior_high_not_broken"
                    elif not close_location >= 0.70:
                        structure_failure = "weak_close"
                    elif not distance_atr <= continuation_distance_limit:
                        structure_failure = "distance_atr"
                    price_structure = structure_failure is None
                    breakout_volume = (
                        completed_breakout_volume
                        if completed_option_rvol is not None
                        else option_volume_ratio is not None and option_volume_ratio >= 1.0
                    )
                    breakout_structure = price_structure and breakout_volume
                    if price_structure and not breakout_structure and not directional_volatile:
                        self._no_vote("vwap_trend_rebreak_volume_below_mean")
                        return None
                    fresh_breakout = breakout_structure and 0.0 <= thesis_age <= 180.0
                    # Diagnose only an otherwise structurally qualified TREND
                    # breakout. Expiry remains a hard veto unless the existing
                    # session-VWAP reset was genuinely missed; VOLATILE keeps
                    # its original proof and rejection ordering.
                    expired_trend_breakout = (
                        breakout_structure
                        and thesis_age > 180.0
                        and native_trend_context
                        and not directional_volatile
                    )
                    prior_vwap_getter = getattr(
                        self._indicator_engine, "get_session_vwap_at", None
                    )
                    prior_vwap = _optional_float(
                        prior_vwap_getter(symbol, prior_ts)
                        if (fresh_breakout or expired_trend_breakout)
                        and callable(prior_vwap_getter)
                        else None
                    )
                    retest = bool(
                        prior_vwap is not None
                        and 0 < prior_vwap
                        and prior_low <= prior_vwap <= prior_close
                        and current_low >= vwap
                        and close > open_price
                    )
                    strong_momentum = bool(
                        momentum_continuation_confirmed and close > prior_close
                    )
                    # Reconcile cached state with the latest genuinely observed
                    # session-VWAP touch before the current strict TREND rebreak.
                    # Keep the same three-minute eligibility window and exact
                    # per-bar as-of reference. A missing newer bar/reference
                    # cannot be skipped to invent an older reset.
                    recovered_touch_ts = None
                    if (
                        (fresh_breakout or expired_trend_breakout)
                        and (retest or strong_momentum)
                        and is_live
                        and native_trend_context
                        and not directional_volatile
                        and vwap_source == "session_vwap"
                        and not thesis_recovered_from_history
                        and not thesis_touch
                        and self._thesis_anchor_by_scope.get(thesis_scope) == thesis_anchor
                        and callable(prior_vwap_getter)
                    ):
                        expected_ts = current_ts - timedelta(minutes=1)
                        for row in reversed(last_bars[-4:-1]):
                            row_ts = datetime.fromisoformat(
                                _normalize_thesis_anchor(row["timestamp"])
                            )
                            if (
                                row_ts != expected_ts
                                or row_ts <= anchor_ts
                                or _resolve_session_token({}, row_ts) != session_scope
                                or row.get("is_complete") is not True
                                or not is_observed_completed_row(row)
                            ):
                                break
                            geometry = prior_premium_geometry(row)
                            row_volume = _optional_float(row.get("volume"))
                            if geometry is None or row_volume is None or row_volume <= 0:
                                break
                            reference = (
                                prior_vwap
                                if row_ts == prior_ts
                                else _optional_float(prior_vwap_getter(symbol, row_ts))
                            )
                            if reference is None or reference <= 0:
                                break
                            _, _, row_low, _ = geometry
                            if row_low < reference:
                                recovered_touch_ts = row_ts
                                break
                            expected_ts -= timedelta(minutes=1)
                    if recovered_touch_ts is not None:
                        thesis_anchor = _normalize_thesis_anchor(recovered_touch_ts)
                        self._thesis_anchor_by_scope[thesis_scope] = thesis_anchor
                        thesis_recovered_from_history = True
                        missed_touch_recovered = True
                        setup_lifecycle_id = (
                            f"vwap:{contract_side}:{thesis_anchor}:{session_scope}:{symbol_scope}"
                        )
                        fresh_breakout = True
                        expired_trend_breakout = False
                        transition_setup(
                            SetupStage.ARMED,
                            strategy="VWAPPro",
                            setup_id=setup_lifecycle_id,
                            symbol=symbol,
                            side=contract_side,
                            reason="vwap_missed_session_touch_recovered",
                        )
                        LOGGER.info(
                            "VWAP_THESIS_MISSED_TOUCH_RECOVERED symbol=%s session=%s "
                            "previous_anchor=%s recovered_anchor=%s",
                            symbol_scope, session_scope, original_thesis_anchor,
                            thesis_anchor,
                            extra={"event": "VWAP_THESIS_MISSED_TOUCH_RECOVERED", "symbol": symbol_scope},
                        )
                    if expired_trend_breakout and (retest or strong_momentum):
                        # Replay-only: retain the original proof and every subsequent
                        # gate. A distinct observed pullback entirely above its as-of
                        # session VWAP may anchor this exact local rebreak, never a
                        # rolling timestamp or a mutation of the original thesis.
                        if self._research_local_anchor:
                            volume_samples = []
                            last_volume_ts = None
                            for row in last_bars[:-1]:
                                row_ts = datetime.fromisoformat(
                                    _normalize_thesis_anchor(row["timestamp"])
                                )
                                row_vol = float(row["volume"])
                                if (
                                    row.get("is_complete") is True
                                    and is_observed_completed_row(row)
                                    and row_ts.date() == current_ts.date()
                                    and 0 < (current_ts - row_ts).total_seconds() <= 1800
                                    and math.isfinite(row_vol) and row_vol > 0
                                    and (last_volume_ts is None or row_ts > last_volume_ts)
                                ):
                                    volume_samples.append(row_vol)
                                    last_volume_ts = row_ts
                            local_anchor_admitted = bool(
                                vwap_source in {"exchange_vwap", "session_vwap"}
                                and is_observed_completed_row(prior)
                                and is_observed_completed_row(confirmed_bar)
                                and prior_vwap is not None
                                and 0 < prior_vwap < prior_low
                                and prior_close < prior_open
                                and vwap <= current_low <= prior_close
                                and close > open_price
                                and len(volume_samples) >= 5
                                and current_vol >= sum(volume_samples) / len(volume_samples)
                                and rebreak_quote_valid
                                and max(prior_high, vwap) < bid
                                and (ask - vwap) / atr_safe <= continuation_distance_limit
                                and (ask - vwap) / vwap <= allowed_distance
                                and ask <= prior_high + 1.25 * atr_safe
                            )
                        if not local_anchor_admitted:
                            self._no_vote("vwap_continuation_thesis_expired")
                            return None
                        thesis_anchor = _normalize_thesis_anchor(prior_ts)
                        setup_lifecycle_id = (
                            f"vwap:{contract_side}:{thesis_anchor}:{session_scope}:{symbol_scope}"
                        )
                        fresh_breakout = True
                        if is_live:
                            transition_setup(
                                SetupStage.ARMED,
                                strategy="VWAPPro",
                                setup_id=setup_lifecycle_id,
                                symbol=symbol,
                                side=contract_side,
                                reason="vwap_local_anchor_replay",
                            )
                    if fraction_extension_candidate:
                        # Keep the original thesis age, completed-bar RVOL and
                        # breakout requirements. Demand a real preceding
                        # pullback and cap the executable ask relative to its high.
                        if not (
                            fresh_breakout
                            and prior_vwap is not None
                            and 0 < prior_vwap <= prior_close
                            and prior_close < prior_open
                            and current_low <= prior_close
                            and ask is not None
                            and ask <= prior_high + 1.25 * atr_safe
                        ):
                            self._no_vote("vwap_fraction_extension_pullback_unconfirmed")
                            return None
                    if directional_volatile and fresh_breakout and not retest:
                        self._no_vote("vwap_volatile_retest_required")
                        return None
                    qualified_breakout = fresh_breakout and (retest or strong_momentum)
                    if qualified_breakout and (directional_volatile or is_live):
                        # A completed breakout and LTP cannot establish that the
                        # current book still holds the level at an eligible price.
                        quote_failure = None
                        quote_atr = atr_safe
                        quote_distance_fraction = continuation_allowed_distance
                        # Use the executable price for both sides of the
                        # distance calculation, as in the earlier LTP recovery.
                        # Preserve the distinct research and VOLATILE policies.
                        ordinary_live_trend = bool(
                            is_live
                            and native_trend_context
                            and not self._research_adaptive_continuation_distance
                            and not self._research_local_anchor
                        )
                        if ordinary_live_trend and ask is not None and ask > 0:
                            quote_atr = max(atr, ask * 0.01, 1.0)
                            quote_distance_fraction = max(
                                self._max_distance_fraction,
                                self._max_atr_distance_mult * quote_atr / vwap,
                            )
                        if not rebreak_quote_valid:
                            quote_failure = "vwap_trend_rebreak_quote_invalid"
                        elif bid <= max(prior_high, vwap):
                            quote_failure = "vwap_trend_rebreak_bid_lost"
                        elif (
                            (ask - vwap) / quote_atr > continuation_distance_limit
                            or (ask - vwap) / vwap > quote_distance_fraction
                        ):
                            quote_failure = "vwap_trend_rebreak_ask_outside_band"
                        if quote_failure:
                            self._no_vote(
                                "vwap_volatile_executable_rebreak_unconfirmed"
                                if directional_volatile else quote_failure
                            )
                            return None
                        if ordinary_live_trend:
                            verified_continuation_ask = ask
                            verified_continuation_atr = quote_atr
                    if qualified_breakout:
                        continuation_proof = "retest_rebreak" if retest else "momentum_breakout"
                    else:
                        # Explain an evaluated broad quality veto with causal
                        # completed-bar inputs; never create another proof gate.
                        first_failure = structure_failure or (
                            "volume" if not breakout_volume else
                            "thesis_age" if not fresh_breakout else "confirmation"
                        )
                        log_throttled(
                            LOGGER,
                            f"vwap_continuation_proof_rejected:{symbol_scope}",
                            "VWAP_CONTINUATION_PROOF_REJECTED symbol=%s bar_ts=%s prior_ts=%s "
                            "contiguous=%s prior_traded=%s close=%.4f prior_high=%.4f "
                            "close_location=%.4f distance_atr=%.3f allowed_atr=%.3f "
                            "completed_option_rvol=%s original_thesis_age_s=%.1f "
                            "price_structure=%s breakout_structure=%s fresh_breakout=%s "
                            "retest=%s strong_momentum=%s first_failure=%s bid=%s ask=%s",
                            symbol_scope,
                            current_ts.isoformat(),
                            prior_ts.isoformat(),
                            contiguous,
                            valid_prior,
                            close,
                            prior_high,
                            close_location,
                            distance_atr,
                            continuation_distance_limit,
                            _fmt_optional(option_volume_ratio, 4),
                            thesis_age,
                            price_structure,
                            breakout_structure,
                            fresh_breakout,
                            retest,
                            strong_momentum,
                            first_failure,
                            bid,
                            ask,
                            interval_sec=60.0,
                            extra={
                                "event": "VWAP_CONTINUATION_PROOF_REJECTED",
                                "symbol": symbol_scope,
                                "first_failure": first_failure,
                                "bid": bid,
                                "ask": ask,
                                "price_structure": price_structure,
                                "breakout_structure": breakout_structure,
                                "fresh_breakout": fresh_breakout,
                                "close": close,
                                "prior_high": prior_high,
                                "contiguous": contiguous,
                                "prior_traded": valid_prior,
                                "completed_option_rvol": option_volume_ratio,
                                "retest": retest,
                                "strong_momentum": strong_momentum,
                            },
                        )
                except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError):
                    continuation_proof = None
                if continuation_proof is None:
                    self._no_vote("vwap_continuation_quality_unconfirmed")
                    return None

            if guarded_retest and (
                setup_type != "vwap_continuation"
                or continuation_proof != "retest_rebreak"
                or verified_continuation_ask is None
                or (
                    self._guarded_vwap_pilot
                    and (confirmed_bar is None or verified_continuation_ask > float(confirmed_bar["high"]))
                )
            ):
                self._no_vote("vwap_guarded_unknown_retest_required")
                return None

            context_price_floor = None
            context_price_cap = None
            if context_native:
                # Same native entry and bounded executable price for every
                # background label. Preserve the existing guarded ask/no-chase
                # protection without requiring a label or retest subtype.
                context_price_floor = max(prior_high, vwap) if setup_type == "vwap_continuation" else vwap
                context_signal_high = float(confirmed_bar["high"]) if confirmed_bar is not None else None
                if live_neutral_slope_candidate and context_signal_high is not None:
                    # Native neutral-slope proof requires bid >= candle high.
                    # The shared executable guard uses a strict > floor; the
                    # preceding representable float encodes that inclusive
                    # high exactly, without accepting even one lower float.
                    context_price_floor = max(
                        context_price_floor, math.nextafter(context_signal_high, -math.inf)
                    )
                if not (
                    confirmed_bar is not None
                    and rebreak_quote_valid
                    and bid is not None and ask is not None
                    and context_price_floor < bid < ask
                    and (live_neutral_slope_candidate
                         or (context_signal_high is not None and ask <= context_signal_high))
                    and (setup_type != "vwap_continuation"
                         or (continuation_proof in {"retest_rebreak", "momentum_breakout"}
                             and verified_continuation_ask == ask))
                ):
                    log_throttled(
                        LOGGER,
                        f"vwap_native_price:{symbol_scope}",
                        "VWAP_NATIVE_PRICE_REJECTED symbol=%s setup=%s bid=%s ask=%s "
                        "floor=%s high=%s quote_valid=%s neutral_slope=%s proof=%s",
                        symbol_scope, setup_type, bid, ask, context_price_floor,
                        context_signal_high, rebreak_quote_valid,
                        live_neutral_slope_candidate, continuation_proof,
                        interval_sec=15.0,
                        extra={"event": "VWAP_NATIVE_PRICE_REJECTED", "symbol": symbol_scope},
                    )
                    self._no_vote("vwap_context_native_executable_price_unconfirmed")
                    return None
                if setup_type != "vwap_continuation" and (
                    (ask - vwap) / vwap > allowed_distance
                    or (ask - vwap) / max(atr, ask * 0.01, 1.0) > effective_quality_max_distance_atr
                ):
                    self._no_vote("vwap_context_native_ask_outside_band")
                    return None
                context_price_cap = ask
            # Compare the existing retest/rebreak proof with the unchanged
            # either-proof baseline. Never relabel momentum as a retest; absent
            # or disabled strict proof fails closed in this SHADOW-only arm.
            if (
                self._research_retest_rebreak_only
                and setup_type == "vwap_continuation"
                and continuation_proof != "retest_rebreak"
            ):
                self._no_vote("vwap_research_retest_rebreak_required")
                return None

            # A weak same-direction slope may be replaced only by completed
            # momentum, causal option RVOL, fresh underlying trend and volume.
            # SHADOW research remains separate from explicit LIVE admission.
            neutral_slope_admitted = bool(
                (
                    live_neutral_slope_candidate
                    or (
                        self._neutral_slope_research_enabled
                        and self._trend_momentum_enabled
                    )
                )
                and premium_momentum_required
                and not slope_support
                and futures_slope_bps is not None
                and abs(futures_slope_bps) < self._futures_slope_min_bps
                and (
                    (contract_side == "CE" and futures_slope_bps >= 0.0)
                    or (contract_side == "PE" and futures_slope_bps <= 0.0)
                )
                and strong_fresh_trend_context
                and native_trend_context
                and momentum_continuation_confirmed
                and confirmed_bar is not None
                and completed_option_rvol is not None
                # The momentum branch already enforced its RVOL floor.
                and vol_support
                and fut_vol_support
            )
            neutral_slope_reason = (
                "live_neutral_futures_slope"
                if live_neutral_slope_candidate
                else "research_neutral_futures_slope"
            )
            if neutral_slope_admitted:
                reasons = [
                    reason
                    for reason in reasons
                    if reason != "futures_slope_below_floor"
                ]
                reasons.append(neutral_slope_reason)

            # Structural contract: a VWAP continuation/pullback entry must have
            # a premium event, fresh underlying alignment, futures slope support
            # and observed activity.  No downstream component may compensate for a
            # missing prerequisite.
            structural_failures: list[str] = []
            if not premium_above_vwap:
                structural_failures.append("premium_below_vwap")
            if not trend_alignment:
                structural_failures.append("underlying_direction_conflict")
            if not context_fresh:
                structural_failures.append("underlying_context_stale")
            if not (slope_support or neutral_slope_admitted):
                structural_failures.append("futures_slope_not_aligned")
            if not (vol_support or fut_vol_support):
                structural_failures.append("volume_confirmation_missing")
            if structural_failures:
                self._no_vote(structural_failures[0])
                transition_setup(
                    SetupStage.CONTRACT_REJECTED,
                    strategy="VWAPPro",
                    setup_id=setup_lifecycle_id,
                    symbol=symbol,
                    side=contract_side,
                    reason=structural_failures[0],
                )
                LOGGER.info(
                    "VWAP_STRUCTURAL_SETUP_REJECTED symbol=%s side=%s failures=%s "
                    "slope_bps=%s min_slope_bps=%.3f underlying_direction=%s",
                    symbol,
                    contract_side,
                    structural_failures,
                    futures_slope_bps,
                    self._futures_slope_min_bps,
                    underlying_direction,
                    extra={
                        "event": "VWAP_STRUCTURAL_SETUP_REJECTED",
                        "symbol": symbol,
                        "side": contract_side,
                        "failures": structural_failures,
                        "setup_id": setup_lifecycle_id,
                        "futures_slope_bps": futures_slope_bps,
                        "required_futures_slope_bps": self._futures_slope_min_bps,
                        "underlying_direction": underlying_direction,
                        "option_volume_ratio": option_volume_ratio,
                        "futures_volume_ratio": futures_volume_ratio,
                        "bar_timestamp": str(indicators.get("latest_bar_ts") or ""),
                    },
                )
                return None

            if setup_type == "vwap_trend_pullback_retest":
                reasons.extend(["premium_trend_pullback_retest", "premium_continuation"])
            elif setup_type == "vwap_reclaim_momentum":
                reasons.extend(["premium_reclaim_vwap", "premium_continuation"])
            elif setup_type == "vwap_reclaim":
                reasons.append("premium_reclaim_vwap")
            elif setup_type == "vwap_continuation":
                reasons.append("premium_continuation")
            else:
                reasons.append("premium_vwap_penetration")
            reasons.extend(
                [
                    "premium_above_vwap",
                    "underlying_direction_alignment",
                    "futures_slope_alignment"
                    if slope_support else neutral_slope_reason,
                    "volume_confirmation",
                ]
            )
            structural_stop = None
            structural_target = None
            if live_neutral_slope_candidate and neutral_slope_admitted:
                # Weak underlying slope requires the completed premium breakout
                # to remain executable, not merely an earlier LTP above VWAP.
                if (
                    bid is None
                    or ask is None
                    or bid < confirmed_high
                    or ask <= bid
                ):
                    self._no_vote("neutral_slope_breakout_bid_unconfirmed")
                    return None
                structural_stop = max(0.05, confirmed_low - 0.05)
                # Preserve the original ATR-derived reward rather than create
                # an increasingly distant target to justify chasing the ask.
                structural_target = current_price + 2.0 * atr_safe
                if not structural_stop < ask < structural_target:
                    self._no_vote("neutral_slope_structural_geometry_invalid")
                    return None
            # Use the very quote that passed the continuation band for the
            # emitted entry and its distance evidence. Leave candle geometry,
            # ATR stop distance and any absolute structural target unchanged;
            # the runner still validates executable risk and broker fills.
            if verified_continuation_ask is not None and verified_continuation_atr is not None:
                current_price = verified_continuation_ask
                distance_atr_reference = verified_continuation_atr
                distance_points = current_price - vwap
                distance_pct = distance_points / vwap
                distance_atr = distance_points / distance_atr_reference
                allowed_distance = max(
                    self._max_distance_fraction,
                    self._max_atr_distance_mult * distance_atr_reference / vwap,
                )
                continuation_allowed_distance = allowed_distance
                near_configured_vwap = distance_pct <= configured_proximity_fraction
                vwap_distance_sigma = (
                    distance_points / vwap_stddev
                    if vwap_stddev is not None and vwap_stddev > 0 else None
                )
            if context_price_cap is not None:
                current_price = context_price_cap
                distance_atr_reference = max(atr, current_price * 0.01, 1.0)
                distance_points = current_price - vwap
                distance_pct = distance_points / vwap
                distance_atr = distance_points / distance_atr_reference
                if structural_stop is not None and not structural_stop < current_price:
                    self._no_vote("vwap_context_native_stop_invalid")
                    return None
                if structural_target is not None and not current_price < structural_target:
                    self._no_vote("vwap_context_native_target_invalid")
                    return None
            metadata = {
                "strategy": "VWAPPro",
                "strategy_name": "VWAPPro",
                "role": "trigger",
                "source_domain": "option_premium",
                "signal_family": "reclaim_structure",
                "trade_side": contract_side,
                "side": contract_side,
                "contract_side": contract_side,
                "setup_id": setup_lifecycle_id,
                # Stop rearm is structural, not merely a later evaluation bar.
                # Keep the exact VWAP reclaim/reset anchor so the same thesis
                # cannot re-enter after a stop just because one minute elapsed.
                "setup_candle_timestamp": thesis_anchor,
                "premium_above_vwap": premium_above_vwap,
                "direction_bias": direction if direction in {"CE", "PE"} else None,
                "underlying_direction_bias": (
                    underlying_direction
                    if underlying_direction in {"CE", "PE"}
                    else None
                ),
                "underlying_direction_confidence": underlying_direction_confidence,
                "context_age_seconds": context_age_seconds,
                "context_fresh": context_fresh,
                "futures_slope_alignment": slope_support,
                "research_neutral_slope_enabled": self._neutral_slope_research_enabled,
                "research_neutral_slope_admitted": bool(
                    neutral_slope_admitted and not is_live
                ),
                "live_neutral_slope_enabled": self._live_neutral_slope_enabled,
                "live_neutral_slope_admitted": bool(
                    neutral_slope_admitted and is_live
                ),
                "neutral_slope_admitted": neutral_slope_admitted,
                "volume_confirmation": bool(vol_support or fut_vol_support),
                "context_direction_used": bias if bias in {"CE", "PE"} else None,
                "requires_runner_execution_validation": True,
                "setup_pass": True,
                "execution_required": True,
                "regime_required": not context_native,
                "strategy_family": "vwap_continuation_pullback",
                "context_required": False,
                "setup_reasons": reasons,
                "setup_type": setup_type,
                "vwap_strict_continuation_enabled": self._strict_continuation_enabled,
                "vwap_research_retest_rebreak_only": self._research_retest_rebreak_only,
                "vwap_adaptive_continuation_distance_replay": self._research_adaptive_continuation_distance,
                "vwap_fraction_extension_admitted": fraction_extension_candidate,
                "vwap_continuation_allowed_distance_fraction": continuation_allowed_distance,
                "vwap_continuation_proof": continuation_proof,
                "vwap_guarded_unknown_retest": guarded_unknown,
                "vwap_context_only_native": context_native,
                "vwap_context_native_price_guard": context_native and context_price_cap is not None,
                "vwap_guarded_structural_context_retest": bool(
                    guarded_unknown and indicators.get("regime_guarded_structural_context_retest") is True
                ),
                "vwap_guarded_pending_trend_retest": bool(guarded_retest and pilot_pending),
                "vwap_guarded_live_symbol": symbol if (guarded_retest and self._guarded_vwap_pilot) or context_native else None,
                "vwap_guarded_live_max_ask": context_price_cap if context_native else verified_continuation_ask if guarded_retest and self._guarded_vwap_pilot else None,
                "vwap_guarded_live_breakout_floor": context_price_floor if context_native else max(prior_high, vwap) if guarded_retest and self._guarded_vwap_pilot else None,
                "vwap_local_anchor_replay": self._research_local_anchor,
                "vwap_local_anchor_admitted": local_anchor_admitted,
                "vwap_original_thesis_anchor": original_thesis_anchor,
                "vwap_missed_touch_recovered": missed_touch_recovered,
                "vwap_directional_volatile": directional_volatile,
                "setup_name": setup_type,
                "vwap_event_subtype": setup_type,
                "required_data_present": required_data_present,
                "stale_data_used": stale_data,
                "candidate_symbol": symbol,
                "rejection_reasons": [],
                "vwap": vwap,
                "vwap_reference_source": (
                    "rolling_vwap" if vwap_source == "vwap"
                    else vwap_source or "unavailable"
                ),
                "vwap_reference_evidence": {
                    "selected_source": vwap_source,
                    "selected_value": vwap,
                    "exchange_vwap": _optional_float(indicators.get("exchange_vwap")),
                    "session_vwap": _optional_float(indicators.get("session_vwap")),
                    "rolling_vwap": _optional_float(indicators.get("vwap")),
                },
                "vwap_signal_bar_evidence": (
                    {
                        "timestamp": str(confirmed_bar.get("timestamp")),
                        "high": confirmed_high,
                        "low": confirmed_low,
                        "close": close,
                        "range_atr": (confirmed_high - confirmed_low) / atr_safe,
                    }
                    if confirmed_bar is not None
                    else None
                ),
                "vwap_executable_distance_recovered": executable_distance_recovered,
                "vwap_observed_ltp": observed_ltp,
                "vwap_distance_price": current_price,
                "vwap_entry_reference_source": (
                    "verified_ask" if verified_continuation_ask is not None
                    or executable_distance_recovered or context_price_cap is not None else "observed_ltp"
                ),
                "vwap_distance_atr_reference": distance_atr_reference,
                "distance_pct": round(distance_pct, 4),
                "vwap_distance_atr": round(distance_atr, 4),
                "vwap_stddev": vwap_stddev,
                "vwap_distance_sigma": (
                    round(vwap_distance_sigma, 4)
                    if vwap_distance_sigma is not None
                    else None
                ),
                "allowed_distance_pct": round(allowed_distance, 4),
                "allowed_distance_fraction": round(allowed_distance, 4),
                "vwap_max_option_distance_fraction": self._max_distance_fraction,
                "vwap_quality_max_distance_atr": effective_quality_max_distance_atr,
                "vwap_base_quality_max_distance_atr": self._quality_max_distance_atr,
                "vwap_trend_quality_max_distance_atr": self._trend_quality_max_distance_atr,
                "vwap_strong_fresh_trend_context": strong_fresh_trend_context,
                "vwap_trend_retest_extension_enabled": self._trend_retest_extension_enabled,
                "vwap_trend_retest_extension_admitted": trend_retest_extension_confirmed,
                "vwap_trend_retest_extension_max_atr": self._trend_retest_extension_max_atr,
                "vwap_configured_proximity_pct": configured_proximity_pct,
                "vwap_configured_proximity_pass": near_configured_vwap,
                "vwap_configured_proximity_role": "telemetry_only",
                "atr": atr_safe,
                "pullback_flag": pullback_flag,
                "trend_alignment": trend_alignment,
                "underlying_context_used": bool(
                    indicators.get("spot_context")
                    or indicators.get("underlying_direction_bias")
                ),
                "futures_context_used": bool(
                    indicators.get("futures_context")
                    or indicators.get("futures_vwap") is not None
                ),
                "futures_vwap_slope": futures_vwap_slope,
                "futures_vwap_slope_bps": futures_slope_bps,
                "futures_vwap_slope_min_bps": self._futures_slope_min_bps,
                "horizon_disagreement_research_candidate": (
                    "horizon_disagreement_research_candidate" in reasons
                ),
                "vwap_domain": "option_premium",
                "underlying_alignment": trend_alignment,
                "futures_alignment": slope_support,
                "futures_volume_ratio": futures_volume_ratio,
                "futures_volume_ratio_source": futures_volume_source,
                "futures_quote_counter_ratio": quote_counter_volume_ratio,
                "futures_completed_bar_age_s": futures_completed_bar_age_s,
                "futures_volume_min_ratio": self._futures_volume_min_ratio,
                "option_volume_ratio": option_volume_ratio,
                "option_volume_min_ratio": self._option_volume_min_ratio,
                "volume_confirmation_source": volume_confirmation_source,
                "trigger_block_reason": "",
                "continuation_confirmed": continuation_confirmed,
                "momentum_continuation_confirmed": momentum_continuation_confirmed,
                "continuation_hold_confirmed": continuation_hold_confirmed,
                "reclaim_confirmed": pullback_flag,
                "reclaim_min_depth_atr": self._reclaim_min_depth_atr,
                "penetration_confirmed": penetration_confirmed,
                "penetration_only_enabled": self._allow_penetration_only,
                "vwap_penetration_atr": round(penetration_atr, 4),
                "vwap_event_confirmed": event_confirmed,
                "trend_momentum_enabled": self._trend_momentum_enabled,
                "vwap_neutral_slope_premium_proof_required": premium_momentum_required,
                "vwap_finalized_bar_required": (
                    self._require_finalized_signal_bar or premium_momentum_required or strict_continuation_bar_required or context_native
                ),
                "vwap_finalized_bar_confirmed": confirmed_bar is not None,
                "trend_momentum_regime": trend_momentum_regime.value,
                "trend_momentum_option_rvol_min": self._trend_momentum_option_rvol_min,
                "trend_momentum_premium_confirmed": momentum_continuation_confirmed,
                "trend_momentum_underlying_quality_confirmed": strong_fresh_trend_context,
                "trend_momentum_close_location": trend_momentum_close_location,
                "trend_momentum_completed_option_rvol": completed_option_rvol,
                "trend_momentum_volume_baseline_bars": trend_momentum_volume_baseline_bars,
                "trend_momentum_require_retest": self._trend_require_retest,
                "trend_momentum_retest_confirmed": trend_momentum_retest_confirmed,
                "trend_momentum_prior_session_vwap": trend_momentum_prior_session_vwap,
                "days_to_expiry": indicators.get("days_to_expiry"),
                "strike_distance_from_atm": indicators.get("strike_distance_from_atm"),
                "minutes_since_open": indicators.get("minutes_since_open"),
                "quality_calibrated": False,
                "quality_probability": None,
                "quality_model": "structural_evidence_only",
                "thesis_scope_symbol": symbol_scope,
                "thesis_scope_session": session_scope,
                "thesis_recovered_from_history": thesis_recovered_from_history,
                "setup_invalidation_premium": (
                    structural_stop
                    if structural_stop is not None
                    else current_price - atr_safe
                ),
                "setup_target_premium": structural_target,
                "vwap_structural_invalidation": structural_stop is not None,
                "bracket_anchor_mode": (
                    "absolute_level" if structural_stop is not None else "distance"
                ),
                "invalidation_level_domain": "option_premium",
                "premium_stop_distance": (
                    current_price - structural_stop
                    if structural_stop is not None
                    else atr_safe
                ),
                "premium_target_rr": 2.0,
                "direction_conflict_mode": "hard" if hard_conflict else "none",
            }
            LOGGER.info(
                "STRATEGY_EVIDENCE strategy=VWAPPro side=%s setup=%s",
                contract_side,
                metadata.get("setup_type"),
            )
            return EliteSignal(
                symbol=symbol,
                signal="BUY",
                confidence=1.0,
                entry_price=current_price,
                stop_loss=structural_stop,
                target=structural_target,
                quantity=1 if context_native or (guarded_retest and self._guarded_vwap_pilot) else self._cfg.quantity or 1,
                strategy_name="VWAPPro",
                metadata=metadata,
            )
        except Exception as e:
            LOGGER.error(
                "Failure in VWAPProStrategy._evaluate_signal: %s", e, exc_info=e
            )
            return None


__all__ = ["VWAPProStrategy"]
