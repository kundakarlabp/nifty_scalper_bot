# fmt: off
# ruff: noqa: E501,I001,F841
# mypy: ignore-errors
"""Event-driven strategy runner: the evaluation loop that turns data into orders.

Runtime role:
- add_symbol returns false on denied admission without activating symbol state.
- Receives DataHub or market-data callbacks and evaluates the active basket
  using cached bars, live quotes, readiness, regime, and quality gates.
  Preserves explicit non-tradability and authoritative depth evidence in
  the strategy snapshot; a valid-looking BBO cannot override a negative verdict.
- Profiles slow tick stages without moving position protection off the ordered
  callback path; reuses the already-bound canonical CandleEngine per symbol.
- On an accepted signal, prepares execution state and hands off to the order
  path (OrderManager) for placement; there is no separate runner executor.
  Preserves original target-cost geometry for the final cumulative uplift cap;
  a hypothetical economic floor cannot veto verified viable bracket economics.
  Share OrderManager's contract lot resolver with candidate economic ranking.
  Pass verified Trend and Range VWAP absolute levels to the selector for their
  own contract only; keep the verified VWAP materialization safety checks.
- Maintains active history counts and uses shared direction-context resolution;
  authoritative spot/futures snapshots cannot be overridden by old option bias.
  The shared arbiter owns agreement, conflict and pending-reversal decisions.
  Fresh frozen direction is resolved before canonical candidate eligibility.
  Retry selected options on new underlying evidence or freshly confirmed
  directional regime after a recoverable context gate, including quiet recovery.
  Loss of a confirmation alone never schedules a pairing retry.
- Exposes inspect_recent_canonical_history for a bounded, read-only OHLCV
  check of latest completed MDM, runner and indicator candles after reseeding;
  count-based readiness is not misreported as full content parity.
- Reads MDM-finalized candles for LIVE indicator history (no coalesced-tick OHLCV);
  untrusted cumulative observations remain excluded; intrabar triggers reuse
  the already-resolved interval volume rather than subtracting a second delta.
- Missing in-session completed minutes request canonical recovery, never a
  competing disk-cache history owner; flat non-selected basket context uses
  the existing bounded readiness repair pass; confirmed retired, flat options
  do not trigger immediate recovery outside the committed basket.
- Binds worker-liveness and stall-disarming methods from runner_liveness.
- Delegates position sizing and ATR-based trailing to execution owners.
- ENGINE_SUMMARY reports actual interval option-evaluation regime vetoes
  from StrategyManager, not an unwritten local counter.
- Persists bounded, read-only candidate cash/risk and replacement-contract
  rejection evidence in the existing trade-decision journal without adding a
  second risk authority. Verified absolute technical stops remain fixed in
  the candidate-capacity estimate at the protected entry.
- Checks independent original/replacement expiry, strike, side, premium,
  and basket eligibility before affordability and again before final order routing.
- When the selected ATM contract fails a binding eligibility check, evaluates
  independently qualified same-side near-ATM options on their own quotes,
  history, spread, cash and risk proof. Default LIVE keeps ATM when it is
  already eligible; broader alternative ranking while ATM is eligible is
  opt-in and default OFF. Reuses the app's bounded capacity evidence,
  canonical quotes, execution spread cap and existing contract/strike guards;
  never transplants a selected option's thesis or authorizes an order from
  readiness.
- Rejects changed-contract premium plans whose materialized stop widens beyond
  the selected candidate or lacks finite, same-contract entry/exit geometry.
- Pins each live candidate decision to one active basket generation and reports
  the last terminal execution rejection without relaxing quote or risk checks.
- Rechecks the canonical regime gate immediately before live entry submission;
  the broker-free guarded VWAP probe must carry the completed retest proof.
- Gap repair imports complete, valid observed cached bars only; never invents
  OHLCV fields. Canonical catch-up expands the bounded tail after interruptions.
- Completed observed underlying closes request the manager's coalesced refresh
  after successful indicator ingestion, independently of bracket statistics.
  A failed indicator update cannot advance runner history or live provenance.

Position in the pipeline:
    data/data_hub.py / data/market_data_manager.py -> THIS FILE (runner.py)
    -> execution/order_manager.py -> execution/bracket_manager.py

Owns / does NOT own:
- Owns: strategy evaluation loop, signal->order handoff, execution state machine
  transitions, runner-side history (_symbol_history) and indicator history counts.
- Does NOT own: contract selection, broker history fetching (consumes MDM/DataHub
  context only), or final order placement mechanics (delegates to OrderManager).

Safe-edit notes:
- The execution path is live money. Keep signal gating and the order handoff
  intact; do not add side-channel order placement.
- History readiness uses runner/indicator/MDM counts; keep them consistent with
  app.py's canonical readiness functions.
"""

# ruff: noqa: E501
# mypy: ignore-errors

from __future__ import annotations

import asyncio
import calendar
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
import time
import time as time_module
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from datetime import time as dt_time
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    Literal,
    Mapping,
    MutableMapping,
    Protocol,
    Sequence,
    cast,
)
from zoneinfo import ZoneInfo

import pandas as pd

from nifty_scalper_bot.config import settings as app_settings
from nifty_scalper_bot.config.defaults import (
    DEFAULT_OPTION_EXEC_MIN_BARS as _DEFAULT_OPT_MIN_BARS,
)
from nifty_scalper_bot.config.defaults import (
    QUOTE_STALE_THRESHOLD_MS,
)
from nifty_scalper_bot.config.entry_policy import resolve_entry_policy
from nifty_scalper_bot.config.env_utils import parse_float_env, parse_int_env
from nifty_scalper_bot.config.env_utils import resolve_build_sha as _resolve_build_sha
from nifty_scalper_bot.config.regime_ontology import MarketRegime, normalize_regime
from nifty_scalper_bot.config.settings import get_settings
from nifty_scalper_bot.config.strategy_taxonomy import normalize_strategy_name
from nifty_scalper_bot.core.active_basket import (
    ActiveContractSelection,
    active_contract_selection_from_basket,
    extract_symbol_strike,
)
from nifty_scalper_bot.core.event_bus import EventBus
from nifty_scalper_bot.core.history_roles import (
    history_role_priority,
    resolve_symbol_history_role,
)
from nifty_scalper_bot.core.message_bus import Message, MessageBus
from nifty_scalper_bot.core.strategy_manager import StrategyManager, _context_snapshot_fresh
from nifty_scalper_bot.core.underlying_direction import (
    UnderlyingDirectionObservation,
    UnderlyingDirectionState,
    arbitrate_underlying_direction,
)
from nifty_scalper_bot.core.universe_controller import UniverseController

# Assumes you created the data/constants.py file as advised
from nifty_scalper_bot.data.market_data_manager import (
    MarketDataManager,
    _should_skip_live_nifty_candle,
)
from nifty_scalper_bot.data.normalizers import is_observed_completed_row, normalize_history_row
from nifty_scalper_bot.strategies.order_flow_evidence import TemporalOfiAccumulator
from nifty_scalper_bot.data.pipeline import (
    MarketDataPipeline,
    get_pipeline,
)

# Signals route directly through OrderManager submit/place APIs; no execution hub layer.
from nifty_scalper_bot.core.strategy_vote_policy import (
    verified_range_vwap_final_order_risk,
    verified_range_vwap_reversal,
)
from nifty_scalper_bot.execution.affordability import (
    evaluate_minimum_lot_affordability,
)
from nifty_scalper_bot.execution.bracket_manager import tick_exchange_epoch
from nifty_scalper_bot.execution.margin_engine import estimate_fallback_cash_required
from nifty_scalper_bot.execution.order_manager import OrderType, TradePlan
from nifty_scalper_bot.execution.order_state_machine import (
    ExecutionState,
    OrderStateMachine,
)
from nifty_scalper_bot.execution.ownership import (
    SymbolLifecycleClassification,
    classify_symbol_lifecycle,
)
from nifty_scalper_bot.execution.position_manager import OrderSide, PositionManager
from nifty_scalper_bot.execution.position_snapshot import BrokerExposureState
from nifty_scalper_bot.execution.quote_readiness import (
    evaluate_execution_quote,
    resolve_tick_age_ms,
    resolve_tick_age_seconds,
)
from nifty_scalper_bot.execution.readiness import (
    HistoryReadinessPolicy,
    resolve_max_quote_age_seconds,
    resolve_quote_bid_ask_spread,
)
from nifty_scalper_bot.options.strike_selector import (
    StrikeSelector,
    _parse_strike_from_symbol,
)
from nifty_scalper_bot.risk import RiskManager
from nifty_scalper_bot.risk.expiry_gate import expiry_theta_block, midday_pause_block
from nifty_scalper_bot.strategies.bar_builder import OneMinuteBar, OneMinuteBarBuilder
from nifty_scalper_bot.strategies.indicators import IndicatorEngine
from nifty_scalper_bot.strategies.premium_risk_geometry import (
    anchor_option_geometry_to_execution,
    apply_cost_aware_risk_floor,
    apply_premium_risk_contract,
    replacement_plan_rejection_reason,
    validate_option_premium_geometry,
)
from nifty_scalper_bot.strategies.runtime_context_contract import (
    resolve_entry_direction,
    resolve_entry_context_freshness,
)
from nifty_scalper_bot.strategies.runner_liveness import (
    _disarm_stalled_entry_worker_if_needed,
    _entry_eval_liveness_snapshot,
    get_entry_eval_lifecycle_snapshot,
)
from nifty_scalper_bot.strategies.quote_update_identity import (
    resolve_quote_update_identity,
)
from nifty_scalper_bot.strategies.signal_generator import Signal
from nifty_scalper_bot.strategies.entry_evidence import infer_option_side
from nifty_scalper_bot.strategies.trade_selector import TradeCandidateSelector
from nifty_scalper_bot.strategies.setup_lifecycle import SETUP_LIFECYCLE, SetupStage, transition_setup
from nifty_scalper_bot.utils import metrics
from nifty_scalper_bot.utils.async_helpers import safe_task
from nifty_scalper_bot.utils.log_throttle import (
    log_on_change,
)
from nifty_scalper_bot.utils.log_throttle import (
    log_throttled as log_throttled_live,
)
from nifty_scalper_bot.utils.logging import get_logger, log_throttled
from nifty_scalper_bot.utils.market_hours import (
    SAFE_END,
    SAFE_START,
    MarketState,
    allow_offhours_testing_safe,
    get_market_state,
    get_runtime_market_mode,
    is_market_hours_cached,
    is_market_open_now,
    is_nifty_option_symbol,
    post_market_suppress_candle_gap_warnings,
    stale_threshold_for_symbol,
)
from nifty_scalper_bot.utils.metrics import Counter, signals_generated_total
from nifty_scalper_bot.utils.symbols import (
    canonical,
    enforce_canonical,
    is_strategy_instrument,
    normalize_symbol,
)

if TYPE_CHECKING:
    from nifty_scalper_bot.data.data_hub import DataHub
    from nifty_scalper_bot.data.persistent_state import (
        PersistentStateManager,
        TradeDict,
    )
    from nifty_scalper_bot.execution.order_manager import ExitIntent

LOGGER = get_logger(__name__)


def _update_runner_live_candle(
    builder: OneMinuteBarBuilder,
    symbol: str,
    price: float,
    volume: int,
    timestamp: datetime,
) -> OneMinuteBar | None:
    """Keep LIVE off-session quotes out of the runner's independent bar builder.

    MDM continues publishing quotes for risk/protection, but may quarantine
    its own CandleEngine input. Use the identical source-time session policy
    to prevent runner/indicator drift from the same after-hours quote.
    """
    if _should_skip_live_nifty_candle(symbol, timestamp):
        return None
    return builder.update(price, volume, timestamp)

RELAX_REGIME_FILTER = (
    os.getenv("RELAX_REGIME_FILTER", "true").lower() != "false"
)  # default True: regime starts with no snapshot
MIN_EVAL_INTERVAL_SECONDS = 5.0
_CONTEXT_SESSION_HISTORY_BARS = 400
_CONTEXT_HISTORY_PROBE_INTERVAL_SECONDS = 5.0
_CONTEXT_TARGET_REQUEST_INTERVAL_SECONDS = 30.0
_CANDIDATE_RANK_MISSING_TICK_AGE_MS = 999000.0
_IST = ZoneInfo("Asia/Kolkata")


def _signal_frequency_window_elapsed(
    now_ts: float, *, observation_started_at: float | None = None
) -> bool:
    """Require a full live-entry-hour sample since both session and startup."""
    now_ist = datetime.fromtimestamp(now_ts, _IST)
    session_start = now_ist.replace(
        hour=SAFE_START.hour, minute=SAFE_START.minute, second=0, microsecond=0
    )
    observation_start = max(
        session_start.timestamp(),
        observation_started_at
        if observation_started_at is not None
        else session_start.timestamp(),
    )
    return (
        SAFE_START <= now_ist.time() <= SAFE_END
        and now_ts - observation_start >= 3600.0
    )


_TRUE_VALUES = {"1", "true", "yes", "y", "on", "enable", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "n", "off", "disable", "disabled"}


def _derive_strike_distance_from_atm(
    symbol: str,
    snapshot: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
) -> float | None:
    """Distance in points between a candidate's strike and the ATM strike.

    Used only when the snapshot carries no explicit distance. Returns None when
    either strike is unresolvable, so the caller keeps its explicit "unknown"
    marker instead of inventing a value.
    Args: symbol, snapshot, metadata. Returns: points or None. Raises: none.
    """

    def _num(*values: Any) -> float | None:
        for value in values:
            if value in (None, ""):
                continue
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
        return None

    snap = snapshot or {}
    meta = metadata or {}
    atm = _num(snap.get("atm_strike"), meta.get("atm_strike"))
    if atm is None:
        return None
    strike = _num(snap.get("strike"), meta.get("strike"))
    if strike is None:
        strike = _parse_strike_from_symbol(str(symbol or ""))
    if strike is None or strike <= 0:
        return None
    return abs(strike - atm)


def _strict_replacement_expiry_block_reason(
    original_expiry: str | None,
    selected_expiry: str | None,
    *,
    strict: bool,
) -> str | None:
    """Reject an unverified or conflicting expiry before any strict replacement."""
    if not strict:
        return None
    if not original_expiry or not selected_expiry:
        return "expiry_unverified"
    if original_expiry != selected_expiry:
        return "expiry_mismatch"
    return None


class EntryEvaluationRoute(str, Enum):
    UNDERLYING = "underlying"
    OPTION_CANDIDATE = "option_candidate"
    POSITION_MANAGEMENT = "position_management"
    CONTEXT_ONLY = "context_only"


# Routes whose heavy evaluation is coalesced onto the dedicated entry-eval
# worker. POSITION_MANAGEMENT is deliberately absent: protective/bracket work
# always runs synchronously on the ingestion path and is never deferred.
# CONTEXT_ONLY is included because its heavy body (indicator/context snapshot
# refresh through the full _on_tick) previously ran inline on the MDM/main
# event loop; it is still evaluated, just coalesced to latest state.
_ENTRY_EVAL_COALESCED_ROUTES = frozenset(
    {
        EntryEvaluationRoute.OPTION_CANDIDATE,
        EntryEvaluationRoute.UNDERLYING,
        EntryEvaluationRoute.CONTEXT_ONLY,
    }
)


def _env_flag(name: str, default: bool = False) -> bool:
    """Read bool env flag. Args: name/default. Returns: bool. Raises: none."""
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    LOGGER.warning(
        "INVALID_ENV_BOOL name=%s value=%r default=%s",
        name,
        raw,
        default,
        extra={
            "event": "INVALID_ENV_BOOL",
            "env_name": name,
            "value": raw,
            "default": bool(default),
        },
    )
    return bool(default)


def _env_bool(name: str, default: bool = False) -> bool:
    """Read env var as bool. Args: name/default. Returns: bool. Raises: none."""
    raw = os.getenv(name)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True, slots=True)
class LiveSymbolActivation:
    symbol: str
    token: int | None
    history_ready: bool
    mdm_tracked: bool
    subscription_requested: bool
    subscription_confirmed: bool
    current_generation_tick_received: bool
    runner_delivery_ready: bool
    executable: bool
    blockers: tuple[str, ...]


def _ranked_candidate_for_symbol(candidates: Iterable[Any], symbol: str) -> Any | None:
    """Return the ranked candidate whose instrument exactly matches ``symbol``."""

    symbol_key = normalize_symbol(symbol)
    return next(
        (
            candidate
            for candidate in candidates
            if normalize_symbol(str(getattr(candidate, "symbol", "") or ""))
            == symbol_key
        ),
        None,
    )


def _safe_positive_float(
    value: object, fallback: float, *, minimum: float = 0.0
) -> float:
    fallback_value = max(float(fallback), float(minimum))
    parsed = parse_float_env(value, fallback_value)  # strips inline comments/whitespace
    if parsed <= 0:
        return fallback_value
    return max(parsed, float(minimum))


def safe_positive_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    parsed = parse_int_env(os.getenv(name), default)
    return max(parsed, int(minimum))


def _runner_history_cap() -> int:
    """Return the single Runner history-retention cap for reseed and live ingest."""
    return safe_positive_int_env("RUNNER_SYMBOL_HISTORY_MAX_BARS", 500, minimum=1)


def safe_positive_float_env(
    name: str, default: float, *, minimum: float = 0.0
) -> float:
    return _safe_positive_float(os.getenv(name, default), default, minimum=minimum)


_STRATEGY_SKIP_COUNTER = Counter(
    "strategy_skips_total", "Strategy skip counts by reason", ["reason"]
)

_NIFTY_OPTION_DELTA_GAUGE = metrics.Gauge(
    "nifty_option_best_delta",
    "Delta of the selected NIFTY option candidate",
    ["underlying"],
)

_NIFTY_OPTION_IV_GAUGE = metrics.Gauge(
    "nifty_option_best_iv",
    "Implied volatility of the selected NIFTY option candidate",
    ["underlying"],
)

_NIFTY_OPTION_LIQUIDITY_GAUGE = metrics.Gauge(
    "nifty_option_best_liquidity",
    "Liquidity metric of the selected NIFTY option candidate",
    ["underlying"],
)


@dataclass(slots=True)
class HistorySyncResult:
    """Runner-side synchronization result from canonical MDM bars."""

    symbol: str
    role: str | None
    reason: str
    required_bars: int
    mdm_bars: int
    runner_bars: int
    indicator_bars: int
    success: bool
    failure_reason: str | None = None


@dataclass(slots=True)
class TradeDecisionSnapshot:
    """Latest read-only trade decision exposed to diagnostics."""

    timestamp: str
    symbol: str | None
    direction: str | None
    final_reason: str | None
    live_orders_armed: bool
    candidate_count: int | None = None
    candidate_rejects: Mapping[str, Any] | None = None
    candidate_capacity_decisions: Mapping[str, Any] | None = None
    selected_candidate: str | None = None
    strategy_allowed: bool | None = None
    risk_allowed: bool | None = None
    order_submitted: bool = False


LAST_TRADE_DECISION_SNAPSHOT: TradeDecisionSnapshot | None = None


class OrderRouter(Protocol):
    """Protocol for order placement and management."""

    def place_order(
        self,
        *,
        symbol: str,
        side: Literal["BUY", "SELL"],
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trace_id: str | None = None,
    ) -> str: ...

    def place_reduce_only_exit(self, intent: ExitIntent) -> str | None: ...

    def consume_skip_reason(self) -> str | None: ...

    def get_order(self, order_id: str) -> Any | None: ...


@dataclass(slots=True)
class TradeRecord:
    """Record summarizing trade submissions for auditing."""

    timestamp: datetime
    action: str
    quantity: int
    price: float
    status: str
    reason: str | None = None
    order_id: str | None = None
    reason_tags: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable representation of the trade record."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "action": self.action,
            "quantity": self.quantity,
            "price": self.price,
            "status": self.status,
            "reason": self.reason,
            "order_id": self.order_id,
            "reason_tags": dict(self.reason_tags) if self.reason_tags else None,
        }


@dataclass(slots=True)
class SignalExecutionResult:
    """Structured signal execution outcome. Args: fields. Returns: result. Raises: none."""

    accepted: bool
    reason: str
    order_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExecutionModeSnapshot:
    execution_mode: str
    env_live_enabled: bool
    paper_enabled: bool
    shadow_mode_enabled: bool
    order_manager_live: bool | None
    is_live_mode: bool


@dataclass(slots=True)
class ExecutionReadinessResult:
    allowed: bool
    reason: str = "allowed"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OptionSideReadiness:
    side: Literal["CE", "PE"]
    symbol: str | None
    token: int | None
    subscribed: bool
    quote_fresh: bool
    depth_ready: bool
    history_count: int
    required_bars: int
    history_ready: bool
    executable: bool
    blockers: tuple[str, ...]
    subscription_requested: bool = False


@dataclass(slots=True)
class StrategyRunnerConfig:
    """Configuration controlling runner level behaviour."""

    # Existing
    min_indicator_bars: int = 20
    max_trade_history: int = 100
    fetch_history_on_startup: bool = False

    # ✅ REQUIRED FIX (missing fields)
    signal_cooldown_seconds: float = 3.0
    trade_cooldown_seconds: float = 10.0

    # Lightweight pre-strategy same-bar throttle. Env override keeps runtime tuning explicit.
    same_bar_periodic_eval_seconds: float = field(
        default_factory=lambda: safe_positive_float_env(
            "RUNNER_SAME_BAR_PERIODIC_EVAL_SECONDS", 5.0, minimum=0.0
        )
    )

    def __post_init__(self) -> None:
        if self.min_indicator_bars < 0:
            raise ValueError("min_indicator_bars must be non-negative")

        if self.max_trade_history <= 0:
            raise ValueError("max_trade_history must be positive")

        # ✅ Validation for new fields
        if self.signal_cooldown_seconds < 0:
            raise ValueError("signal_cooldown_seconds must be >= 0")

        if self.trade_cooldown_seconds < 0:
            raise ValueError("trade_cooldown_seconds must be >= 0")

        if self.same_bar_periodic_eval_seconds < 0:
            raise ValueError("same_bar_periodic_eval_seconds must be >= 0")


class RunnerState(Enum):
    """State machine for strategy runner lifecycle."""

    STARTING = 1
    BOOTING = 1
    HISTORICAL_READY = 2
    LIVE_READY = 3
    EXECUTION_ENABLED = 4


class SymbolState(Enum):
    """Hydration lifecycle state maintained per symbol."""

    DISCOVERED = "discovered"
    HYDRATING = "hydrating"
    READY = "ready"
    DEGRADED = "degraded"
    SUSPENDED = "suspended"


@dataclass(slots=True)
class SymbolRuntimeState:
    """Mutable runtime data maintained per symbol."""

    symbol: str
    history_limit: int
    active: bool = True
    last_tick: dict[str, Any] | None = None
    last_signal_at: datetime | None = None
    last_trade_at: float | None = None
    last_order_id: str | None = None
    last_trade_symbol: str | None = None
    strategy_data: dict[str, Any] = field(default_factory=dict)
    vwap: float | None = None
    session_vwap_volume: int = 0
    session_vwap_turnover: float = 0.0
    _last_strategy_eval: datetime | None = None  # [FIX] For Throttling strategy calls
    _last_eval_bar_ts: datetime | None = None
    trade_history: Deque[TradeRecord] = field(init=False)

    def __post_init__(self) -> None:
        self.trade_history = deque(maxlen=self.history_limit)
        self.last_trade_at = _coerce_epoch_seconds(self.last_trade_at)

    def trade_cooldown_remaining(self, now: float, cooldown_seconds: float) -> float:
        """Return remaining trade cooldown seconds without crashing on old state."""
        last_trade_at = _coerce_epoch_seconds(getattr(self, "last_trade_at", None))
        if last_trade_at is None or cooldown_seconds <= 0:
            return 0.0

        elapsed = max(0.0, float(now) - last_trade_at)
        return max(0.0, float(cooldown_seconds) - elapsed)

    def snapshot(self) -> dict[str, Any]:
        """Return a serialisable snapshot of the symbol state."""
        return {
            "active": self.active,
            "last_signal_at": _format_dt(self.last_signal_at),
            "last_trade_at": _coerce_epoch_seconds(
                getattr(self, "last_trade_at", None)
            ),
            "last_order_id": getattr(self, "last_order_id", None),
            "last_trade_symbol": getattr(self, "last_trade_symbol", None),
            "trade_history": [record.to_dict() for record in self.trade_history],
            "strategy_data": dict(self.strategy_data),
        }


def _coerce_epoch_seconds(value: float | int | str | datetime | None) -> float | None:
    """Convert persisted runtime timestamps to epoch seconds for cooldown checks."""
    if value is None:
        return None

    if isinstance(value, datetime):
        normalized = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return float(normalized.timestamp())

    try:
        epoch_seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if epoch_seconds != epoch_seconds or epoch_seconds < 0.0:
        return None
    return epoch_seconds


def _format_dt(value: datetime | None) -> str | None:
    """Format datetime to UTC ISO format string."""
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def _extract_float(payload: Mapping[str, Any], *keys: str) -> float | None:
    """Return the first float value available across *keys*."""
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        try:
            number = float(value)
            if number == number:  # guard NaN
                return number
        except (TypeError, ValueError):
            continue
    return None


def _resolve_quote_bid_ask_spread(
    quote: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None, str]:
    """Resolve bid/ask/spread via the shared execution-readiness quote helper."""
    return resolve_quote_bid_ask_spread(dict(quote or {}))


def _extract_int(payload: Mapping[str, Any], *keys: str) -> int:
    """Return the first integer value available across *keys*."""
    for key in keys:
        value = payload.get(key)
        if value is None:
            continue
        try:
            return int(float(value))
        except (TypeError, ValueError):
            continue
    return 0


def _extract_timestamp(payload: Mapping[str, Any], fallback: datetime) -> datetime:
    """Extract a timestamp from *payload* or return *fallback*."""
    candidate = (
        payload.get("exchange_timestamp")
        or payload.get("timestamp")
        or payload.get("ts")
        or payload.get("ts_ms")
        or payload.get("last_trade_time")
    )

    if isinstance(candidate, datetime):
        if candidate.tzinfo is None:
            return candidate.replace(tzinfo=timezone.utc)
        return candidate.astimezone(timezone.utc)

    if isinstance(candidate, (int, float)):
        try:
            value = float(candidate)
            if value > 1e12:
                return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc)
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, ValueError, OSError):
            return fallback

    if isinstance(candidate, str):
        try:
            return datetime.fromisoformat(candidate.replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
        except Exception:
            return fallback

    return fallback


def _is_monthly_expiry(expiry: datetime) -> bool:
    """Return True when *expiry* corresponds to the monthly contract."""
    normalized = expiry if expiry.tzinfo else expiry.replace(tzinfo=timezone.utc)
    expiry_date = normalized.date()
    last_day = calendar.monthrange(expiry_date.year, expiry_date.month)[1]
    anchor = datetime(
        expiry_date.year,
        expiry_date.month,
        last_day,
        normalized.hour,
        normalized.minute,
        normalized.second,
        normalized.microsecond,
        tzinfo=normalized.tzinfo,
    )

    while anchor.weekday() != 1:  # FIX S13: Tuesday = 1 (NIFTY expiry day)
        anchor -= timedelta(days=1)

    return anchor.date() == expiry_date


class StrategyRunner:
    """Coordinate market data events with strategy and execution managers."""

    def __init__(
        self,
        *,
        market_data_manager: MarketDataManager,
        indicator_engine: IndicatorEngine,
        strategy_manager: StrategyManager,
        risk_manager: RiskManager,
        order_manager: OrderRouter,
        position_manager: PositionManager,
        message_bus: MessageBus | None = None,
        config: StrategyRunnerConfig | None = None,
        datahub=None,
        data_hub: "DataHub | None" = None,
        strike_selector: StrikeSelector | None = None,
        bracket_manager: Any | None = None,
        strategy_profile: Mapping[str, Any] | None = None,
    ) -> None:
        self._market_data = market_data_manager
        self._indicator_engine = indicator_engine
        self._strategy_manager = strategy_manager
        self._strategy_profile = dict(strategy_profile or {})
        self._risk_manager = risk_manager
        self._order_manager = order_manager
        self._position_manager = position_manager
        self._message_bus = message_bus
        self._config = config or StrategyRunnerConfig()
        self._logger = get_logger(__name__)
        self._logger.debug(
            "StrategyRunner using MessageBus id=%s", id(self._message_bus)
        )
        # ✅ FIX 1: Ensure 'data' directory exists to prevent Persistence Crash
        try:
            os.makedirs("data", exist_ok=True)
            self._logger.info("✅ Verified 'data/' directory exists for persistence.")
        except Exception as e:
            self._logger.error(f"❌ Failed to create 'data/' directory: {e}")
        self._data_hub = data_hub
        self.datahub = datahub or data_hub
        # Spec: optional injected canonical hydration callback. When set by the
        # app/runtime layer it routes hydration through
        # resolve_history_policy -> ensure_symbol_runtime_history ->
        # MDM.ensure_history -> sync_history_from_mdm. Signature:
        #   async def(symbol, *, role, phase, reason, required_bars=None,
        #             target_bars=None) -> RuntimeHistoryResult-like
        # None means canonical runtime hydration is unavailable: prewarm and
        # short-history requests fail safely (CANONICAL_HISTORY_ENSURER_MISSING)
        # without falling back to DataHub or broker hydration.
        self._runtime_history_ensurer: Callable[..., Any] | None = None
        # Runner-level dedupe for canonical history scheduling (not MDM's own
        # inflight map). Keyed by canonical symbol; added before scheduling,
        # removed in finally.
        self._runtime_history_ensure_inflight: dict[str, int] = {}
        self._runtime_history_ensure_roles: dict[str, str | None] = {}
        self._datahub_registered_symbols: set[str] = set()
        self._strike_selector = strike_selector
        self._bracket_manager = bracket_manager
        # When broker sync prunes externally-closed positions (manual square-off /
        # auto-square-off), drop their brackets so they are not re-adopted forever.
        try:
            if self._position_manager is not None and hasattr(
                self._position_manager, "set_on_symbols_flat"
            ):
                self._position_manager.set_on_symbols_flat(self._on_symbols_flat)
        except Exception:  # noqa: BLE001
            pass
        self._symbol_source: MarketDataManager | None = None
        self._main_loop: asyncio.AbstractEventLoop | None = None
        self._legacy_tick_subscription_mode = os.getenv(
            "STRATEGY_RUNNER_LEGACY_SUBSCRIBE", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._allow_eval_without_new_bar = os.getenv(
            "RUNNER_ALLOW_EVAL_WITHOUT_NEW_BAR", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._eval_without_new_bar_seconds = max(
            1.0,
            float(os.getenv("RUNNER_EVAL_WITHOUT_NEW_BAR_SECONDS", "15")),
        )
        self._last_same_bar_eval_ts_by_symbol: dict[str, float] = {}
        self._last_periodic_eval_at_by_symbol: dict[str, float] = {}
        self._last_eval_bar_key_by_symbol: dict[str, Any] = {}
        self._last_eval_direction_generation_by_symbol: dict[
            str, tuple[tuple[str, int, str], ...]
        ] = {}
        self._last_strategy_eval_wall_ts_by_symbol: dict[str, float] = {}
        self._last_pregate_log_at_by_symbol_reason: dict[tuple[str, str], float] = {}
        self._last_eval_price_by_symbol: dict[str, float] = {}
        self._last_same_bar_eval_block_reason_by_symbol: dict[str, str] = {}
        self._last_same_bar_eval_block_detail_by_symbol: dict[str, dict[str, Any]] = {}
        self._tick_log_throttle_seconds = max(
            1.0,
            float(os.getenv("RUNNER_TICK_LOG_THROTTLE_SECONDS", "120")),
        )
        self._bar_log_throttle_seconds = max(
            1.0,
            float(os.getenv("RUNNER_BAR_LOG_THROTTLE_SECONDS", "120")),
        )
        self._eval_log_throttle_seconds = max(
            1.0,
            float(os.getenv("RUNNER_EVAL_LOG_THROTTLE_SECONDS", "60")),
        )
        self._cooldown_log_throttle_seconds = max(
            1.0,
            float(os.getenv("RUNNER_COOLDOWN_LOG_THROTTLE_SECONDS", "60")),
        )
        self._index_stale_tick_seconds = max(
            1.0,
            float(os.getenv("RUNNER_INDEX_STALE_TICK_SECONDS", "120")),
        )
        self._future_stale_tick_seconds = max(
            1.0,
            float(os.getenv("RUNNER_FUTURE_STALE_TICK_SECONDS", "120")),
        )
        self._option_stale_tick_seconds = max(
            1.0,
            float(os.getenv("RUNNER_OPTION_STALE_TICK_SECONDS", "900")),
        )
        self._generic_stale_tick_seconds = max(
            1.0,
            float(os.getenv("RUNNER_GENERIC_STALE_TICK_SECONDS", "60")),
        )
        self._no_signal_log_throttle_seconds = max(
            1.0,
            float(os.getenv("RUNNER_NO_SIGNAL_LOG_THROTTLE_SECONDS", "300")),
        )
        self._block_low_volatility = os.getenv(
            "RUNNER_BLOCK_LOW_VOLATILITY", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._log_throttle_state: dict[str, float] = {}
        self._first_tick_logged_symbols: set[str] = set()
        self._first_live_bar_logged_symbols: set[str] = set()
        self._symbol_last_signal_ts: dict[str, float] = {}
        self._terminal_signal_trace_ids: dict[str, float] = {}
        self._terminal_signal_lock = threading.RLock()
        # Keep strong references to fire-and-forget preparation tasks until
        # completion. asyncio's event loop keeps only weak task references.
        self._signal_preparation_tasks: set[asyncio.Task[None]] = set()
        self._underlying_last_signal_ts: dict[str, float] = {}
        self._reason_last_signal_ts: dict[str, float] = {}
        self._submitted_entry_order_context: dict[str, dict[str, Any]] = {}
        self._signal_reject_cooldown_ts: dict[str, float] = {}
        self._execution_reject_cooldown_ts: dict[str, float] = {}
        self._exec_reject_runtime_not_ready_seconds = max(
            1.0,
            float(
                os.getenv("EXEC_REJECT_COOLDOWN_RUNTIME_NOT_READY_SECONDS", "10") or 10
            ),
        )
        self._exec_reject_invalid_lot_seconds = max(
            1.0,
            float(os.getenv("EXEC_REJECT_COOLDOWN_INVALID_LOT_SECONDS", "300") or 300),
        )
        self._exec_reject_rr_seconds = 5.0
        self._exec_reject_margin_seconds = 30.0
        self._exec_reject_position_seconds = 15.0
        self._order_attempt_window: Deque[float] = deque()
        self._signal_attempt_debounce_seconds = max(
            0.5, float(os.getenv("SIGNAL_ATTEMPT_DEBOUNCE_SECONDS", "2") or 2)
        )
        self._signal_attempt_debounce_state: dict[str, dict[str, Any]] = {}
        # Live scalping tuning note (documentation only; defaults remain unchanged):
        # RUNNER_UNDERLYING_SIGNAL_COOLDOWN_SECONDS=20
        # RUNNER_REASON_SIGNAL_COOLDOWN_SECONDS=30
        # SIGNAL_REJECT_COOLDOWN_SECONDS=15
        # RUNNER_MAX_ORDER_ATTEMPTS_PER_MINUTE=5
        self._underlying_signal_cooldown_seconds = max(
            1.0,
            float(os.getenv("RUNNER_UNDERLYING_SIGNAL_COOLDOWN_SECONDS", "20") or 20),
        )
        self._reason_signal_cooldown_seconds = max(
            1.0, float(os.getenv("RUNNER_REASON_SIGNAL_COOLDOWN_SECONDS", "30") or 30)
        )
        self._max_order_attempts_per_minute = max(
            1, int(os.getenv("RUNNER_MAX_ORDER_ATTEMPTS_PER_MINUTE", "5") or 5)
        )
        self._runtime_data_hard_ready = False
        self._runtime_evaluation_ready = False
        self._runtime_live_orders_armed = False
        self._runtime_execution_ready_by_symbol: dict[str, bool] = {}
        self._runtime_capacity_snapshot: tuple[
            float, tuple[str, str], dict[str, int], dict[str, dict[str, object]]
        ] | None = None
        self._runtime_symbol_last_ready_at: dict[str, float] = {}
        self._runtime_readiness_reason: str | None = None
        self._runtime_readiness_recompute_callback: Callable[[str], Any] | None = None
        self._eval_stall_recovery_attempted = False
        self._last_trade_decision: TradeDecisionSnapshot | None = None
        self._runtime_indicators: dict[str, dict[str, Any]] = {}
        self._last_direction_context: dict[str, Any] | None = None
        self._runtime_startup_ready = False
        self._startup_gate_last_log_ts = 0.0
        self._active_selected_ce: str | None = None
        self._active_selected_pe: str | None = None
        self._selected_ce_symbol: str | None = None
        self._selected_pe_symbol: str | None = None
        self._active_atm_strike: int | None = None
        self._active_option_symbols: set[str] = set()
        self._active_basket_all_symbols: set[str] = set()
        self._active_basket_token_by_symbol: dict[str, int] = {}
        self._active_contract_basket: Mapping[str, Any] | None = None
        self._active_selection_sync_log_key: tuple[str, str, str | None] | None = None
        self._active_selection_drift_log_key: (
            tuple[str | None, str | None, str | None, str | None, str | None] | None
        ) = None
        self._selected_option_prewarm_inflight: set[str] = set()
        self._selected_option_prewarm_last: dict[str, float] = {}
        self._selected_option_prewarm_cooldown_s = max(
            1.0,
            parse_float_env(
                os.getenv("HYDRATION_RETRY_COOLDOWN_SECONDS")
                or os.getenv("SELECTED_OPTION_PREWARM_COOLDOWN_SECONDS"),
                60.0,
            ),
        )
        self._pending_selected_ce: str | None = None
        self._pending_selected_pe: str | None = None
        self._pending_atm_strike: int | None = None

        if self._message_bus is None:
            raise RuntimeError("MessageBus not injected into StrategyRunner")

        self._logger.info(
            "StrategyRunner initialized with MessageBus: ticks=MDM-callback signals=MessageBus"
        )
        self._logger.info(
            "RUNNER_INTRABAR_EVAL_CONFIG enabled=%s selected_seconds=%s non_selected_seconds=%s near_selected_points=%s min_price_move_pct=%s",
            os.getenv("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", "true"),
            os.getenv("RUNNER_INTRABAR_EVAL_SELECTED_SECONDS", "10"),
            os.getenv("RUNNER_INTRABAR_EVAL_NON_SELECTED_SECONDS", "60"),
            os.getenv("RUNNER_INTRABAR_NEAR_SELECTED_POINTS", "100"),
            os.getenv("RUNNER_INTRABAR_EVAL_MIN_PRICE_MOVE_PCT", "0.12"),
        )

        hedge_env = os.getenv("NSB__ALLOW_HEDGE_ENTRIES", "false").strip().lower()
        self._allow_hedge_entries = hedge_env in {"1", "true", "yes", "on"}
        allow_poll_env = os.getenv("ALLOW_POLLING_FALLBACK", "true").strip().lower()
        self._allow_polling_fallback = allow_poll_env in {"1", "true", "yes", "on"}

        self._options_long_only = True
        self._legacy_side_to_type = False
        self._monthly_halt_minutes = 0
        if strike_selector is not None:
            try:
                selector_settings = strike_selector.settings
                self._options_long_only = getattr(selector_settings, "long_only", True)
                self._legacy_side_to_type = getattr(
                    selector_settings, "legacy_side_to_type", False
                )
                self._monthly_halt_minutes = max(
                    0, int(getattr(selector_settings, "monthly_halt_minutes", 0))
                )
            except Exception as exc:
                self._logger.debug(
                    "Unable to read selector settings: %s", exc, exc_info=True
                )

        self._trade_candidate_selector = TradeCandidateSelector(
            option_metrics_getter=getattr(self._data_hub, "get_option_metrics", None),
            lot_size_resolver=getattr(self._order_manager, "resolve_lot_size", None),
        )
        self._trade_counter_by_symbol_candle: Dict[str, dict] = {}
        self._settings = get_settings()
        self._lock = threading.RLock()
        self._trade_counter_lock = threading.Lock()
        self._running = False
        self._trading_paused = False
        self.ready = False
        self._active_symbols: set[str] = set()
        self._suspended_context_symbols: set[str] = set()
        self._suspended_context_symbol_until: dict[str, float] = {}
        self._order_failure_cooldown_until: dict[str, float] = {}
        self._order_failure_cooldown_seconds = _safe_positive_float(
            os.getenv("ORDER_FAILURE_COOLDOWN_SECONDS"), 120.0, minimum=1.0
        )
        self._futures_context_suspension_seconds = _safe_positive_float(
            os.getenv("FUTURES_CONTEXT_SUSPENSION_SECONDS"), 300.0, minimum=1.0
        )
        self._tracked_symbols: set[str] = set()
        self._live_symbols: set[str] = set()
        self._symbol_state: Dict[str, SymbolRuntimeState] = {}
        self._callbacks: MutableMapping[str, Callable[[dict], None]] = {}
        self._bar_builders: Dict[str, OneMinuteBarBuilder] = {}
        self._last_bar_ts: dict[str, datetime] = {}
        self._orchestrator = getattr(strategy_manager, "orchestrator", None)
        self._persistent_state: PersistentStateManager | None = None
        self._orders_in_flight: dict[str, float] = {}
        self._orders_lock = threading.RLock()
        self.orders_in_flight: set[str] = set()
        self.order_lock = asyncio.Lock()
        self._order_timeout_sec = 10
        self._execution_state_lock = threading.RLock()
        self._execution_state_by_symbol: dict[str, OrderStateMachine] = {}
        # Stale ORDER_PENDING past this age with no backing order is recoverable.
        self._order_pending_timeout_seconds: float = parse_float_env(
            os.getenv("ORDER_PENDING_TIMEOUT_SECONDS"), 15.0
        )
        self._event_bus = EventBus()
        self._entry_lock = threading.Lock()  # Atomic entry lock
        self._last_cumulative_volume: dict[str, int] = {}
        self._last_valid_price: dict[str, float] = {}
        self._last_valid_price_ts: dict[str, datetime] = {}
        # Global risk-halt latch keeps control-plane work quiet once breaker trips.
        # We intentionally keep this sticky so per-symbol loops cannot spam checks/logs.
        self._risk_halt_active = False
        self._risk_halt_logged = False
        warmup_bars = 20
        self._required_candles = max(
            warmup_bars,
            self._config.min_indicator_bars,
            int(os.getenv("REQUIRED_CANDLES", str(warmup_bars))),
        )
        self._context_required_bars = max(50, self._required_candles)
        self._option_required_bars = 5
        self._max_symbol_count: int = int(os.getenv("STRATEGY_MAX_SYMBOL_COUNT", "32"))
        self._universe_controller = UniverseController()
        self._universe_dynamic_mode = bool(
            getattr(get_settings(), "universe_dynamic_mode", True)
        )
        self._history_gate_failed: bool = False
        self._backfill_task_started = False
        self._history_ready_by_symbol: dict[str, bool] = {}
        self._required_symbol_count: int = int(os.getenv("REQUIRED_SYMBOL_COUNT", "1"))
        self._symbol_states: dict[str, SymbolState] = {}
        self._symbol_bar_count: dict[str, int] = {}
        self._last_eval_ts: dict[str, float] = defaultdict(float)
        self._eval_gate_lock = threading.Lock()
        self._last_global_eval_ts: float = time.monotonic()
        self._last_tick_seen_ts: float = time.monotonic()
        self._runner_started_mono: float = self._last_tick_seen_ts
        self._last_selected_option_tick_ts: float = 0.0
        self._last_selected_candidate_eval_completed_ts: float = 0.0
        self._runner_tick_received_count: int = 0
        self._last_runner_tick_received_at: float = 0.0
        self._entry_eligible_tick_count: int = 0
        self._last_entry_eligible_tick_at: float = 0.0
        self._entry_eval_enqueue_count: int = 0
        self._last_entry_eval_enqueued_at: float = 0.0
        self._entry_eval_started_count: int = 0
        self._last_entry_eval_started_at: float = 0.0
        self._entry_eval_completed_count: int = 0
        self._last_entry_eval_completed_at: float = 0.0
        self._selected_candidate_eval_completed_count: int = 0
        self._last_tick_time_by_symbol: dict[str, float] = defaultdict(float)
        self._runtime_indicators: dict[str, dict[str, Any]] = {}
        self._last_direction_context: dict[str, Any] | None = None
        self._last_tick: dict[str, dict[str, Any]] = {}
        self._temporal_ofi = TemporalOfiAccumulator()
        self._symbol_locks: defaultdict[str, threading.Lock] = defaultdict(
            threading.Lock
        )
        self._last_ws_stale_log_ts_by_symbol: dict[str, float] = defaultdict(float)
        self._last_ws_reconnect_attempt_ts: float = 0.0
        # Health-watchdog cadence: the scan was previously executed for every
        # accepted tick on the tick thread.
        self._health_watchdog_lock = threading.Lock()
        self._health_watchdog_last_run: float = 0.0
        self._health_watchdog_running: bool = False
        self._health_watchdog_skipped: int = 0
        # parse_float_env takes the *value*, not the variable name: passing the
        # name made every deployment fall back to the default with a warning.
        self._health_watchdog_interval_s: float = parse_float_env(
            os.getenv("HEALTH_WATCHDOG_INTERVAL_SECONDS"), 5.0
        )
        # Longest silence tolerated from the entry evaluator while live ticks
        # keep arriving. Bar-close evaluation is ~60s, so the default allows two
        # full cycles before declaring the dispatch path dead.
        self._entry_eval_dispatch_stall_s: float = parse_float_env(
            os.getenv("ENTRY_EVAL_DISPATCH_STALL_SECONDS"), 120.0
        )
        # Compatibility mirror of authoritative MDM CandleEngine objects only.
        # StrategyRunner must never instantiate or mutate separate engines.
        self._candle_engines: dict[str, Any] = {}
        # STEP 1/4: Single deterministic pipeline — ticks flow here → closed candles only
        self._pipeline: MarketDataPipeline = get_pipeline(store_maxlen=1500)
        self._symbol_history: dict[str, list[OneMinuteBar]] = {}
        self._recent_history_cache: dict[str, list[OneMinuteBar]] = {}
        self._restored_from_cache_symbols: set[str] = set()
        self._hydration_ready_streak: dict[str, int] = {}
        self._frozen_universe: set[str] = set()
        self._vwap_state: dict[str, dict[str, Any]] = {}
        self._last_readiness_update_by_symbol: dict[str, datetime] = {}
        self._rate_limit_backoff_until_by_symbol: dict[str, float] = {}
        self._hydration_attempted_symbols: set[str] = set()
        self._last_hydration_reason_by_symbol: dict[str, str] = {}
        self._strategy_slot_limit: int = max(
            1,
            int(os.getenv("MAX_CONCURRENT_STRATEGIES", "3")),
        )
        self._history_cache_dir = Path(".cache/candles")
        self._history_cache_dir.mkdir(parents=True, exist_ok=True)
        self._ingest_lock = asyncio.Lock()
        self._hydration_complete = False
        self._quarantined_symbols: set[str] = set()
        self._session_gap_count: dict[str, int] = {}
        self._runner_state: RunnerState = RunnerState.STARTING
        self._active_orphan_guards: set[str] = set()
        self._orphan_retry_count: dict[str, int] = {}
        self._orphan_retry_last_attempt: dict[str, float] = {}
        self._signals_last_hour: Deque[float] = deque(maxlen=1000)
        # The deque resets on restart, so the observed-hour clock must too.
        self._signal_frequency_monitor_started_at: float = time.time()
        self._last_signal_frequency_check_ts: float = 0.0
        self._last_eval_queue_log_ts: float = 0.0
        self._eval_queue_depth = 0
        self._eval_queue_peak = 0
        self._eval_queue_lock = threading.Lock()
        self._eval_in_progress_symbols: set[str] = set()
        # Bounded new-entry evaluation coalescing (protected by
        # _eval_gate_lock, reused rather than a new lock). Ticks routed to
        # OPTION_CANDIDATE/UNDERLYING/CONTEXT_ONLY mark the symbol pending
        # here and schedule at most one drain task instead of running the
        # heavy phase9 body inline on the MDM/DataHub tick-ingestion stack.
        # POSITION_MANAGEMENT is never deferred.
        self._pending_entry_eval_symbols: set[str] = set()
        self._entry_eval_generation_by_symbol: dict[str, int] = defaultdict(int)
        self._entry_eval_drained_generation: dict[str, int] = {}
        self._entry_eval_trace_id_by_symbol: dict[str, str] = {}
        self._entry_eval_drain_scheduled: bool = False
        self._entry_eval_active: bool = False
        self._entry_eval_active_started_at: float | None = None
        self._entry_eval_active_symbol: str | None = None
        self._entry_eval_active_phase: str | None = None
        self._entry_eval_stall_disarmed: bool = False
        self._entry_eval_drain_count: int = 0
        self._entry_eval_reschedule_count: int = 0
        self._entry_eval_last_progress_ts: float = time.monotonic()
        self._entry_eval_shutdown: bool = False
        # True only once canonical startup has handed over the authoritative
        # running application loop via attach_runtime_loop().
        self._runtime_loop_attached: bool = False
        # Exactly one dedicated worker. The heavy phase9 _on_tick body runs
        # here instead of on the MDM/main event loop, so tick draining,
        # candle construction, heartbeat and context freshness keep running
        # while a strategy evaluation is in flight. max_workers=1 preserves
        # the existing serial entry-evaluation semantics (no concurrent
        # mutation of Runner state, no duplicate concurrent evaluations).
        # Never the default shared executor: this path is stateful.
        self._entry_eval_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="nifty-entry-eval",
        )
        # Legacy activity combines accepted runner ticks and phase-9 entries.
        # Keep it for compatibility, but expose the two real quantities separately.
        self._eval_counter = 0
        self._runner_tick_counter = 0
        self._phase9_eval_counter = 0
        self._candidate_counter = 0
        self._structural_approved_counter = 0
        # Keep interval metrics for ENGINE_SUMMARY, but preserve cumulative
        # counters for health/no-trade reporting across minute boundaries.
        self._candidate_total_count = 0
        self._structural_approved_total_count = 0
        self._regime_block_counter = 0
        self._last_regime_hard_block_count = 0
        self._capital_block_counter = 0
        self._spot_stale_flag = False
        self._last_summary_log = time.monotonic()
        self._last_system_heartbeat_log = time.monotonic()
        self._last_strategy_status_log = time.monotonic()
        self._strategy_window_symbols: set[str] = set()
        self._strategy_window_signals = 0
        self._strategy_window_trailing_updates = 0
        self._candle_versions: dict[str, int] = defaultdict(int)
        self._last_strategy_versions: dict[str, int] = defaultdict(int)
        self._quote_update_versions: dict[str, int] = defaultdict(int)
        self._execution_candidate_basket_cache: dict[
            tuple[str, str, int, int], dict[str, Any]
        ] = {}
        self._execution_candidate_basket_cache_ttl_seconds: float = float(
            os.getenv("EXECUTION_CANDIDATE_BASKET_CACHE_TTL_SECONDS", "2.0") or "2.0"
        )
        self._symbol_has_completed_strategy_eval: set[str] = set()
        self._gap_repair_inflight: set[str] = set()
        # BUG W1 FIX: track symbols that have received at least one LIVE (non-backfill)
        # completed bar.  Used by the PHASE-9 stale-bar gate instead of
        # _symbol_history, which is populated by hydration bars (hours old).
        # Without this, has_live_bars=True from day 1 → bar_age=18h >> threshold
        # → stale-bar gate fires on the FIRST tick → PHASE-7 same-bar-skip then
        # blocks all subsequent ticks → zero strategy evaluations until first live
        # bar closes (up to 60 s after startup).
        self._live_bar_seen: set[str] = set()
        self._data_phase: dict[str, str] = {}
        self._symbol_execution_phase: dict[str, str] = {}
        # BUG W2 FIX: emit a one-shot INFO log when indicator warmup first clears
        # for each symbol so Railway logs confirm the moment strategies become active.
        self._warmup_complete_logged: set[str] = set()
        self._session_allow_out_of_hours = allow_offhours_testing_safe()
        self._max_nifty_positions = int(os.getenv("MAX_NIFTY_POSITIONS", "1"))
        self._last_regime_by_symbol: dict[str, MarketRegime] = {}
        self._last_regime_inputs_by_symbol: dict[str, dict[str, Any]] = {}
        self._build_info = {
            "git_sha": _resolve_build_sha(),
            "git_branch": os.getenv("GIT_BRANCH", "unknown"),
            "deployment_id": os.getenv("DEPLOYMENT_ID", "unknown"),
            "build_time": os.getenv("BUILD_TIME", "unknown"),
            "strategy_profile_version": self._strategy_profile.get("version")
            or os.getenv("STRATEGY_PROFILE_VERSION", "unknown"),
        }

        # FIX S10-2: wire bracket-exit callback so direction lock clears on SL/TP
        if self._bracket_manager is not None and hasattr(
            self._bracket_manager, "attach_on_exit_complete"
        ):
            self._bracket_manager.attach_on_exit_complete(
                self._on_bracket_exit_complete
            )

    def _on_bracket_exit_complete(self, symbol: str, *args: Any, **kwargs: Any) -> None:
        """Clear runner state and release entry guards after a bracket exit."""
        try:
            if not symbol:
                return

            logger = getattr(self, "_logger", LOGGER)
            logger.info("BRACKET_EXIT_COMPLETE symbol=%s", symbol)
            outcome = kwargs.get("outcome")
            if outcome is None and args:
                outcome = args[0]
            if outcome is None:
                getter = getattr(
                    getattr(self, "_bracket_manager", None),
                    "get_completed_trade_outcome",
                    None,
                )
                if callable(getter):
                    outcome = getter(symbol)
            if isinstance(outcome, Mapping):
                # Structural stop rearm: PositionManager.close_position is only
                # reached on session square-off, so the bracket exit outcome is
                # the canonical stop-loss event for the re-entry guard.
                recorder = getattr(
                    getattr(self, "_position_manager", None),
                    "record_stop_exit",
                    None,
                )
                if callable(recorder):
                    try:
                        if recorder(
                            outcome.get("symbol") or symbol,
                            outcome.get("exit_reason"),
                            net_pnl=outcome.get("net_pnl"),
                            setup_id=outcome.get("setup_id"),
                            setup_candle_timestamp=outcome.get(
                                "setup_candle_timestamp"
                            ),
                        ):
                            logger.warning(
                                "STOP_REARM_LATCHED symbol=%s exit_reason=%s",
                                symbol,
                                outcome.get("exit_reason"),
                                extra={
                                    "event": "STOP_REARM_LATCHED",
                                    "symbol": symbol,
                                    "exit_reason": outcome.get("exit_reason"),
                                },
                            )
                    except Exception as exc:  # noqa: BLE001 - release must continue
                        logger.error(
                            "STOP_REARM_LATCH_FAILED symbol=%s error=%s",
                            symbol,
                            exc,
                            exc_info=exc,
                        )
                strategy_name = str(outcome.get("strategy_name") or "").strip()
                net_pnl = outcome.get("net_pnl")
                completed_net_pnl = None
                if outcome.get("ledger_complete") is True and net_pnl is not None:
                    try:
                        candidate_net_pnl = float(net_pnl)
                    except (TypeError, ValueError):
                        candidate_net_pnl = float("nan")
                    if math.isfinite(candidate_net_pnl):
                        completed_net_pnl = candidate_net_pnl
                circuit = getattr(
                    getattr(self, "_risk_manager", None),
                    "record_completed_trade",
                    None,
                )
                if callable(circuit) and completed_net_pnl is not None:
                    effective_costs = outcome.get("effective_costs")
                    if not isinstance(effective_costs, Mapping):
                        effective_costs = outcome.get("estimated_costs")
                    cost_total = 0.0
                    if isinstance(effective_costs, Mapping):
                        try:
                            candidate_cost_total = float(
                                effective_costs.get("total") or 0.0
                            )
                        except (TypeError, ValueError):
                            candidate_cost_total = 0.0
                        if math.isfinite(candidate_cost_total):
                            cost_total = candidate_cost_total
                    try:
                        circuit(completed_net_pnl, cost_total)
                    except Exception as exc:  # noqa: BLE001 - release must continue
                        logger.error(
                            "RISK_TRADE_CIRCUIT_FEED_FAILED symbol=%s error=%s",
                            symbol,
                            exc,
                            exc_info=exc,
                        )
                recorder = getattr(
                    getattr(self, "_strategy_manager", None),
                    "record_trade_result",
                    None,
                )
                if (
                    strategy_name
                    and callable(recorder)
                    and completed_net_pnl is not None
                ):
                    try:
                        recorder(
                            strategy_name,
                            completed_net_pnl,
                            metadata={
                                key: value
                                for key, value in outcome.items()
                                if key != "strategy_name"
                            },
                        )
                    except Exception as exc:  # noqa: BLE001 - release must continue
                        logger.error(
                            "STRATEGY_TRADE_FEEDBACK_FAILED symbol=%s strategy=%s error=%s",
                            symbol,
                            strategy_name,
                            exc,
                            exc_info=exc,
                        )

            for attr in (
                "active_trades",
                "_active_trades",
                "open_trades",
                "_open_trades",
            ):
                store = getattr(self, attr, None)
                if isinstance(store, dict):
                    store.pop(symbol, None)

            for attr in (
                "_execution_locks",
                "execution_locks",
                "_inflight_orders",
                "inflight_orders",
            ):
                store = getattr(self, attr, None)
                if isinstance(store, dict):
                    store.pop(symbol, None)
                elif isinstance(store, set):
                    store.discard(symbol)

            if getattr(self, "current_symbol", None) == symbol:
                self.current_symbol = None

            try:
                base = self._normalize_symbol(symbol)
            except Exception:
                base = symbol
            self._notify_orchestrator_exit(base)
            self._clear_order_in_flight(symbol)
            self._release_entry_guards(
                base,
                start_cooldown=True,
                reason="bracket_exit_complete",
            )

        except Exception:
            logger = getattr(self, "_logger", LOGGER)
            logger.exception("BRACKET_EXIT_CALLBACK_FAILED symbol=%s", symbol)

    # ==================== LIFECYCLE MANAGEMENT ====================


    def start(self) -> None:
        """Start processing market data events."""
        symbols: list[str] = []
        # Runner start follows readiness gates; execution is enabled by mark_ready.
        try:
            with self._lock:
                if self._running:
                    return
                self._running = True
            self._trading_paused = False
            if not isinstance(self._active_symbols, set):
                raise RuntimeError("Invalid active symbols container type")
            symbols = list(self._active_symbols)
            self._frozen_universe = set(symbols)
            self._universe_controller.update(symbols)
            self._history_gate_failed = False
            # ✅ CRITICAL FIX: Only set HISTORICAL_READY if mark_ready() has NOT already
            # promoted the state to EXECUTION_ENABLED.  The startup sequence calls
            # mark_ready() → EXECUTION_ENABLED, then calls start() seconds later.
            if not self._active_symbols:
                log_throttled(
                    self._logger,
                    "runner_start_deferred_no_active_symbols",
                    f"STRATEGY_RUNNER_START_DEFERRED reason=no_active_symbols state={self._runner_state}",
                    interval_sec=60.0,
                    level=logging.INFO,
                    extra={
                        "event": "STRATEGY_RUNNER_START_DEFERRED",
                        "reason": "no_active_symbols",
                        "state": str(self._runner_state),
                    },
                )
                if self._runner_state != RunnerState.EXECUTION_ENABLED:
                    self._runner_state = RunnerState.STARTING
                self._running = False
                return
            if self._runner_state != RunnerState.EXECUTION_ENABLED:
                self._runner_state = RunnerState.HISTORICAL_READY
            else:
                self._logger.info(
                    "STRATEGY_RUNNER_STATE_PRESERVED state=%s reason=start_after_mark_ready",
                    self._runner_state,
                    extra={
                        "event": "STRATEGY_RUNNER_STATE_PRESERVED",
                        "state": str(self._runner_state),
                        "reason": "start_after_mark_ready",
                    },
                )
            if self._order_manager and hasattr(
                self._order_manager, "get_kill_switch_status"
            ):
                try:
                    ks = self._order_manager.get_kill_switch_status()
                    self._logger.info(
                        "ORDER_KILL_SWITCH_STATE active=%s reason=%s failures=%s engaged_at=%s",
                        ks.get("active"),
                        ks.get("kill_reason"),
                        ks.get("consecutive_failures"),
                        ks.get("engaged_at"),
                    )
                except Exception as exc:  # noqa: BLE001
                    self._logger.debug("kill_switch_state_unavailable: %s", exc)
            for symbol in symbols:
                self._symbol_states.setdefault(symbol, SymbolState.DISCOVERED)
                self._data_phase.setdefault(symbol, "HYDRATION")
                self._rate_limit_backoff_until_by_symbol = {}
            # BUG W3 FIX: Do NOT wipe warmup accumulators when mark_ready() has
            # already promoted runner state to EXECUTION_ENABLED.  The call order
            # in startup_sequence is: hydrate → mark_ready() → start().  Wiping
            # these dicts unconditionally discards the VWAP / streak / bar-count
            # state computed during hydration.  The downgrade-protection in
            # _set_symbol_hydration_state() saves symbol states from regressing,
            # but _history_ready_by_symbol is wiped here explicitly and only
            # recovered on the first tick — making the debug log misleading.
            preserve_execution_state = (
                self._runner_state == RunnerState.EXECUTION_ENABLED
            )
            if not preserve_execution_state:
                self._vwap_state = {}
                self._symbol_bar_count = {}
                self._hydration_ready_streak = {}
                self._history_ready_by_symbol = {symbol: False for symbol in symbols}
            else:
                self._logger.info(
                    "STRATEGY_WARMUP_STATE_PRESERVED symbols=%d",
                    len(symbols),
                    extra={
                        "event": "STRATEGY_WARMUP_STATE_PRESERVED",
                        "symbol_count": len(symbols),
                    },
                )
            # Always reset per-session rate limits (independent of warmup state).

            # Capture the loop if called from async context (optional safety)
            try:
                self._main_loop = asyncio.get_running_loop()
            except RuntimeError:
                pass

            # self._market_data.start()
            # worker = threading.Thread(target=self._strategy_worker, daemon=True)
            # worker.start()

            if self._data_hub is not None:
                reset = getattr(self._data_hub, "reset_warmup", None)
                if callable(reset):
                    reset()

            for symbol in symbols:
                self._subscribe_symbol(symbol)

            self._logger.info("Strategy runner started with symbols: %s", symbols)

            # ✅ FIX: Launch Backfill Task (EMERGENCY FALLBACK ONLY)
            # BUG W4 FIX: _backfill_history() was scheduled immediately in runner.start(),
            # which races with core/app.py EngineWarmupTask. We only need the backfill task
            # as an emergency fallback if EngineWarmupTask fails.
            emergency_backfill_enabled = _env_bool(
                "RUNNER_ENABLE_EMERGENCY_BACKFILL",
                default=False,
            )
            if (
                self._config.fetch_history_on_startup
                and emergency_backfill_enabled
                and self._main_loop
                and not self._backfill_task_started
            ):
                self._backfill_task_started = True

                async def _deferred_backfill() -> None:
                    # Fix: delay the fallback task by 60s so app.py startup_sequence always finishes
                    await asyncio.sleep(60.0)
                    await self._backfill_history()

                self._main_loop.create_task(_deferred_backfill())
            with self._lock:
                self._runner_state = RunnerState.EXECUTION_ENABLED
                self._running = True
        except Exception as e:
            with self._lock:
                self._running = False
                self._runner_state = RunnerState.ERROR
            self._logger.error("Failure in StrategyRunner.start: %s", e)
            raise

    def stop(self) -> None:
        """Stop event processing and unsubscribe from market data."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            callbacks = dict(self._callbacks)
            self._callbacks.clear()
            self._trading_paused = True

        for symbol, callback in callbacks.items():
            if self._data_hub is not None:
                self._data_hub.unsubscribe_ticks(symbol, callback)
            else:
                self._market_data.unsubscribe(symbol, callback)

        # Application shutdown owns and awaits the shared MDM's async_stop().
        # Stopping it here strands its consumer task on the running event loop.
        self._shutdown_entry_eval_worker()
        self._logger.info("Strategy runner stopped")

    def _shutdown_entry_eval_worker(self) -> None:
        """Stop the dedicated entry-eval worker without leaking threads.

        Marks shutdown state first so _notify_entry_eval_pending stops
        accepting work, no further drain is scheduled, and no evaluation
        begins after shutdown. Args: none. Returns: none. Raises: none.
        """
        with self._eval_gate_lock:
            self._entry_eval_shutdown = True
            self._pending_entry_eval_symbols.clear()
            self._entry_eval_drain_scheduled = False
        executor = getattr(self, "_entry_eval_executor", None)
        if executor is None:
            return
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except TypeError:  # pragma: no cover - Python < 3.9 compatibility
            executor.shutdown(wait=True)
        except Exception as exc:  # noqa: BLE001 - shutdown must never raise
            self._logger.warning(
                "ENTRY_EVAL_EXECUTOR_SHUTDOWN_FAILED error_type=%s",
                type(exc).__name__,
                extra={
                    "event": "ENTRY_EVAL_EXECUTOR_SHUTDOWN_FAILED",
                    "error_type": type(exc).__name__,
                },
            )

    def pause_trading(self) -> None:
        """Temporarily prevent order placement while keeping data flowing."""
        with self._lock:
            self._trading_paused = True
            self._logger.info("Strategy runner paused")

    def resume_trading(self) -> None:
        """Resume order placement after a pause."""
        with self._lock:
            self._trading_paused = False
            self._logger.info("Strategy runner resumed")

        if self._data_hub is not None:
            reset = getattr(self._data_hub, "reset_warmup", None)
            if callable(reset):
                reset()

    # ==================== SYMBOL MANAGEMENT ====================

    def set_symbol_source(self, source: MarketDataManager | None) -> None:
        """Attach fallback market data symbol source."""
        self._logger.debug(
            "Entered StrategyRunner.set_symbol_source",
            extra={"event": "strategy_runner_set_symbol_source_enter"},
        )
        try:
            self._symbol_source = source
        except Exception as exc:
            self._logger.error(
                "Failure in StrategyRunner.set_symbol_source: %s",
                exc,
                extra={"event": "strategy_runner_set_symbol_source_error"},
                exc_info=exc,
            )

    def _mirror_authoritative_candle_engine(self, symbol: str) -> Any | None:
        """Mirror the MDM-owned CandleEngine without creating one locally."""
        normalized = self._normalize_symbol(symbol)
        cached = self._candle_engines.get(normalized)
        if cached is not None:
            return cached
        getter = getattr(self._market_data, "get_candle_engine", None)
        if not callable(getter):
            try:
                is_live_mode = self._resolve_execution_mode_snapshot().is_live_mode
            except Exception:
                is_live_mode = False
            if is_live_mode:
                raise RuntimeError(
                    "MarketDataManager CandleEngine accessor unavailable"
                )
            return None
        engine = getter(normalized)
        with self._lock:
            self._candle_engines[normalized] = engine
        return engine

    def add_symbol(self, symbol: str) -> bool:
        """Track a symbol; return false when the running universe denies admission."""
        normalized = self._normalize_symbol(symbol)
        dynamic_option_add_enabled = bool(
            _env_flag("RUNNER_ALLOW_DYNAMIC_SYMBOL_ADD", True)
        )
        is_dynamic_option_symbol = bool(
            dynamic_option_add_enabled
            and normalized.startswith("NFO:")
            and ("CE" in normalized or "PE" in normalized)
        )
        self._mirror_authoritative_candle_engine(normalized)
        with self._lock:
            if (
                self._running
                and self._frozen_universe
                and normalized not in self._frozen_universe
            ):
                if is_dynamic_option_symbol:
                    if self._dynamic_add_blocked_market_closed():
                        self._logger.info(
                            "DYNAMIC_OPTION_UNIVERSE_SKIPPED reason=market_closed symbol=%s",
                            normalized,
                            extra={
                                "event": "DYNAMIC_OPTION_UNIVERSE_SKIPPED",
                                "reason": "market_closed",
                                "symbol": normalized,
                            },
                        )
                        return False
                    self._frozen_universe.add(normalized)
                    self._logger.info(
                        "Dynamic option symbol admitted to frozen universe",
                        extra={
                            "event": "symbol_add_dynamic_option_admitted",
                            "symbol": normalized,
                        },
                    )
                else:
                    self._logger.info(
                        "Symbol add deferred until next session boundary",
                        extra={"event": "symbol_add_deferred", "symbol": normalized},
                    )
                    return False
            state = self._symbol_state.get(normalized)
            if state is None:
                state = SymbolRuntimeState(
                    symbol=normalized,
                    history_limit=self._config.max_trade_history,
                )
                self._symbol_state[normalized] = state
            else:
                state.active = True

            self._active_symbols.add(normalized)
            self._tracked_symbols.add(normalized)
            self._data_phase[normalized] = "HYDRATION"
            self._symbol_states.setdefault(normalized, SymbolState.DISCOVERED)
            self._set_symbol_hydration_state(normalized, SymbolState.HYDRATING)
            # _last_bar_ts is intentionally not seeded here. It represents only a
            # genuinely accepted closed candle; newly added symbols use explicit
            # hydration/readiness state until their first real bar is ingested.
            # Update tracked universe snapshot only when membership changes.
            self._universe_controller.update(self._active_symbols)

        running = False
        with self._lock:
            running = self._running

        try:
            self._strategy_manager.track_symbol(normalized)
        except AttributeError:
            pass

        if running:
            self._subscribe_symbol(normalized)

        cached = self._recent_history_cache.get(normalized) or []
        if cached and not self._symbol_history.get(normalized):
            valid_cached = []
            for bar in cached:
                ts = (
                    bar.get("timestamp")
                    if isinstance(bar, Mapping)
                    else getattr(bar, "timestamp", None)
                )
                if isinstance(ts, str):
                    try:
                        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    except ValueError:
                        ts = None
                if isinstance(ts, datetime) and _should_skip_live_nifty_candle(
                    normalized, ts
                ):
                    continue
                valid_cached.append(bar)
            if valid_cached:
                self._symbol_history[normalized] = list(valid_cached)
                self._restored_from_cache_symbols.add(normalized)
                self._logger.info(
                    "RUNNER_HISTORY_CACHE_RESTORED symbol=%s bars=%d",
                    normalized,
                    len(valid_cached),
                )
        self._hydrate_from_mdm_cache(normalized)

        self._logger.info("Tracking symbol %s", normalized)
        return True

    def _get_mdm_bars(self, symbol: str, limit: int) -> list[dict[str, Any]]:
        """Read canonical cached bars; broaden only underlying context windows."""
        normalized = self._normalize_symbol(symbol)
        resolved_limit = max(1, int(limit or 1))
        role = self._history_role_for_symbol(normalized)
        if role in {"spot_context", "futures_context"}:
            try:
                smc_min = max(1, int(HistoryReadinessPolicy.from_env().smc_min_bars))
            except Exception:
                smc_min = safe_positive_int_env("SMC_MIN_BARS_REQUIRED", 30, minimum=1)
            resolved_limit = max(resolved_limit, smc_min)
            if _env_bool("ORB_ENABLED", True):
                resolved_limit = max(resolved_limit, _CONTEXT_SESSION_HISTORY_BARS)

        for source in (self._market_data, self._data_hub):
            if source is None:
                continue
            for name in ("get_ohlc_bars", "get_ohlc", "get_recent_bars"):
                fn = getattr(source, name, None)
                if not callable(fn):
                    continue
                try:
                    try:
                        bars = fn(normalized, limit=resolved_limit)
                    except TypeError:
                        bars = fn(normalized)
                    if bars:
                        return [dict(row) for row in list(bars)[-resolved_limit:]]
                except Exception:
                    continue
        return []

    def _schedule_runtime_history_ensure(
        self,
        symbol: str,
        *,
        role: str,
        phase: str,
        reason: str,
        required_bars: int,
        target_bars: int | None = None,
    ) -> bool:
        """Schedule canonical target-aware runtime history hydration."""
        normalized = self._normalize_symbol(symbol)
        if not normalized:
            return False
        ensurer = getattr(self, "_runtime_history_ensurer", None)
        if not callable(ensurer):
            log_throttled(
                self._logger,
                f"canonical_history_ensurer_missing:{normalized}",
                f"CANONICAL_HISTORY_ENSURER_MISSING symbol={normalized} role={role}",
                interval_sec=60.0,
                level=logging.WARNING,
                extra={
                    "event": "CANONICAL_HISTORY_ENSURER_MISSING",
                    "symbol": normalized,
                    "role": role,
                    "phase": phase,
                    "reason": reason,
                    "required_bars": required_bars,
                },
            )
            return False
        requested_required = max(1, int(required_bars or 1))
        requested_target = max(
            requested_required,
            int(target_bars) if target_bars is not None else requested_required,
        )
        inflight = getattr(self, "_runtime_history_ensure_inflight", None)
        roles = getattr(self, "_runtime_history_ensure_roles", None)
        if not isinstance(inflight, dict):
            getattr(self._logger, "error", self._logger.warning)(
                "CANONICAL_HISTORY_ENSURE_INVALID_STATE symbol=%s state_type=%s",
                normalized,
                type(inflight).__name__,
                extra={
                    "event": "CANONICAL_HISTORY_ENSURE_INVALID_STATE",
                    "symbol": normalized,
                    "state_type": type(inflight).__name__,
                },
            )
            inflight = {}
            self._runtime_history_ensure_inflight = inflight
        if not isinstance(roles, dict):
            roles = {}
            self._runtime_history_ensure_roles = roles
        previous_target = inflight.get(normalized)
        previous_role = roles.get(normalized)
        target_upgraded = (
            previous_target is not None and requested_target > previous_target
        )
        role_upgraded = previous_role is not None and history_role_priority(
            role
        ) > history_role_priority(previous_role)
        if previous_target is not None and not target_upgraded and not role_upgraded:
            log_throttled(
                self._logger,
                f"canonical_history_ensure_inflight:{normalized}",
                f"CANONICAL_HISTORY_ENSURE_ALREADY_INFLIGHT symbol={normalized} role={role}",
                interval_sec=60.0,
                level=logging.DEBUG,
                extra={
                    "event": "CANONICAL_HISTORY_ENSURE_ALREADY_INFLIGHT",
                    "symbol": normalized,
                    "role": role,
                    "previous_role": previous_role,
                    "target_bars": requested_target,
                    "inflight_target_bars": previous_target,
                    "target_upgraded": False,
                    "role_upgraded": False,
                },
            )
            return True
        inflight[normalized] = requested_target
        roles[normalized] = role

        def restore_after_schedule_failure() -> None:
            if (
                inflight.get(normalized) != requested_target
                or roles.get(normalized) != role
            ):
                return
            if previous_target is None:
                inflight.pop(normalized, None)
                roles.pop(normalized, None)
            else:
                inflight[normalized] = previous_target
                if previous_role is None:
                    roles.pop(normalized, None)
                else:
                    roles[normalized] = previous_role

        self._hydration_attempted_symbols.add(normalized)
        self._last_hydration_reason_by_symbol[normalized] = reason
        event = (
            "CANONICAL_HISTORY_ENSURE_UPGRADED"
            if previous_target is not None
            else "CANONICAL_HISTORY_ENSURE_SCHEDULED"
        )
        self._logger.info(
            "%s symbol=%s role=%s phase=%s reason=%s required_bars=%s target_bars=%s previous_target_bars=%s previous_role=%s target_upgraded=%s role_upgraded=%s",
            event,
            normalized,
            role,
            phase,
            reason,
            requested_required,
            requested_target,
            previous_target,
            previous_role,
            target_upgraded,
            role_upgraded,
            extra={
                "event": event,
                "symbol": normalized,
                "role": role,
                "previous_role": previous_role,
                "phase": phase,
                "reason": reason,
                "required_bars": requested_required,
                "target_bars": requested_target,
                "previous_target_bars": previous_target,
                "target_upgraded": target_upgraded,
                "role_upgraded": role_upgraded,
            },
        )

        async def _run() -> None:
            try:
                result = ensurer(
                    normalized,
                    role=role,
                    phase=phase,
                    reason=reason,
                    required_bars=requested_required,
                    target_bars=requested_target,
                )
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:  # noqa: BLE001 - orchestration boundary
                self._logger.warning(
                    "CANONICAL_HISTORY_ENSURE_CALLBACK_FAILED symbol=%s role=%s reason=%s error_type=%s error=%s",
                    normalized,
                    role,
                    reason,
                    type(exc).__name__,
                    exc,
                    extra={
                        "event": "CANONICAL_HISTORY_ENSURE_CALLBACK_FAILED",
                        "symbol": normalized,
                        "role": role,
                        "reason": reason,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            finally:
                if (
                    self._runtime_history_ensure_inflight.get(normalized)
                    == requested_target
                    and self._runtime_history_ensure_roles.get(normalized) == role
                ):
                    self._runtime_history_ensure_inflight.pop(normalized, None)
                    self._runtime_history_ensure_roles.pop(normalized, None)

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                runtime_loop = getattr(self, "_main_loop", None)
                runtime_loop_attached = bool(
                    getattr(self, "_runtime_loop_attached", False)
                )
                if (
                    runtime_loop is not None
                    and not runtime_loop.is_closed()
                    and runtime_loop_attached
                ):
                    scheduled_coro = _run()
                    try:
                        runtime_loop.call_soon_threadsafe(
                            lambda coro=scheduled_coro: safe_task(coro)
                        )
                    except Exception:
                        scheduled_coro.close()
                        raise
                else:
                    # MDM hydration owns an asyncio lock bound to the runtime
                    # loop. An independent asyncio.run() thread can bind it
                    # to a different loop and corrupt subsequent requests.
                    # The next context tick/startup check retries when attached.
                    restore_after_schedule_failure()
                    self._logger.info(
                        "CANONICAL_HISTORY_ENSURE_DEFERRED symbol=%s role=%s reason=no_runtime_loop",
                        normalized,
                        role,
                        extra={
                            "event": "CANONICAL_HISTORY_ENSURE_DEFERRED",
                            "symbol": normalized,
                            "role": role,
                            "reason": "no_runtime_loop",
                        },
                    )
                    return False
            else:
                scheduled_coro = _run()
                try:
                    loop.create_task(scheduled_coro)
                except Exception:
                    scheduled_coro.close()
                    raise
        except Exception as exc:  # noqa: BLE001 - scheduling boundary
            restore_after_schedule_failure()
            self._logger.warning(
                "CANONICAL_HISTORY_ENSURE_SCHEDULE_FAILED symbol=%s error_type=%s error=%s",
                normalized,
                type(exc).__name__,
                exc,
                extra={
                    "event": "CANONICAL_HISTORY_ENSURE_SCHEDULE_FAILED",
                    "symbol": normalized,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            return False
        return True

    def _request_mdm_hydration(
        self, symbol: str, min_bars: int, *, reason: str = "runner_missing_bars"
    ) -> None:
        """Thin compatibility alias -> canonical runtime ensurer. Args: symbol,
        min_bars, reason. Returns: None. Raises: none. Does NOT call DataHub or
        MDM request_hydration; routes through the injected canonical callback so
        role/phase policy, market-closed suppression and caps all apply.
        """
        self._schedule_runtime_history_ensure(
            symbol,
            role=self._history_role_for_symbol(symbol),
            phase="runner_short_history",
            reason=reason,
            required_bars=int(min_bars),
            target_bars=int(min_bars),
        )

    def _history_role_for_symbol(self, symbol: str) -> str:
        """Args: symbol. Returns: canonical history role using Runner-local state
        only (no app import). Selected CE/PE -> selected_option; spot -> spot
        context; future -> futures_context; else option_context. Raises: none.
        """
        return resolve_symbol_history_role(
            symbol=normalize_symbol(str(symbol or "")),
            selected_ce=normalize_symbol(
                str(getattr(self, "_active_selected_ce", "") or "")
            ),
            selected_pe=normalize_symbol(
                str(getattr(self, "_active_selected_pe", "") or "")
            ),
            spot_symbol=getattr(self, "_spot_symbol", None),
            futures_symbol=getattr(self, "_active_futures_symbol", None),
        )

    def _hydrate_from_mdm_cache(self, symbol: str) -> int:
        """Thin compatibility delegate to the canonical Runner sync path.

        Args: symbol. Returns: net indicator bars gained. Raises: none.
        All MDM-bar retrieval, Runner/Indicator reseed, and hydration-state
        transitions are owned by sync_history_from_mdm; this no longer ingests
        rows or mutates state itself.
        """
        required = self._required_bars_for_symbol(symbol)
        before = self._history_count_for_symbol(symbol)
        try:
            result = self.sync_history_from_mdm(
                symbol,
                required_bars=required,
                reason="runner_mdm_cache_hydration",
                role=self._history_role_for_symbol(symbol),
                request_if_short=True,
            )
            after = int(getattr(result, "indicator_bars", 0) or 0)
        except Exception:
            after = before
        return max(0, after - before)

    def _emit_history_hydration_trace(
        self,
        symbol: str,
        *,
        source: str,
        fetched_bars: int,
        ingested_bars: int,
        indicator_before: int | None = None,
    ) -> None:
        """Emit concise hydration trace with no-op/rejection reason. Args: symbol/source/counts. Returns: None. Raises: None."""
        indicator_count = self._history_count_for_symbol(symbol)
        before = int(
            indicator_before
            if indicator_before is not None
            else max(0, indicator_count - int(ingested_bars))
        )
        new_ingested_bars = max(0, int(indicator_count) - before)
        duplicate_bars = (
            max(0, int(fetched_bars) - new_ingested_bars)
            if int(fetched_bars) > 0
            else 0
        )
        if int(fetched_bars) <= 0:
            rejection_reason = "provider_empty"
        elif (
            new_ingested_bars == 0
            and int(indicator_count) >= before
            and int(indicator_count) > 0
        ):
            rejection_reason = "duplicate_noop"
        elif int(indicator_count) == 0:
            rejection_reason = "validation_rejected"
        else:
            rejection_reason = "none"
        self._logger.info(
            "HISTORY_HYDRATION_TRACE symbol=%s source=%s fetched_bars=%d new_ingested_bars=%d duplicate_bars=%d final_indicator_history_count=%d rejection_reason=%s",
            symbol,
            source,
            int(fetched_bars),
            new_ingested_bars,
            duplicate_bars,
            int(indicator_count),
            rejection_reason,
            extra={
                "event": "HISTORY_HYDRATION_TRACE",
                "symbol": symbol,
                "source": source,
                "fetched_bars": int(fetched_bars),
                "ingested_bars": int(ingested_bars),
                "new_ingested_bars": new_ingested_bars,
                "duplicate_bars": duplicate_bars,
                "indicator_history_count": int(indicator_count),
                "final_indicator_history_count": int(indicator_count),
                "rejection_reason": rejection_reason,
            },
        )

    @staticmethod
    def _history_row_timestamp(row: Any) -> datetime | None:
        """Return a comparable UTC timestamp for a cached history row."""
        value = None
        if isinstance(row, Mapping):
            value = (
                row.get("timestamp")
                or row.get("start")
                or row.get("date")
                or row.get("time")
            )
        else:
            value = getattr(row, "start", None) or getattr(row, "timestamp", None)
        if value is None:
            return None
        try:
            if isinstance(value, datetime):
                ts = value
            elif isinstance(value, (int, float)):
                raw = float(value)
                ts = datetime.fromtimestamp(
                    raw / 1000.0 if raw > 1e12 else raw, tz=timezone.utc
                )
            elif isinstance(value, str):
                ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
            else:
                return None
        except (TypeError, ValueError, OSError, OverflowError):
            return None
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc).replace(microsecond=0)

    def _runner_history_last_timestamp(self, symbol: str) -> datetime | None:
        rows = getattr(self, "_symbol_history", {}).get(symbol, []) or []
        return self._history_row_timestamp(rows[-1]) if rows else None

    def _indicator_history_last_timestamp(self, symbol: str) -> datetime | None:
        engine = getattr(self, "_indicator_engine", None)
        getter = getattr(engine, "get_history", None)
        if not callable(getter):
            return None
        try:
            rows = getter(symbol, count=1, field="bars")
        except Exception:
            return None
        return self._history_row_timestamp(rows[-1]) if rows else None

    def _backfill_history_tail(
        self,
        symbol: str,
        rows: Iterable[Mapping[str, Any]],
        *,
        after: datetime,
        source: str,
    ) -> int:
        """Append a small canonical tail without evaluating entry strategies."""
        normalized_symbol = self._normalize_symbol(symbol)
        candidates: list[tuple[datetime, dict[str, Any]]] = []
        for raw_row in rows:
            row = normalize_history_row(normalized_symbol, dict(raw_row), source=source)
            if row is None:
                continue
            row_ts = self._history_row_timestamp(row)
            if row_ts is None or row_ts <= after:
                continue
            candidates.append((row_ts, row))
        candidates.sort(key=lambda item: item[0])
        for row_ts, row in candidates:
            bar = OneMinuteBar(
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=max(int(float(row.get("volume", 0) or 0)), 0),
                start=row_ts,
                end=row_ts + timedelta(minutes=1),
                synthetic=False,
            )
            self._ingest_bar(normalized_symbol, bar, is_backfill=True)
        return len(candidates)

    def sync_history_from_mdm(
        self,
        symbol: str,
        *,
        required_bars: int,
        reason: str,
        role: str | None = None,
        request_if_short: bool = True,
    ) -> HistorySyncResult:
        """Canonical Runner transition: MDM bars -> runner history -> IndicatorEngine."""
        normalized = self._normalize_symbol(symbol)
        target = max(1, int(required_bars or 1))
        if not normalized:
            return HistorySyncResult(
                "", role, reason, target, 0, 0, 0, False, "symbol_empty"
            )
        failure_reason: str | None = None
        try:
            indicator_before = self._history_count_for_symbol(normalized)
        except (AttributeError, TypeError, ValueError) as exc:
            indicator_before = 0
            failure_reason = f"indicator_count_failed:{type(exc).__name__}"
        # Runner/Indicator are derived projections of CandleEngine-owned MDM history.
        # Do not truncate a warm canonical cache to the execution-readiness minimum:
        # deeper cached bars are required by derived indicators such as ADX (28 bars)
        # even when the selected-option readiness minimum is lower.  This is a
        # cache-only read; it never triggers broker history from the tick path.
        read_limit = max(target, indicator_before)
        for provider in (
            getattr(self, "_market_data", None),
            getattr(self, "_data_hub", None),
        ):
            capacity_for = getattr(provider, "history_capacity_for", None)
            if not callable(capacity_for):
                continue
            try:
                canonical_capacity = int(capacity_for(normalized))
            except (AttributeError, TypeError, ValueError):
                continue
            except Exception:
                continue
            if canonical_capacity > 0:
                read_limit = max(read_limit, canonical_capacity)
                break
        try:
            rows = self._get_mdm_bars(normalized, read_limit)
        except (AttributeError, TypeError, ValueError) as exc:
            rows = []
            failure_reason = f"mdm_history_read_failed:{type(exc).__name__}"
        source_count = len(rows)
        required_count = target
        runner_rows = getattr(self, "_symbol_history", {}).get(normalized, []) or []
        runner_before = len(runner_rows)
        # The canonical MDM/Indicator histories have one row per minute.
        # A historical refresh may race a live runner candle and append the
        # same completed minute twice. Detect recent contamination even when
        # readiness counts and latest timestamps otherwise look sufficient.
        recent_minutes = [
            stamp
            for row in runner_rows[-12:]
            if (stamp := self._history_row_timestamp(row)) is not None
        ]
        runner_tail_duplicated = len(recent_minutes) != len(set(recent_minutes))
        # Counts and last-minute timestamps cannot establish content parity:
        # an independently built runner/indicator bar can retain old volume
        # after the canonical CandleEngine has finalized or reconciled it.
        # Compare a bounded completed tail; never read forming candles.
        def _tail_ohlcv(history_rows: Sequence[Any]) -> dict[datetime, tuple[float, ...]]:
            tail: dict[datetime, tuple[float, ...]] = {}
            for row in history_rows[-5:]:
                stamp = self._history_row_timestamp(row)
                if stamp is None:
                    continue
                values = (
                    [row.get(field) for field in ("open", "high", "low", "close", "volume")]
                    if isinstance(row, Mapping)
                    else [getattr(row, field, None) for field in ("open", "high", "low", "close", "volume")]
                )
                try:
                    numbers = tuple(float(value) for value in values)
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(value) for value in numbers):
                    tail[stamp] = numbers
            return tail

        canonical_tail = _tail_ohlcv(rows)
        runner_tail = _tail_ohlcv(runner_rows)
        try:
            indicator_tail = _tail_ohlcv(
                list(self._indicator_engine.get_history(normalized, count=5, field="bars") or [])
            )
        except Exception:
            indicator_tail = {}

        def _first_drift(
            other: Mapping[datetime, tuple[float, ...]]
        ) -> tuple[datetime, str, float, float] | None:
            for minute, values in canonical_tail.items():
                observed = other.get(minute)
                if observed is None:
                    continue
                for field, expected, actual in zip(
                    ("open", "high", "low", "close", "volume"), values, observed
                ):
                    if not math.isclose(expected, actual, rel_tol=0.0, abs_tol=0.000001):
                        return minute, field, expected, actual
            return None

        drift = _first_drift(runner_tail)
        projection = "runner"
        if drift is None:
            drift = _first_drift(indicator_tail)
            projection = "indicator"
        content_diverged = drift is not None
        if drift is not None:
            minute, field, expected, actual = drift
            self._logger.warning(
                "RUNNER_CANONICAL_OHLCV_DIVERGENCE symbol=%s role=%s "
                "action=reseed projection=%s field=%s minute=%s "
                "canonical=%s observed=%s",
                normalized, role, projection, field, minute, expected, actual,
            )
        indicator_count = indicator_before
        source_ready = source_count >= required_count
        indicator_ready = indicator_count >= required_count
        runner_ready = runner_before >= required_count
        mdm_last_ts = self._history_row_timestamp(rows[-1]) if rows else None
        runner_last_ts = self._runner_history_last_timestamp(normalized)
        indicator_last_ts = self._indicator_history_last_timestamp(normalized)
        runner_current = (
            runner_ready
            and runner_last_ts is not None
            and mdm_last_ts is not None
            and runner_last_ts >= mdm_last_ts
        )
        indicator_current = (
            indicator_ready
            and indicator_last_ts is not None
            and mdm_last_ts is not None
            and indicator_last_ts >= mdm_last_ts
        )
        runner_depth_target = min(source_count, _runner_history_cap())
        runner_depth_short = runner_before < runner_depth_target
        indicator_depth_short = source_count > indicator_count
        incremental_rows: list[dict[str, Any]] = []
        if (
            rows
            and runner_ready
            and indicator_ready
            and runner_last_ts is not None
            and indicator_last_ts == runner_last_ts
            and mdm_last_ts is not None
            and runner_last_ts < mdm_last_ts
        ):
            for row in rows:
                row_ts = self._history_row_timestamp(row)
                if row_ts is not None and row_ts > runner_last_ts:
                    incremental_rows.append(row)
        incremental_limit = safe_positive_int_env(
            "RUNNER_HISTORY_INCREMENTAL_BACKFILL_MAX_BARS", 5, minimum=1
        )
        can_incremental = bool(
            incremental_rows
            and not content_diverged
            and len(incremental_rows) <= incremental_limit
            and indicator_count + len(incremental_rows) >= source_count
        )
        needs_seed = bool(
            rows
            and not can_incremental
            and (
                runner_depth_short
                or indicator_depth_short
                or not indicator_current
                or not runner_current
                or runner_tail_duplicated
                or content_diverged
            )
        )
        if can_incremental:
            try:
                appended = self._backfill_history_tail(
                    normalized, incremental_rows, after=runner_last_ts, source=reason
                )
                if appended != len(incremental_rows):
                    raise RuntimeError("incomplete_incremental_backfill")
                self._logger.info(
                    "RUNNER_HISTORY_INCREMENTAL_BACKFILL symbol=%s bars=%d source=%s",
                    normalized,
                    appended,
                    reason,
                    extra={
                        "event": "RUNNER_HISTORY_INCREMENTAL_BACKFILL",
                        "symbol": normalized,
                        "bars": appended,
                        "source": reason,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - fall back to canonical reseed
                needs_seed = True
                self._logger.warning(
                    "RUNNER_HISTORY_INCREMENTAL_BACKFILL_FAILED symbol=%s source=%s error_type=%s error=%s",
                    normalized,
                    reason,
                    type(exc).__name__,
                    exc,
                    extra={
                        "event": "RUNNER_HISTORY_INCREMENTAL_BACKFILL_FAILED",
                        "symbol": normalized,
                        "source": reason,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
        if needs_seed:
            if runner_tail_duplicated:
                self._logger.warning(
                    "RUNNER_HISTORY_DUPLICATE_REPAIR symbol=%s source=%s",
                    normalized,
                    reason,
                    extra={
                        "event": "RUNNER_HISTORY_DUPLICATE_REPAIR",
                        "symbol": normalized,
                        "source": reason,
                    },
                )
            try:
                self.reseed_history_from_bars(
                    normalized, rows, source=reason, min_bars=required_count
                )
            except (
                Exception
            ) as exc:  # noqa: BLE001 - sync boundary returns structured failure
                failure_reason = f"runner_reseed_failed:{type(exc).__name__}"
                self._logger.warning(
                    "RUNNER_HISTORY_SYNC_FAILED symbol=%s role=%s reason=%s exception_type=%s exception_message=%s",
                    normalized,
                    role,
                    reason,
                    type(exc).__name__,
                    str(exc),
                    extra={
                        "event": "RUNNER_HISTORY_SYNC_FAILED",
                        "symbol": normalized,
                        "role": role,
                        "reason": reason,
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                        "failure_reason": failure_reason,
                    },
                )
        if not source_ready and failure_reason is None:
            failure_reason = "source_history_short"
        runner_after = len(
            getattr(self, "_symbol_history", {}).get(normalized, []) or []
        )
        try:
            indicator_after = self._history_count_for_symbol(normalized)
        except (AttributeError, TypeError, ValueError) as exc:
            indicator_after = 0
            failure_reason = (
                failure_reason or f"indicator_count_failed:{type(exc).__name__}"
            )
        success = (
            failure_reason is None
            and source_count >= target
            and runner_after >= target
            and indicator_after >= target
        )
        # Spec §6: this canonical sync owns the hydration-state transition that
        # used to live in _hydrate_from_mdm_cache.
        try:
            self._set_symbol_hydration_state(
                normalized, SymbolState.READY if success else SymbolState.HYDRATING
            )
        except Exception:  # noqa: BLE001 - state map is best-effort diagnostic
            pass
        # This fires on every rearm-loop sync. In steady state (success, unchanged
        # bar counts) it is pure repetition that floods the log/dashboard on the
        # memory-tight host. Throttle the healthy/steady case per symbol+state
        # (60s); failures and state changes still log immediately. Same pattern as
        # LIVE_TRADING_READINESS_SNAPSHOT / LIVE_UNIVERSE_BOOTSTRAP_STATUS.
        _sync_key = f"hist_sync:{normalized}:{role}:{success}:{reason}:{source_count}:{runner_after}:{indicator_after}"
        _sync_interval = float(
            os.getenv("RUNNER_HISTORY_SYNC_LOG_INTERVAL_SECONDS", "60") or "60"
        )
        if (not success) or self._should_log_throttled(_sync_key, _sync_interval):
            self._logger.info(
                "RUNNER_HISTORY_SYNC_RESULT symbol=%s role=%s reason=%s required_bars=%s mdm_after=%s runner_after=%s indicator_after=%s success=%s failure_reason=%s",
                normalized,
                role,
                reason,
                target,
                source_count,
                runner_after,
                indicator_after,
                success,
                failure_reason,
                extra={
                    "event": "RUNNER_HISTORY_SYNC_RESULT",
                    "symbol": normalized,
                    "role": role,
                    "reason": reason,
                    "required_bars": target,
                    "mdm_after": source_count,
                    "runner_after": runner_after,
                    "indicator_after": indicator_after,
                    "success": success,
                    "failure_reason": failure_reason,
                },
            )
        if not success and request_if_short:
            self._schedule_runtime_history_ensure(
                normalized,
                role=role or self._history_role_for_symbol(normalized),
                phase="runner_sync",
                reason=reason,
                required_bars=target,
                target_bars=target,
            )
        return HistorySyncResult(
            normalized,
            role,
            reason,
            target,
            source_count,
            runner_after,
            indicator_after,
            success,
            failure_reason,
        )

    def _sync_history_from_mdm_cache(
        self,
        symbol: str,
        *,
        required_bars: int | None = None,
        source: str = "mdm_cache_sync",
        request_if_short: bool = True,
    ) -> int:
        """Compatibility wrapper around canonical Runner history sync."""
        normalized = self._normalize_symbol(symbol)
        target = (
            max(
                1, int(required_bars or self._required_bars_for_symbol(normalized) or 1)
            )
            if normalized
            else 1
        )
        role = (
            self._symbol_role_for_runner(symbol)
            if hasattr(self, "_symbol_role_for_runner")
            else None
        )
        if str(source or "").endswith("option_cache_sync"):
            role = "option_context_cache_sync"
        result = self.sync_history_from_mdm(
            symbol,
            required_bars=target,
            reason=source,
            role=role,
            request_if_short=request_if_short,
        )
        return result.indicator_bars

    def _active_context_symbols_for_history(self) -> list[str]:
        """Return canonical spot/futures context symbols. Args: none. Returns: symbols."""
        symbols = ["NSE:NIFTY"]
        futures_symbol = normalize_symbol(
            str(getattr(self, "_active_futures_symbol", "") or "")
        )
        if not futures_symbol:
            futures_symbol = next(
                (
                    sym
                    for sym in getattr(self, "_active_symbols", set())
                    if self._symbol_role_for_runner(sym) == "futures_context"
                    and not self._is_context_symbol_suspended(sym)
                ),
                "",
            )
        if futures_symbol:
            symbols.append(futures_symbol)
        return symbols

    def _sync_context_history_if_cold(
        self, *, source: str = "context_history_sync"
    ) -> None:
        """Keep spot/futures derived histories aligned with CandleEngine via MDM."""
        try:
            smc_min = max(1, int(HistoryReadinessPolicy.from_env().smc_min_bars))
        except Exception:
            smc_min = safe_positive_int_env("SMC_MIN_BARS_REQUIRED", 30, minimum=1)
        minimum = max(1, int(self._context_required_bars or 1), smc_min)
        target = minimum
        if _env_bool("ORB_ENABLED", True):
            target = max(target, _CONTEXT_SESSION_HISTORY_BARS)

        request_state = getattr(self, "_context_structural_request_at", None)
        if not isinstance(request_state, dict):
            request_state = {}
            self._context_structural_request_at = request_state

        for ctx_symbol in self._active_context_symbols_for_history():
            normalized = self._normalize_symbol(ctx_symbol)
            role = self._history_role_for_symbol(normalized)
            if role not in {"spot_context", "futures_context"}:
                continue
            try:
                mdm_rows = self._get_mdm_bars(normalized, target)
                source_count = len(mdm_rows)
                indicator_count = self._history_count_for_symbol(normalized)
                runner_count = len(
                    getattr(self, "_symbol_history", {}).get(normalized, []) or []
                )
                mdm_last = (
                    self._history_row_timestamp(mdm_rows[-1]) if mdm_rows else None
                )
                runner_last = self._runner_history_last_timestamp(normalized)
                indicator_last = self._indicator_history_last_timestamp(normalized)
                stale_projection = bool(
                    mdm_last is not None
                    and (
                        runner_last is None
                        or indicator_last is None
                        or runner_last < mdm_last
                        or indicator_last < mdm_last
                    )
                )
                # A REST overlap can amend an already-finalized futures minute
                # without changing history length or its latest timestamp.
                # The CandleEngine correction revision exposes that event without
                # re-comparing all 400 bars on every live tick.
                revision_seen = getattr(self, "_context_correction_revision_seen", None)
                if not isinstance(revision_seen, dict):
                    revision_seen = {}
                    self._context_correction_revision_seen = revision_seen
                engine = getattr(self, "_candle_engines", {}).get(normalized)
                revision_getter = getattr(engine, "get_history_correction_revision", None)
                correction_revision = (
                    int(revision_getter()) if callable(revision_getter) else None
                )
                correction_changed = bool(
                    correction_revision is not None
                    and correction_revision != revision_seen.get(normalized, 0)
                )
                runner_depth_target = min(source_count, _runner_history_cap())
                needs_sync = bool(
                    correction_changed
                    or indicator_count < minimum
                    or runner_count < minimum
                    or source_count > indicator_count
                    or runner_count < runner_depth_target
                    or stale_projection
                )
                after = indicator_count
                if correction_changed:
                    result = self.sync_history_from_mdm(
                        normalized,
                        required_bars=minimum,
                        reason=source,
                        role=role,
                        request_if_short=source_count < minimum,
                    )
                    after = result.indicator_bars
                    if result.success:
                        revision_seen[normalized] = correction_revision
                elif needs_sync:
                    after = self._sync_history_from_mdm_cache(
                        normalized,
                        required_bars=minimum,
                        source=source,
                        request_if_short=source_count < minimum,
                    )
                    if correction_revision is not None and after >= minimum:
                        revision_seen[normalized] = correction_revision
                elif correction_revision is not None:
                    revision_seen[normalized] = correction_revision

                if source_count < target:
                    now = time.monotonic()
                    last_request = float(request_state.get(normalized, 0.0) or 0.0)
                    # The 400-bar ORB target is optional structural context,
                    # not a reason to fetch historical REST every 30 seconds
                    # once the minimum strategy context is already ready.
                    interval = (
                        600.0
                        if source_count >= minimum
                        else _CONTEXT_TARGET_REQUEST_INTERVAL_SECONDS
                    )
                    # The first structural attempt must be immediate, even
                    # on a freshly booted host where monotonic() < 600 s.
                    # Backoff applies only after an actual scheduled request.
                    if normalized not in request_state or now - last_request >= interval:
                        if self._schedule_runtime_history_ensure(
                            normalized,
                            role=role,
                            phase="runner_sync",
                            reason=source,
                            required_bars=minimum,
                            target_bars=target,
                        ):
                            request_state[normalized] = now

                cold_passes = getattr(self, "_context_cold_passes", None)
                if cold_passes is None:
                    cold_passes = {}
                    self._context_cold_passes = cold_passes
                if after < minimum:
                    cold_passes[normalized] = cold_passes.get(normalized, 0) + 1
                    grace = safe_positive_int_env(
                        "CONTEXT_HISTORY_COLD_GRACE_PASSES", 3, minimum=1
                    )
                    inflight = getattr(self, "_runtime_history_ensure_inflight", {})
                    ensure_inflight = bool(
                        isinstance(inflight, dict) and normalized in inflight
                    )
                    if cold_passes[normalized] <= grace or ensure_inflight:
                        log_throttled(
                            self._logger,
                            f"context_history_pending:{normalized}",
                            "CONTEXT_HISTORY_HYDRATION_PENDING symbol=%s source=%s have=%d need=%d pass=%d",
                            normalized,
                            source,
                            after,
                            minimum,
                            cold_passes[normalized],
                            interval_sec=10.0,
                            extra={
                                "event": "CONTEXT_HISTORY_HYDRATION_PENDING",
                                "symbol": normalized,
                                "source": source,
                                "indicator_history_count": after,
                                "required_bars": minimum,
                                "cold_pass": cold_passes[normalized],
                                "history_ensure_inflight": ensure_inflight,
                            },
                        )
                    else:
                        self._logger.warning(
                            "CONTEXT_HISTORY_HYDRATION_FAILED symbol=%s source=%s error=%s",
                            normalized,
                            source,
                            "insufficient_canonical_bars",
                            extra={
                                "event": "CONTEXT_HISTORY_HYDRATION_FAILED",
                                "symbol": normalized,
                                "source": source,
                                "error": "insufficient_canonical_bars",
                                "indicator_history_count": after,
                                "required_bars": minimum,
                                "cold_pass": cold_passes[normalized],
                            },
                        )
                else:
                    cold_passes.pop(normalized, None)
            except Exception as exc:  # noqa: BLE001 - fail closed with diagnostics
                self._logger.warning(
                    "CONTEXT_HISTORY_HYDRATION_FAILED symbol=%s source=%s error=%s",
                    normalized,
                    source,
                    exc,
                    extra={
                        "event": "CONTEXT_HISTORY_HYDRATION_FAILED",
                        "symbol": normalized,
                        "source": source,
                        "error": str(exc),
                    },
                )

    def _prewarm_active_option_history(
        self, *, trace_id: str | None = None, source: str = "active_basket_commit"
    ) -> None:
        """Proactively prewarm selected and active-basket option history."""
        symbols: list[str] = []
        for raw in (
            getattr(self, "_active_selected_ce", None),
            getattr(self, "_active_selected_pe", None),
        ):
            if raw:
                symbols.append(normalize_symbol(str(raw)))
        for raw in sorted(getattr(self, "_active_option_symbols", set()) or set()):
            normalized = normalize_symbol(str(raw))
            if normalized and normalized not in symbols:
                symbols.append(normalized)
        required = max(
            self._option_required_bars,
            safe_positive_int_env("OPTION_EXECUTION_MIN_BARS", 5, minimum=1),
        )
        for option_symbol in symbols:
            # Sync to the symbol's true readiness requirement, not just the
            # execution minimum. With a 5-bar target the cache sync fetched 5
            # bars from an MDM holding 50+, leaving dynamically added strikes
            # permanently below the 30/50-bar readiness threshold (the rearm
            # loop retried forever without ever closing the gap).
            symbol_required = max(
                required, int(self._required_bars_for_symbol(option_symbol) or 0)
            )
            if self._option_context_history_ready(
                option_symbol, required_bars=symbol_required
            ):
                continue
            before = self._sync_history_from_mdm_cache(
                option_symbol,
                required_bars=symbol_required,
                source=f"{source}_option_cache_sync",
                request_if_short=False,
            )
            if before < symbol_required:
                self._request_selected_option_history_prewarm(
                    option_symbol,
                    bars_before=before,
                    required_bars=symbol_required,
                    trace_id=trace_id,
                )

    def _option_context_history_ready(self, symbol: str, *, required_bars: int) -> bool:
        """Return whether Runner and Indicator histories both meet the target."""
        runner_history = getattr(self, "_symbol_history", {}) or {}
        runner_bars = len(runner_history.get(symbol, []) or [])
        indicator_bars = self._history_count_for_symbol(symbol)
        return min(runner_bars, indicator_bars) >= int(required_bars)

    def _should_log_throttled(self, key: str, interval_s: float = 30.0) -> bool:
        """Decide whether a throttled log should emit. Args: key/interval_s. Returns: bool. Raises: None."""
        state = getattr(self, "_log_throttle_state", None)
        if state is None:
            state = {}
            self._log_throttle_state = state
        now = time.monotonic()
        last = float(state.get(key, 0.0))
        if now - last >= max(0.0, float(interval_s)):
            state[key] = now
            return True
        return False

    def _symbol_has_valid_data(self, symbol: str) -> bool:
        """Validate symbol candle data integrity from the indicator engine."""
        try:
            history = self._symbol_history.get(symbol, [])
            required = self._required_bars_for_symbol(symbol)
            if len(history) < required:
                if self._indicator_engine and self._indicator_engine.has_min_bars(
                    symbol, required
                ):
                    return True
                return False

            bar_rows = [
                (bar.__dict__ if hasattr(bar, "__dict__") else bar.as_mapping())
                for bar in history
            ]
            frame = pd.DataFrame(bar_rows)
            required_columns = {"open", "high", "low", "close", "volume"}
            if not required_columns.issubset(frame.columns):
                return False
            if len(frame) < required:
                return False
            if frame[list(required_columns)].isna().any().any():
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._symbol_has_valid_data: %s",
                exc,
                extra={"event": "symbol_data_validation_error", "symbol": symbol},
                exc_info=exc,
            )
            return False

    def _seed_pipeline_store(self, symbol: str) -> None:
        """Seed pipeline CandleStore from IndicatorEngine PriceHistory.

        CandleStore.seed() is a no-op if already populated (STEP 6 guard).
        Called inside self._lock — PriceHistory getters hold their own internal lock.
        """
        try:
            if self._indicator_engine is None:
                return
            ph = self._indicator_engine._histories.get(symbol)
            if ph is None or len(ph) == 0:
                return
            opens = ph.get_opens()
            highs = ph.get_highs()
            lows = ph.get_lows()
            closes = ph.get_closes()
            volumes = ph.get_volumes()
            timestamps = ph.get_timestamps()
            if not closes:
                return
            bars: list[dict[str, Any]] = []
            for i, ts in enumerate(timestamps):
                bars.append(
                    {
                        "timestamp": ts,
                        "open": opens[i] if i < len(opens) else closes[i],
                        "high": highs[i] if i < len(highs) else closes[i],
                        "low": lows[i] if i < len(lows) else closes[i],
                        "close": closes[i],
                        "volume": volumes[i] if i < len(volumes) else 0.0,
                    }
                )
            self._pipeline.store.seed(symbol, bars)
        except Exception as exc:
            self._logger.warning(
                "Failed to seed pipeline store for %s: %s",
                symbol,
                exc,
                extra={"event": "pipeline_store_seed_failed", "symbol": symbol},
            )

    def _seed_candle_engine_from_history(self, symbol: str) -> None:
        """Seed legacy CandleEngine.df from IndicatorEngine PriceHistory.

        Ensures ensure_valid_data() passes on first tick without broker API calls.
        Called inside self._lock.
        """
        try:
            if self._indicator_engine is None:
                return
            ph = self._indicator_engine._histories.get(symbol)
            if ph is None or len(ph) == 0:
                return
            opens = ph.get_opens()
            highs = ph.get_highs()
            lows = ph.get_lows()
            closes = ph.get_closes()
            volumes = ph.get_volumes()
            timestamps = ph.get_timestamps()
            if not closes:
                return
            rows = []
            for i, ts in enumerate(timestamps):
                rows.append(
                    {
                        "timestamp": (
                            pd.Timestamp(ts, tz="UTC")
                            if ts.tzinfo is None
                            else pd.Timestamp(ts)
                        ),
                        "open": float(opens[i]) if i < len(opens) else float(closes[i]),
                        "high": float(highs[i]) if i < len(highs) else float(closes[i]),
                        "low": float(lows[i]) if i < len(lows) else float(closes[i]),
                        "close": float(closes[i]),
                        "volume": float(volumes[i]) if i < len(volumes) else 0.0,
                    }
                )
            ingest = getattr(self._market_data, "ingest_historical_ohlc", None)
            if not callable(ingest):
                if self._resolve_execution_mode_snapshot().is_live_mode:
                    raise RuntimeError("MarketDataManager history import unavailable")
                return
            accepted = ingest(symbol, rows)
            engine = self._mirror_authoritative_candle_engine(symbol)
            self._logger.debug(
                "candle_engine_seeded",
                extra={
                    "event": "candle_engine_seeded",
                    "symbol": symbol,
                    "bars": (
                        len(engine.get_completed_bars()) if engine is not None else 0
                    ),
                    "accepted_rows": accepted,
                },
            )
        except Exception as exc:
            self._logger.warning(
                "Failed to seed CandleEngine for %s: %s",
                symbol,
                exc,
                extra={"event": "candle_engine_seed_failed", "symbol": symbol},
            )

    def quarantine_symbol(self, symbol: str, reason: str, **context: Any) -> None:
        """Move symbol to quarantine set while keeping runner online. Args: symbol, reason. Returns: None. Raises: None."""
        try:
            normalized = enforce_canonical(normalize_symbol(symbol))
            with self._lock:
                self._quarantined_symbols.add(normalized)
                self._set_symbol_hydration_state(
                    normalized, SymbolState.DEGRADED, allow_downgrade=True
                )
            self._logger.critical(
                "symbol_quarantined",
                extra={
                    "event": "symbol_quarantined",
                    "symbol": normalized,
                    "reason": reason,
                    **context,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner.quarantine_symbol: %s",
                exc,
                extra={
                    "event": "quarantine_symbol_error",
                    "symbol": symbol,
                    "reason": reason,
                },
                exc_info=exc,
            )

    def remove_symbol(self, symbol: str) -> None:
        """Stop tracking a symbol."""
        normalized = self._normalize_symbol(symbol)
        removed_from_watchdog = False
        pending_backfill_cancelled = False
        with self._lock:
            state = self._symbol_state.get(normalized)
            if state is None:
                return

            state.active = False
            history = list(self._symbol_history.get(normalized) or [])
            if history:
                keep = max(self._context_required_bars, self._option_required_bars)
                self._recent_history_cache[normalized] = history[-keep:]
                self._logger.info(
                    "RUNNER_HISTORY_CACHE_PRESERVED symbol=%s bars=%d",
                    normalized,
                    len(self._recent_history_cache[normalized]),
                )
            self._active_symbols.discard(normalized)
            self._tracked_symbols.discard(normalized)
            self._live_symbols.discard(normalized)
            self._frozen_universe.discard(normalized)
            self._symbol_states.pop(normalized, None)
            self._symbol_bar_count.pop(normalized, None)
            self._hydration_ready_streak.pop(normalized, None)
            self._vwap_state.pop(normalized, None)
            self._last_tick_time_by_symbol.pop(normalized, None)
            self._last_ws_stale_log_ts_by_symbol.pop(normalized, None)
            self._last_same_bar_eval_ts_by_symbol.pop(normalized, None)
            self._last_strategy_versions.pop(normalized, None)
            self._candle_versions.pop(normalized, None)
            self._live_bar_seen.discard(normalized)
            self._warmup_complete_logged.discard(normalized)
            self._symbol_last_signal_ts.pop(normalized, None)
            self._first_tick_logged_symbols.discard(normalized)
            self._first_live_bar_logged_symbols.discard(normalized)
            removed_from_watchdog = True
            pending_backfill_cancelled = True
            # Dynamic diffing avoids legacy frozen-universe drift conflicts.
            self._universe_controller.update(self._active_symbols)
            callback = self._callbacks.pop(normalized, None)

        try:
            self._strategy_manager.untrack_symbol(normalized)
        except AttributeError:
            pass

        if callback is not None:
            if self._data_hub is not None:
                self._data_hub.unsubscribe_ticks(normalized, callback)
            else:
                self._market_data.unsubscribe(normalized, callback)

        builder = self._bar_builders.pop(normalized, None)
        if builder is not None:
            completed = builder.flush()
            if completed is not None:
                self._ingest_bar(normalized, completed)
        stale_throttle_keys = [
            key for key in list(self._log_throttle_state) if normalized in key
        ]
        for key in stale_throttle_keys:
            self._log_throttle_state.pop(key, None)

        self._logger.info(
            "SYMBOL_REMOVAL_CLEANUP symbol=%s removed_from_runner=%s removed_from_watchdog=%s pending_backfill_cancelled=%s",
            normalized,
            True,
            removed_from_watchdog,
            pending_backfill_cancelled,
            extra={
                "event": "SYMBOL_REMOVAL_CLEANUP",
                "symbol": normalized,
                "removed_from_runner": True,
                "removed_from_watchdog": removed_from_watchdog,
                "pending_backfill_cancelled": pending_backfill_cancelled,
            },
        )

    @property
    def tracked_symbols(self) -> list[str]:
        """Return tracked symbols with MarketDataManager fallback."""
        self._logger.debug(
            "Entered StrategyRunner.tracked_symbols",
            extra={"event": "strategy_runner_tracked_symbols_enter"},
        )

        try:
            with self._lock:
                active_symbols = sorted(self._active_symbols)

            if active_symbols:
                self._logger.info(
                    "Condition met: strategy_runner_tracked_symbols_active",
                    extra={
                        "event": "strategy_runner_tracked_symbols_active",
                        "count": len(active_symbols),
                    },
                )
                return active_symbols

            snapshot_fn = getattr(self._market_data, "tracked_snapshot", None)
            fallback_symbols: list[str] = []

            if callable(snapshot_fn):
                fallback_symbols = [
                    str(symbol) for symbol in snapshot_fn() if str(symbol or "").strip()
                ]

            if fallback_symbols:
                sorted_fallback = sorted(fallback_symbols)
                self._logger.info(
                    "Condition met: strategy_runner_tracked_symbols_fallback",
                    extra={
                        "event": "strategy_runner_tracked_symbols_fallback",
                        "count": len(sorted_fallback),
                    },
                )
                return sorted_fallback

            self._logger.info(
                "Condition met: strategy_runner_tracked_symbols_empty",
                extra={
                    "event": "strategy_runner_tracked_symbols_empty",
                    "count": 0,
                },
            )
            return []

        except Exception as exc:
            self._logger.error(
                "Failure in StrategyRunner.tracked_symbols: %s",
                exc,
                extra={"event": "strategy_runner_tracked_symbols_error"},
                exc_info=exc,
            )
            return []

    def tracked_symbol_count(self) -> int:
        """Return tracked symbol count leveraging MarketDataManager fallback."""
        self._logger.debug(
            "Entered StrategyRunner.tracked_symbol_count",
            extra={"event": "strategy_runner_tracked_symbol_count_enter"},
        )

        try:
            count = len(self.tracked_symbols)
            self._logger.info(
                "Condition met: strategy_runner_tracked_symbol_count_ready",
                extra={
                    "event": "strategy_runner_tracked_symbol_count_ready",
                    "count": count,
                },
            )
            return count

        except Exception as exc:
            self._logger.error(
                "Failure in StrategyRunner.tracked_symbol_count: %s",
                exc,
                extra={"event": "strategy_runner_tracked_symbol_count_error"},
                exc_info=exc,
            )
            return 0

    def get_underlying_snapshot(
        self, base_symbol: str = "NIFTY"
    ) -> dict[str, float] | None:
        """Return the latest quote snapshot for the underlying symbol."""
        self._logger.debug(
            "Entered StrategyRunner.get_underlying_snapshot",
            extra={"base_symbol": base_symbol},
        )

        snapshot: dict[str, float] = {}

        try:
            quote = self.get_quote(base_symbol)
        except Exception as exc:
            self._logger.warning(
                "underlying_snapshot_error",
                extra={"base_symbol": base_symbol, "error": str(exc)},
                exc_info=exc,
            )
            return None

        if not quote:
            return None

        ltp = _extract_float(quote, "ltp", "last_price", "price", "close")
        if ltp is not None:
            snapshot["ltp"] = float(ltp)

        bid = _extract_float(quote, "bid", "bid_price", "best_bid_price")
        if bid is not None:
            snapshot["bid"] = float(bid)

        ask = _extract_float(quote, "ask", "ask_price", "best_ask_price")
        if ask is not None:
            snapshot["ask"] = float(ask)

        fallback = datetime.now(timezone.utc)
        timestamp_value = _extract_timestamp(quote, fallback)
        if timestamp_value is not None:
            snapshot["timestamp"] = float(timestamp_value.timestamp())

        if snapshot:
            self._logger.info(
                "Condition met: underlying_snapshot_ready",
                extra={"base_symbol": base_symbol, "fields": sorted(snapshot)},
            )
            return snapshot

        return None

    def build_candidate_snapshots(
        self,
        underlying: str = "NIFTY",
        direction_bias: Literal["CE", "PE"] = "CE",
        atm_strike: int | None = None,
        window_each_side: int = 2,
    ) -> list[dict[str, Any]]:
        """Build candidate snapshots for sync/offline usage only. Args: context fields. Returns: snapshots. Raises: RuntimeError."""
        try:
            asyncio.get_running_loop()
            self._logger.warning(
                "CANDIDATE_SNAPSHOT_BUILD_FAILED reason=async_required",
                extra={
                    "event": "CANDIDATE_SNAPSHOT_BUILD_FAILED",
                    "reason": "async_required",
                },
            )
            return []
        except RuntimeError:
            snapshots, _ = asyncio.run(
                self.build_candidate_snapshots_async(
                    underlying=underlying,
                    direction_bias=direction_bias,
                    atm_strike=atm_strike,
                    window_each_side=window_each_side,
                )
            )
            return snapshots

    async def build_candidate_snapshots_async(
        self,
        underlying: str = "NIFTY",
        direction_bias: Literal["CE", "PE"] = "CE",
        atm_strike: int | None = None,
        window_each_side: int = 2,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Args: option context. Returns: snapshots and refresh_pending flag. Raises: none."""
        try:
            if self._market_data is None or not hasattr(
                self._market_data, "get_symbol_snapshot"
            ):
                return [], True
            spot_snapshot = self._market_data.get_symbol_snapshot(underlying)
            spot_ltp = getattr(spot_snapshot, "ltp", None)
            spot_canonical = str(
                getattr(spot_snapshot, "canonical_symbol", "") or ""
            ).upper()
            if spot_ltp is None or float(spot_ltp) <= 0:
                self._logger.warning(
                    "CANDIDATE_SNAPSHOT_BUILD_FAILED reason=spot_missing underlying=%s spot_canonical=%s spot_ltp=%s",
                    underlying,
                    spot_canonical,
                    spot_ltp,
                    extra={
                        "event": "CANDIDATE_SNAPSHOT_BUILD_FAILED",
                        "reason": "spot_missing",
                        "underlying": underlying,
                        "spot_canonical": spot_canonical,
                        "spot_ltp": spot_ltp,
                    },
                )
                return [], True
            atm = int(atm_strike or round(float(spot_ltp) / 50.0) * 50)
            side = str(direction_bias).upper()
            if side not in {"CE", "PE"}:
                side = "CE"
            target_strikes = {
                atm + 50 * offset
                for offset in range(
                    -max(1, int(window_each_side)), max(1, int(window_each_side)) + 1
                )
            }
            selected = self._resolve_candidate_contracts(
                side=side, target_strikes=target_strikes
            )
            selected = sorted(set(selected), key=lambda item: abs(item[1] - atm))
            any_refresh_pending = False
            candidates: list[dict[str, Any]] = []
            for sym, strike in selected[: max(1, 2 * window_each_side + 1)]:
                symbol_refresh_pending = False
                try:
                    self._market_data.request_symbol_subscription(sym)
                except Exception:
                    pass
                ensure_tick_fn = getattr(self._market_data, "ensure_fresh_tick", None)
                if callable(ensure_tick_fn):
                    self._logger.debug(
                        "CANDIDATE_REFRESH_REQUESTED symbol=%s",
                        sym,
                        extra={"event": "CANDIDATE_REFRESH_REQUESTED", "symbol": sym},
                    )
                    refresh_result = ensure_tick_fn(sym)
                    if inspect.isawaitable(refresh_result):
                        try:
                            await asyncio.wait_for(refresh_result, timeout=2.0)
                            self._logger.debug(
                                "CANDIDATE_REFRESH_COMPLETE symbol=%s",
                                sym,
                                extra={
                                    "event": "CANDIDATE_REFRESH_COMPLETE",
                                    "symbol": sym,
                                },
                            )
                        except asyncio.TimeoutError:
                            symbol_refresh_pending = True
                            any_refresh_pending = True
                            self._logger.warning(
                                "CANDIDATE_REFRESH_TIMEOUT symbol=%s",
                                sym,
                                extra={
                                    "event": "CANDIDATE_REFRESH_TIMEOUT",
                                    "symbol": sym,
                                },
                            )
                snap = self._market_data.get_symbol_snapshot(sym)
                if snap is None:
                    # A missing candidate is pending, not a reason to discard
                    # valid snapshots for other contracts in the same basket.
                    any_refresh_pending = True
                    self._logger.warning(
                        "CANDIDATE_SNAPSHOT_PENDING_REFRESH symbol=%s reason=snapshot_missing",
                        sym,
                        extra={
                            "event": "CANDIDATE_SNAPSHOT_PENDING_REFRESH",
                            "symbol": sym,
                            "reason": "snapshot_missing",
                        },
                    )
                    continue
                if symbol_refresh_pending and (
                    snap.ltp is None or not snap.tradable_quote
                ):
                    self._logger.warning(
                        "CANDIDATE_SNAPSHOT_PENDING_REFRESH symbol=%s",
                        sym,
                        extra={
                            "event": "CANDIDATE_SNAPSHOT_PENDING_REFRESH",
                            "symbol": sym,
                        },
                    )
                # Use the single quote authority: spread_pct means percent,
                # and crossed/invalid books cannot carry synthetic spread proof.
                _, _, spread_pct, _ = resolve_quote_bid_ask_spread(snap)
                candidates.append(
                    {
                        "symbol": snap.canonical_symbol,
                        "side": side,
                        "option_type": side,
                        "direction_bias": side,
                        "atm_strike": atm,
                        "strike": strike,
                        "ltp": snap.ltp,
                        "bid": snap.bid,
                        "ask": snap.ask,
                        "mid": snap.mid,
                        "spread_pct": spread_pct,
                        "tick_age_s": snap.tick_age_s,
                        "source": snap.source,
                        "real_ticks_last_60s": snap.real_ticks_last_60s,
                        "latest_candle_provisional": snap.latest_candle_provisional,
                        "latest_candle_synthetic": snap.latest_candle_synthetic,
                        "latest_candle_volume": float(
                            getattr(snap, "latest_candle_volume", 0.0) or 0.0
                        ),
                        "ohlc_valid": snap.ohlc_valid,
                        "atm_distance": int(abs(strike - atm) / 50),
                        "bid_missing": snap.bid_missing,
                        "ask_missing": snap.ask_missing,
                        "bid_ask_source": snap.bid_ask_source,
                        "tradable_quote": snap.tradable_quote,
                        "depth_available": bool(snap.depth_available),
                        "refresh_pending": symbol_refresh_pending,
                        "atr_option": float(getattr(snap, "atr_option", 0.0) or 0.0),
                        "history_bars": int(getattr(snap, "history_bars", 0) or 0),
                        "quote_quality": (
                            "bid_ask" if bool(snap.tradable_quote) else "ltp_only"
                        ),
                        "ltp_only_fallback": bool(
                            snap.ltp is not None
                            and float(snap.ltp) > 0
                            and not bool(snap.tradable_quote)
                            and not symbol_refresh_pending
                        ),
                        "effective_bars": int(getattr(snap, "effective_bars", 0) or 0),
                    }
                )
            no_valid_candidates = not any(
                bool(cand.get("tradable_quote"))
                and not bool(cand.get("refresh_pending"))
                and cand.get("ltp") is not None
                for cand in candidates
            )
            return candidates, bool(any_refresh_pending and no_valid_candidates)
        except Exception as exc:
            self._logger.error(
                "CANDIDATE_SNAPSHOT_BUILD_FAILED reason=%s underlying=%s direction_bias=%s atm_strike=%s",
                exc,
                underlying,
                direction_bias,
                atm_strike,
                extra={
                    "event": "CANDIDATE_SNAPSHOT_BUILD_FAILED",
                    "reason": str(exc),
                    "error_type": type(exc).__name__,
                    "underlying": underlying,
                    "direction_bias": direction_bias,
                    "atm_strike": atm_strike,
                },
                exc_info=True,
            )
            return [], True

    def _build_candidate_snapshots_sync_safe(
        self,
        *,
        symbol: str,
        underlying: str,
        direction_bias: Literal["CE", "PE"],
        atm_strike: int | None,
        existing_snapshots: list[dict[str, Any]] | None,
        window_each_side: int,
    ) -> tuple[list[dict[str, Any]], bool, str]:
        """Sync-safe candidate basket build without unsafe asyncio.run in active loop."""
        atm_value = int(atm_strike) if atm_strike else 0
        try:
            asyncio.get_running_loop()
            existing = list(existing_snapshots or [])
            if len(existing) > 1:
                self._logger.info(
                    "EXECUTION_CANDIDATE_BASKET_FALLBACK reason=event_loop_active_using_cached_existing symbol=%s total=%s",
                    symbol,
                    len(existing),
                    extra={
                        "event": "EXECUTION_CANDIDATE_BASKET_FALLBACK",
                        "reason": "event_loop_active_using_cached_existing",
                        "symbol": symbol,
                        "total": len(existing),
                    },
                )
                return existing, False, "cached_existing_event_loop_active"
            cached = self._get_cached_execution_candidate_basket(
                underlying=underlying,
                option_side=direction_bias,
                atm_strike=atm_value,
            )
            if cached and len(cached) > 1:
                self._logger.info(
                    "EXECUTION_CANDIDATE_BASKET_BUILT source=cache_event_loop_active total=%s",
                    len(cached),
                    extra={
                        "event": "EXECUTION_CANDIDATE_BASKET_BUILT",
                        "source": "cache_event_loop_active",
                        "total": len(cached),
                    },
                )
                return cached, False, "cache_event_loop_active"
            self._logger.info(
                "EXECUTION_CANDIDATE_BASKET_REFRESH_PENDING reason=event_loop_active_refresh_pending symbol=%s total=%s source=%s",
                symbol,
                len(existing),
                "event_loop_active_refresh_pending",
                extra={
                    "event": "EXECUTION_CANDIDATE_BASKET_REFRESH_PENDING",
                    "reason": "event_loop_active_refresh_pending",
                    "symbol": symbol,
                    "total": len(existing),
                    "source": "event_loop_active_refresh_pending",
                },
            )
            return existing, True, "event_loop_active_refresh_pending"
        except RuntimeError:
            snapshots, pending = asyncio.run(
                self.build_candidate_snapshots_async(
                    underlying=underlying,
                    direction_bias=direction_bias,
                    atm_strike=atm_value,
                    window_each_side=window_each_side,
                )
            )
            if snapshots and not pending:
                self._logger.info(
                    "EXECUTION_CANDIDATE_BASKET_BUILT source=async_refresh total=%s",
                    len(snapshots),
                    extra={
                        "event": "EXECUTION_CANDIDATE_BASKET_BUILT",
                        "source": "async_refresh",
                        "total": len(snapshots),
                    },
                )
                return snapshots, pending, "async_refresh"
            return snapshots, pending, "async_refresh"

    def _execution_candidate_cache_key(
        self,
        *,
        underlying: str,
        option_side: Literal["CE", "PE"],
        atm_strike: int | None,
        version: int = 0,
    ) -> tuple[str, str, int, int]:
        return (
            str(underlying or "NIFTY").upper(),
            str(option_side or "").upper(),
            int(atm_strike or 0),
            int(version or 0),
        )

    def _set_cached_execution_candidate_basket(
        self,
        *,
        underlying: str,
        option_side: Literal["CE", "PE"],
        atm_strike: int | None,
        snapshots: list[dict[str, Any]],
        source: str,
        version: int = 0,
    ) -> None:
        key = self._execution_candidate_cache_key(
            underlying=underlying,
            option_side=option_side,
            atm_strike=atm_strike,
            version=version,
        )
        # Opportunistically drop expired entries so this cache (keyed by an
        # ever-incrementing version) can't grow unbounded across a session.
        _ttl = max(0.0, self._execution_candidate_basket_cache_ttl_seconds)
        if _ttl > 0 and len(self._execution_candidate_basket_cache) > 8:
            _now = time.time()
            for _k in [
                _k
                for _k, _v in self._execution_candidate_basket_cache.items()
                if _now - float(_v.get("created_at", 0.0)) > _ttl
            ]:
                self._execution_candidate_basket_cache.pop(_k, None)
        self._execution_candidate_basket_cache[key] = {
            "snapshots": list(snapshots),
            "created_at": time.time(),
            "source": source,
            "underlying": str(underlying or "NIFTY").upper(),
            "option_side": str(option_side).upper(),
            "atm_strike": int(atm_strike or 0),
            "symbols": [
                normalize_symbol(str(snap.get("symbol") or ""))
                for snap in snapshots
                if isinstance(snap, dict)
            ],
            "version": int(version or 0),
        }
        if int(version or 0) != 0:
            zero_key = self._execution_candidate_cache_key(
                underlying=underlying,
                option_side=option_side,
                atm_strike=atm_strike,
                version=0,
            )
            self._execution_candidate_basket_cache[zero_key] = dict(
                self._execution_candidate_basket_cache[key]
            )

    def _get_cached_execution_candidate_basket(
        self,
        *,
        underlying: str,
        option_side: Literal["CE", "PE"],
        atm_strike: int | None,
        version: int = 0,
    ) -> list[dict[str, Any]] | None:
        key = self._execution_candidate_cache_key(
            underlying=underlying,
            option_side=option_side,
            atm_strike=atm_strike,
            version=version,
        )
        entry = self._execution_candidate_basket_cache.get(key)
        if not entry:
            return None
        age_s = time.time() - float(entry.get("created_at") or 0.0)
        if age_s > max(0.0, self._execution_candidate_basket_cache_ttl_seconds):
            self._execution_candidate_basket_cache.pop(key, None)
            return None
        snapshots = entry.get("snapshots")
        if isinstance(snapshots, list):
            return [snap for snap in snapshots if isinstance(snap, dict)]
        return None

    async def _prepare_execution_candidate_basket_async(
        self,
        *,
        signal: Signal,
        metadata: dict[str, Any],
        underlying: str,
        option_side: Literal["CE", "PE"],
        atm_strike: int | None,
        trace_id: str | None,
    ) -> list[dict[str, Any]]:
        snapshots, _ = await self.build_candidate_snapshots_async(
            underlying=underlying,
            direction_bias=option_side,
            atm_strike=atm_strike,
            window_each_side=int(os.getenv("OPTION_STRIKE_WINDOW_EACH_SIDE", "2") or 2),
        )

        def _snapshot_side(snap: dict[str, Any]) -> str:
            explicit = str(snap.get("option_type") or snap.get("side") or "").upper()
            if explicit in {"CE", "PE"}:
                return explicit
            return str(infer_option_side(str(snap.get("symbol") or ""), snap)).upper()

        same_side = [
            snap
            for snap in snapshots
            if isinstance(snap, dict) and _snapshot_side(snap) == option_side
        ]
        if len(same_side) >= 2:
            metadata["candidate_snapshots"] = same_side
            metadata["candidate_basket_source"] = "async_prepared"
            self._set_cached_execution_candidate_basket(
                underlying=underlying,
                option_side=option_side,
                atm_strike=atm_strike,
                snapshots=same_side,
                source="async_prepared",
                version=int(
                    metadata.get("quote_update_version")
                    or metadata.get("live_candle_version")
                    or 0
                ),
            )
            self._logger.info(
                "EXECUTION_CANDIDATE_BASKET_PREPARED symbol=%s underlying=%s option_side=%s atm_strike=%s total=%s source=%s trace_id=%s",
                signal.symbol,
                underlying,
                option_side,
                atm_strike,
                len(same_side),
                "async_prepared",
                trace_id,
                extra={
                    "event": "EXECUTION_CANDIDATE_BASKET_PREPARED",
                    "symbol": signal.symbol,
                    "underlying": underlying,
                    "option_side": option_side,
                    "atm_strike": atm_strike,
                    "total": len(same_side),
                    "source": "async_prepared",
                    "trace_id": trace_id,
                },
            )
            return same_side
        self._logger.info(
            "EXECUTION_CANDIDATE_BASKET_PREPARE_INCOMPLETE symbol=%s underlying=%s option_side=%s atm_strike=%s total=%s reason=%s trace_id=%s",
            signal.symbol,
            underlying,
            option_side,
            atm_strike,
            len(same_side),
            "insufficient_snapshots",
            trace_id,
            extra={
                "event": "EXECUTION_CANDIDATE_BASKET_PREPARE_INCOMPLETE",
                "symbol": signal.symbol,
                "underlying": underlying,
                "option_side": option_side,
                "atm_strike": atm_strike,
                "total": len(same_side),
                "reason": "insufficient_snapshots",
                "trace_id": trace_id,
            },
        )
        return same_side

    def _selected_option_symbol_for_side(
        self,
        side: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        metadata = metadata or {}
        side_u = str(side or "").upper()
        if side_u == "CE":
            raw = (
                metadata.get("selected_ce")
                or metadata.get("selected_ce_symbol")
                or metadata.get("ce_symbol")
                or getattr(self, "_selected_ce_symbol", None)
                or ""
            )
        elif side_u == "PE":
            raw = (
                metadata.get("selected_pe")
                or metadata.get("selected_pe_symbol")
                or metadata.get("pe_symbol")
                or getattr(self, "_selected_pe_symbol", None)
                or ""
            )
        else:
            raw = ""
        try:
            return normalize_symbol(str(raw or ""))
        except Exception:
            return ""

    def _schedule_signal_preparation(
        self,
        signal: Signal,
        price: float,
        now: datetime,
        trace_id: str,
    ) -> tuple[bool, str | None]:
        """Schedule signal preparation from sync paths. Args: signal/price/now/trace_id. Returns: scheduled state and reason. Raises: none."""

        async def _job() -> None:
            prepared_signal, prepare_reason = await self._prepare_signal_for_handling(
                signal, price, trace_id
            )
            if prepared_signal is None:
                self._emit_runner_eval_decision(
                    symbol=signal.symbol,
                    stage="phase10_execute",
                    reason=str(prepare_reason or "signal_prepare_failed"),
                    allowed=False,
                    trace_id=trace_id,
                )
                self._emit_signal_execution_result(
                    symbol=signal.symbol,
                    trace_id=trace_id,
                    result=SignalExecutionResult(
                        False,
                        str(prepare_reason or "signal_prepare_failed"),
                        details={"broker_attempted": False},
                    ),
                    broker_attempted=False,
                )
                return
            result = self._handle_signal(prepared_signal, price, now, trace_id=trace_id)
            self._emit_signal_execution_result(
                symbol=signal.symbol,
                trace_id=trace_id,
                result=result,
            )

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                prepared_signal, prepare_reason = asyncio.run(
                    self._prepare_signal_for_handling(signal, price, trace_id)
                )
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "SIGNAL_PREPARATION_FAILED symbol=%s trace_id=%s error=%s",
                    signal.symbol,
                    trace_id,
                    exc,
                    exc_info=exc,
                )
                return False, "signal_preparation_failed"
            if prepared_signal is None:
                return False, prepare_reason
            result = self._handle_signal(prepared_signal, price, now, trace_id=trace_id)
            self._emit_signal_execution_result(
                symbol=signal.symbol,
                trace_id=trace_id,
                result=result,
            )
            return True, None
        job = _job()
        try:
            task = loop.create_task(
                job, name=f"signal_prepare:{signal.symbol}:{trace_id}"
            )
        except Exception as exc:  # noqa: BLE001
            job.close()
            self._logger.error(
                "SIGNAL_PREPARATION_SCHEDULING_FAILED symbol=%s trace_id=%s error=%s",
                signal.symbol,
                trace_id,
                exc,
                exc_info=exc,
            )
            return False, "signal_preparation_scheduling_failed"

        def _on_done(done_task: asyncio.Task[None]) -> None:
            """Handle async task completion. Args: done_task. Returns: None. Raises: None."""
            if done_task.cancelled():
                self._emit_signal_execution_result(
                    symbol=signal.symbol,
                    trace_id=trace_id,
                    result=SignalExecutionResult(
                        False,
                        "signal_preparation_cancelled",
                        details={"broker_attempted": False},
                    ),
                    broker_attempted=False,
                )
                return
            try:
                done_task.result()
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "SIGNAL_PREPARATION_TASK_FAILED symbol=%s trace_id=%s error=%s",
                    signal.symbol,
                    trace_id,
                    exc,
                    extra={
                        "event": "SIGNAL_PREPARATION_TASK_FAILED",
                        "symbol": signal.symbol,
                        "trace_id": trace_id,
                        "error": str(exc),
                    },
                    exc_info=exc,
                )
                self._emit_signal_execution_result(
                    symbol=signal.symbol,
                    trace_id=trace_id,
                    result=SignalExecutionResult(
                        False,
                        "signal_preparation_task_failed",
                        details={
                            "broker_attempted": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    ),
                    broker_attempted=False,
                )

        tasks = getattr(self, "_signal_preparation_tasks", None)
        if tasks is None:
            tasks = set()
            self._signal_preparation_tasks = tasks
        tasks.add(task)

        def _release_task(done_task: asyncio.Task[None]) -> None:
            tasks.discard(done_task)

        task.add_done_callback(_on_done)
        task.add_done_callback(_release_task)
        return True, "signal_preparation_scheduled"

    def _maybe_promote_pending_active_basket(
        self, *, source: str = "hydration"
    ) -> bool:
        """Promote pending CE/PE only after both have execution bars."""
        pending_ce = getattr(self, "_pending_selected_ce", None)
        pending_pe = getattr(self, "_pending_selected_pe", None)
        if not (pending_ce and pending_pe):
            return False
        required = int(getattr(self, "_option_required_bars", 1) or 1)
        ce_bars = self._history_count_for_symbol(pending_ce)
        pe_bars = self._history_count_for_symbol(pending_pe)
        if ce_bars < required or pe_bars < required:
            return False
        self._active_selected_ce = pending_ce
        self._active_selected_pe = pending_pe
        self._active_atm_strike = getattr(self, "_pending_atm_strike", None)
        active = set(getattr(self, "_active_option_symbols", set()) or set())
        active.update({pending_ce, pending_pe})
        self._active_option_symbols = active
        self._eval_option_whitelist = self._compute_eval_option_whitelist(
            active,
            self._active_atm_strike,
            pending_ce,
            pending_pe,
        )
        self._pending_selected_ce = None
        self._pending_selected_pe = None
        self._pending_atm_strike = None
        self._logger.info(
            "ACTIVE_BASKET_PROMOTED selected_ce=%s selected_pe=%s ce_bars=%s pe_bars=%s required=%s source=%s",
            pending_ce,
            pending_pe,
            ce_bars,
            pe_bars,
            required,
            source,
            extra={
                "event": "ACTIVE_BASKET_PROMOTED",
                "selected_ce": pending_ce,
                "selected_pe": pending_pe,
                "ce_bars": ce_bars,
                "pe_bars": pe_bars,
                "required_bars": required,
                "source": source,
            },
        )
        return True

    def _current_active_contract_selection(self) -> ActiveContractSelection:
        """Return selected-contract SSOT snapshot from active_contract_basket."""
        basket = getattr(self, "_active_contract_basket", None)
        if basket is None:
            mdm = getattr(self, "_market_data", None)
            getter = (
                getattr(mdm, "get_active_contract_basket", None)
                if mdm is not None
                else None
            )
            if callable(getter):
                basket = getter()
        selection = active_contract_selection_from_basket(basket)
        self._sync_active_selection_from_basket(selection)
        return selection

    def get_active_contract_selection(self) -> dict[str, Any]:
        """Public read-only selected-contract snapshot for diagnostics/tests."""
        return self._current_active_contract_selection().to_dict()

    def _sync_active_selection_from_basket(
        self, selection: ActiveContractSelection
    ) -> None:
        """Synchronize legacy runner selected fields only from active basket SSOT."""
        new_ce = normalize_symbol(str(selection.selected_ce or "")) or None
        new_pe = normalize_symbol(str(selection.selected_pe or "")) or None
        if not (new_ce or new_pe):
            return
        old_ce = getattr(self, "_active_selected_ce", None)
        old_pe = getattr(self, "_active_selected_pe", None)
        drift = bool(
            (old_ce and new_ce and old_ce != new_ce)
            or (old_pe and new_pe and old_pe != new_pe)
        )
        drift_key = (
            old_ce,
            old_pe,
            new_ce,
            new_pe,
            selection.basket_version or selection.selected_at,
        )
        if (
            drift
            and getattr(self, "_active_selection_drift_log_key", None) != drift_key
        ):
            self._active_selection_drift_log_key = drift_key
            self._logger.warning(
                "ACTIVE_SELECTION_DRIFT_CORRECTED old_ce=%s old_pe=%s new_ce=%s new_pe=%s source=active_contract_basket",
                old_ce,
                old_pe,
                new_ce,
                new_pe,
                extra={
                    "event": "ACTIVE_SELECTION_DRIFT_CORRECTED",
                    "old_ce": old_ce,
                    "old_pe": old_pe,
                    "new_ce": new_ce,
                    "new_pe": new_pe,
                    "source": selection.source,
                },
            )
        self._active_selected_ce = new_ce
        self._active_selected_pe = new_pe
        self._selected_ce_symbol = new_ce
        self._selected_pe_symbol = new_pe
        if selection.atm_strike not in (None, ""):
            try:
                self._active_atm_strike = int(float(selection.atm_strike))
            except (TypeError, ValueError):
                pass
        if selection.option_symbols:
            self._active_option_symbols = {
                normalize_symbol(str(sym)) for sym in selection.option_symbols if sym
            }
        self._eval_option_whitelist = self._compute_eval_option_whitelist(
            set(getattr(self, "_active_option_symbols", set()) or set()),
            getattr(self, "_active_atm_strike", None),
            new_ce,
            new_pe,
        )
        sync_key = (
            str(new_ce),
            str(new_pe),
            selection.basket_version or selection.selected_at,
        )
        if getattr(self, "_active_selection_sync_log_key", None) != sync_key:
            self._active_selection_sync_log_key = sync_key
            self._logger.info(
                "ACTIVE_SELECTION_SYNCED selected_ce=%s selected_pe=%s basket_version=%s",
                new_ce,
                new_pe,
                selection.basket_version or selection.selected_at,
                extra={
                    "event": "ACTIVE_SELECTION_SYNCED",
                    "selected_ce": new_ce,
                    "selected_pe": new_pe,
                    "basket_version": selection.basket_version,
                    "selected_at": selection.selected_at,
                },
            )

    def set_active_option_context(
        self,
        *,
        selected_ce: str | None = None,
        selected_pe: str | None = None,
        atm_strike: int | float | str | None = None,
        option_symbols: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> None:
        """Set active option context without promoting cold selected options."""
        selected_ce_norm = normalize_symbol(str(selected_ce)) if selected_ce else None
        selected_pe_norm = normalize_symbol(str(selected_pe)) if selected_pe else None
        atm_value = None
        if atm_strike not in (None, ""):
            try:
                atm_value = int(float(atm_strike))
            except (TypeError, ValueError):
                atm_value = None

        def _exec_ready(sym: str | None) -> bool:
            if not sym:
                return False
            try:
                return self._history_count_for_symbol(sym) >= int(
                    self._option_required_bars
                )
            except Exception:  # noqa: BLE001
                return False

        raw_candidate_symbols = [
            normalize_symbol(str(sym)) for sym in (option_symbols or []) if sym
        ]
        max_active_options = max(
            2, int(os.getenv("MAX_ACTIVE_OPTION_SYMBOLS", "8") or 8)
        )
        selected_core = [sym for sym in (selected_ce_norm, selected_pe_norm) if sym]
        candidate_symbols = set(
            dict.fromkeys([*selected_core, *raw_candidate_symbols]).keys()
        )
        if len(candidate_symbols) > max_active_options:
            candidate_symbols = set(
                list(dict.fromkeys([*selected_core, *raw_candidate_symbols]))[
                    :max_active_options
                ]
            )
        prev_ce = getattr(self, "_active_selected_ce", None)
        prev_pe = getattr(self, "_active_selected_pe", None)
        pair_requested = bool(selected_ce_norm and selected_pe_norm)
        pair_ready = (
            _exec_ready(selected_ce_norm) and _exec_ready(selected_pe_norm)
            if pair_requested
            else False
        )
        switching = (selected_ce_norm and selected_ce_norm != prev_ce) or (
            selected_pe_norm and selected_pe_norm != prev_pe
        )
        unchanged_active_context = bool(
            pair_requested
            and selected_ce_norm == prev_ce
            and selected_pe_norm == prev_pe
            and atm_value == getattr(self, "_active_atm_strike", None)
            and candidate_symbols
            == set(getattr(self, "_active_option_symbols", set()) or set())
            and not getattr(self, "_pending_selected_ce", None)
            and not getattr(self, "_pending_selected_pe", None)
        )
        if unchanged_active_context and all(
            self._option_context_history_ready(
                symbol,
                required_bars=max(
                    self._option_required_bars,
                    int(self._required_bars_for_symbol(symbol) or 0),
                ),
            )
            for symbol in candidate_symbols
        ):
            return

        if pair_requested and switching and not pair_ready:
            self._pending_selected_ce = selected_ce_norm
            self._pending_selected_pe = selected_pe_norm
            self._pending_atm_strike = atm_value
            if prev_ce and prev_pe:
                candidate_symbols.update(s for s in (prev_ce, prev_pe) if s)
            self._active_option_symbols = candidate_symbols or getattr(
                self, "_active_option_symbols", set()
            )
            event = (
                "ACTIVE_BASKET_SWITCH_DEFERRED"
                if prev_ce and prev_pe
                else "ACTIVE_BASKET_INITIAL_HYDRATION_PENDING"
            )
            message = (
                "ACTIVE_BASKET_SWITCH_DEFERRED keep_ce=%s keep_pe=%s new_ce=%s new_pe=%s new_ce_bars=%s new_pe_bars=%s required=%s"
                if prev_ce and prev_pe
                else "ACTIVE_BASKET_INITIAL_HYDRATION_PENDING pending_ce=%s pending_pe=%s ce_bars=%s pe_bars=%s required=%s"
            )
            args = (
                (
                    prev_ce,
                    prev_pe,
                    selected_ce_norm,
                    selected_pe_norm,
                    self._history_count_for_symbol(selected_ce_norm),
                    self._history_count_for_symbol(selected_pe_norm),
                    self._option_required_bars,
                )
                if prev_ce and prev_pe
                else (
                    selected_ce_norm,
                    selected_pe_norm,
                    self._history_count_for_symbol(selected_ce_norm),
                    self._history_count_for_symbol(selected_pe_norm),
                    self._option_required_bars,
                )
            )
            self._logger.info(
                message,
                *args,
                extra={
                    "event": event,
                    "keep_ce": prev_ce,
                    "keep_pe": prev_pe,
                    "pending_ce": selected_ce_norm,
                    "pending_pe": selected_pe_norm,
                    "required_bars": self._option_required_bars,
                    "reason": (
                        "pending_initial_hydration"
                        if not (prev_ce and prev_pe)
                        else "pending_basket_promotion"
                    ),
                },
            )
            self._prewarm_active_option_history(source="active_option_context_pending")
            return

        promoted_from_pending = bool(
            pair_ready
            and selected_ce_norm == getattr(self, "_pending_selected_ce", None)
            and selected_pe_norm == getattr(self, "_pending_selected_pe", None)
        )
        if selected_ce_norm:
            self._active_selected_ce = selected_ce_norm
        if selected_pe_norm:
            self._active_selected_pe = selected_pe_norm
        self._active_atm_strike = atm_value
        self._active_option_symbols = candidate_symbols
        self._eval_option_whitelist = self._compute_eval_option_whitelist(
            candidate_symbols,
            atm_value,
            selected_ce_norm or self._active_selected_ce,
            selected_pe_norm or self._active_selected_pe,
        )
        if promoted_from_pending:
            self._pending_selected_ce = None
            self._pending_selected_pe = None
            self._pending_atm_strike = None
            self._logger.info(
                "ACTIVE_BASKET_PROMOTED selected_ce=%s selected_pe=%s required=%s",
                self._active_selected_ce,
                self._active_selected_pe,
                self._option_required_bars,
                extra={
                    "event": "ACTIVE_BASKET_PROMOTED",
                    "selected_ce": self._active_selected_ce,
                    "selected_pe": self._active_selected_pe,
                    "required_bars": self._option_required_bars,
                },
            )
        self._logger.info(
            "RUNNER_ACTIVE_OPTION_CONTEXT selected_ce=%s selected_pe=%s atm_strike=%s option_count=%d",
            self._active_selected_ce,
            self._active_selected_pe,
            self._active_atm_strike,
            len(self._active_option_symbols),
            extra={
                "event": "RUNNER_ACTIVE_OPTION_CONTEXT",
                "selected_ce": self._active_selected_ce,
                "selected_pe": self._active_selected_pe,
                "atm_strike": self._active_atm_strike,
                "option_count": len(self._active_option_symbols),
            },
        )
        self._prewarm_active_option_history(source="active_option_context")

    def set_active_trading_universe(self, basket: Mapping[str, Any]) -> None:
        """Set active trading universe snapshot. Args: basket. Returns: none. Raises: none."""
        self._active_contract_basket = basket
        raw_symbols = basket.get("option_symbols") or basket.get("symbols") or []
        option_symbols: list[str] = []
        for sym in raw_symbols:
            normalized = normalize_symbol(str(sym))
            if normalized.endswith(("CE", "PE")):
                option_symbols.append(normalized)
        all_symbols_raw = (
            basket.get("all_symbols") or basket.get("symbols") or raw_symbols
        )
        self._active_basket_all_symbols = {
            normalize_symbol(str(sym)) for sym in (all_symbols_raw or []) if sym
        }
        token_map = basket.get("token_by_symbol") or {}
        self._active_basket_token_by_symbol = {
            normalize_symbol(str(sym)): int(token)
            for sym, token in dict(token_map).items()
            if sym and token not in (None, "")
        }
        futures_symbol = normalize_symbol(str(basket.get("futures_symbol") or ""))
        previous_futures = normalize_symbol(
            str(getattr(self, "_active_futures_symbol", "") or "")
        )
        self._active_futures_symbol = futures_symbol or None
        if previous_futures and futures_symbol and previous_futures != futures_symbol:
            active_symbols = getattr(self, "_active_symbols", set())
            if isinstance(active_symbols, set):
                active_symbols.discard(previous_futures)
                active_symbols.add(futures_symbol)
            context_snapshots = getattr(self, "_latest_context_snapshots", None)
            if isinstance(context_snapshots, dict):
                fut_ctx = context_snapshots.get("futures_context")
                if (
                    isinstance(fut_ctx, dict)
                    and normalize_symbol(str(fut_ctx.get("symbol") or ""))
                    == previous_futures
                ):
                    context_snapshots.pop("futures_context", None)
            self._logger.warning(
                "RUNNER_FUTURES_CONTEXT_ROTATED old=%s new=%s source=active_trading_universe",
                previous_futures,
                futures_symbol,
                extra={
                    "event": "RUNNER_FUTURES_CONTEXT_ROTATED",
                    "old_symbol": previous_futures,
                    "new_symbol": futures_symbol,
                    "source": "active_trading_universe",
                },
            )
        self._sync_active_selection_from_basket(
            active_contract_selection_from_basket(basket)
        )
        _context_only = not (
            self._active_selected_ce
            and self._active_selected_pe
            and self._active_option_symbols
        )
        self._logger.info(
            "RUNNER_ACTIVE_BASKET_UPDATED selected_ce=%s selected_pe=%s futures_symbol=%s option_count=%d context_only=%s",
            self._active_selected_ce,
            self._active_selected_pe,
            self._active_futures_symbol,
            len(self._active_option_symbols),
            _context_only,
            extra={
                "event": "RUNNER_ACTIVE_BASKET_UPDATED",
                "selected_ce": self._active_selected_ce,
                "selected_pe": self._active_selected_pe,
                "futures_symbol": self._active_futures_symbol,
                "option_count": len(self._active_option_symbols),
                "context_only": _context_only,
            },
        )
        self._sync_context_history_if_cold(source="active_basket_context_sync")

    def set_runtime_readiness(
        self,
        *,
        data_hard_ready: bool,
        evaluation_ready: bool,
        live_orders_armed: bool,
        reason: str | None = None,
        selected_ce: str | None = None,
        selected_pe: str | None = None,
        atm_strike: int | float | str | None = None,
        option_symbols: list[str] | tuple[str, ...] | set[str] | None = None,
        execution_ready_by_symbol: Mapping[str, bool] | None = None,
        minimum_lot_affordability_by_symbol: Mapping[str, Mapping[str, object]] | None = None,
        capacity_observed_mono: float | None = None,
    ) -> None:
        """Publish app readiness and optional observed minimum-lot capacity evidence."""
        self._runtime_data_hard_ready = bool(data_hard_ready)
        self._runtime_evaluation_ready = bool(evaluation_ready)
        worker_stalled = bool(getattr(self, "_entry_eval_stall_disarmed", False))
        self._runtime_live_orders_armed = bool(live_orders_armed) and not worker_stalled
        if execution_ready_by_symbol is not None:
            normalized_execution_ready: dict[str, bool] = {}
            for raw_symbol, ready in execution_ready_by_symbol.items():
                runtime_key = self._runtime_ready_key(str(raw_symbol or ""))
                if runtime_key:
                    is_ready = bool(ready)
                    normalized_execution_ready[runtime_key] = is_ready
                    if is_ready:
                        self._runtime_symbol_last_ready_at[runtime_key] = time.time()
                    else:
                        self._runtime_symbol_last_ready_at.pop(runtime_key, None)
            self._runtime_execution_ready_by_symbol = normalized_execution_ready
        if worker_stalled:
            # Preserve the more specific dispatch-stall reason set by the
            # watchdog instead of flattening every stall to one blocker code.
            previous = getattr(self, "_runtime_readiness_reason", None)
            self._runtime_readiness_reason = (
                previous
                if previous == "strategy_evaluation_stalled"
                else "entry_eval_worker_stalled"
            )
        else:
            self._runtime_readiness_reason = reason
        self._runtime_startup_ready = bool(
            self._runtime_data_hard_ready and self._runtime_evaluation_ready
        )
        if any(
            value is not None
            for value in (selected_ce, selected_pe, atm_strike, option_symbols)
        ):
            self.set_active_option_context(
                selected_ce=selected_ce,
                selected_pe=selected_pe,
                atm_strike=atm_strike,
                option_symbols=option_symbols,
            )
        if minimum_lot_affordability_by_symbol is not None:
            # Store one read-only routing snapshot, not a second affordability
            # authority. Re-arming without a new observation must not renew it.
            pair = (
                normalize_symbol(str(getattr(self, "_active_selected_ce", "") or "")),
                normalize_symbol(str(getattr(self, "_active_selected_pe", "") or "")),
            )
            requested_pair = (
                normalize_symbol(str(selected_ce or pair[0])),
                normalize_symbol(str(selected_pe or pair[1])),
            )
            self._runtime_capacity_snapshot = (
                (
                    capacity_observed_mono,
                    pair,
                    dict(getattr(self, "_active_basket_token_by_symbol", {}) or {}),
                    {
                        normalize_symbol(str(sym)): dict(decision)
                        for sym, decision in minimum_lot_affordability_by_symbol.items()
                    },
                )
                if capacity_observed_mono is not None and pair == requested_pair
                else None
            )
        log_throttled(
            self._logger,
            "runner_startup_readiness_update",
            "RUNNER_STARTUP_READINESS_UPDATE startup_ready=%s data_hard_ready=%s evaluation_ready=%s live_orders_armed=%s reason=%s selected_ce=%s selected_pe=%s option_count=%s",
            self._runtime_startup_ready,
            self._runtime_data_hard_ready,
            self._runtime_evaluation_ready,
            self._runtime_live_orders_armed,
            self._runtime_readiness_reason,
            self._active_selected_ce,
            self._active_selected_pe,
            len(self._active_option_symbols),
            interval_sec=60.0,
            level=logging.INFO,
            extra={
                "event": "RUNNER_STARTUP_READINESS_UPDATE",
                "startup_ready": self._runtime_startup_ready,
                "data_hard_ready": self._runtime_data_hard_ready,
                "evaluation_ready": self._runtime_evaluation_ready,
                "live_orders_armed": self._runtime_live_orders_armed,
                "reason": self._runtime_readiness_reason,
                "selected_ce": self._active_selected_ce,
                "selected_pe": self._active_selected_pe,
                "option_count": len(self._active_option_symbols),
            },
        )

    def _is_symbol_execution_ready(self, symbol: str) -> bool:
        """Return per-symbol execution readiness in live mode. Args: symbol. Returns: bool. Raises: none."""
        mode = str(os.getenv("EXECUTION_MODE", "SHADOW")).strip().upper()
        is_live_mode = mode in {"LIVE", "LIVE_SIMULATION"} or (
            str(os.getenv("ENABLE_LIVE", "false")).strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if not is_live_mode:
            return True
        runtime_key = self._runtime_ready_key(symbol)
        if not runtime_key:
            return False
        if not bool(self._runtime_execution_ready_by_symbol.get(runtime_key, False)):
            return False
        ttl_seconds = float(
            os.getenv("RUNNER_EXECUTION_READY_TTL_SECONDS", "60") or "60"
        )
        if ttl_seconds > 0:
            last_ready_at = float(
                self._runtime_symbol_last_ready_at.get(runtime_key, 0.0) or 0.0
            )
            if last_ready_at <= 0.0 or (time.time() - last_ready_at) > ttl_seconds:
                self._runtime_execution_ready_by_symbol.pop(runtime_key, None)
                self._runtime_symbol_last_ready_at.pop(runtime_key, None)
                return False
        return True

    def _runtime_ready_key(self, symbol: str) -> str:
        raw = str(symbol or "").strip()
        if not raw:
            return ""
        canonical_symbol = canonical(raw) or enforce_canonical(raw)
        normalized = normalize_symbol(canonical_symbol or raw)
        if ":" in normalized:
            return normalized
        option_or_fut = bool(
            re.match(r"^NIFTY\d{1,2}[A-Z]{3}(\d{5})(CE|PE)$", normalized)
            or normalized.endswith("FUT")
        )
        if option_or_fut:
            return f"NFO:{normalized}"
        return normalized

    def _ensure_symbol_execution_ready_for_order(
        self, symbol: str, *, trace_id: str | None = None
    ) -> bool:
        return self._ensure_symbol_execution_ready_result(
            symbol, trace_id=trace_id
        ).allowed

    def _ensure_symbol_execution_ready_result(
        self, symbol: str, *, trace_id: str | None = None
    ) -> ExecutionReadinessResult:
        normalized = normalize_symbol(symbol)
        runtime_key = self._runtime_ready_key(normalized)
        was_ready = self._is_symbol_execution_ready(runtime_key)
        if was_ready:
            return ExecutionReadinessResult(
                True,
                "already_ready",
                {"symbol": normalized, "runtime_key": runtime_key},
            )
        reason = "runtime_not_marked_ready"
        tick_age_ms = None
        bid = ask = None
        spread_pct = None
        tradable_quote = False
        depth_available = False
        ltp = 0.0
        lot_size_resolved = False
        lot_size = 0
        max_quote_age_ms = app_settings.ORDER_MAX_QUOTE_AGE_MS
        snapshot_key_used: str | None = None
        snap = None
        candidate_keys: list[str] = []
        for key in (symbol, normalized):
            if key and key not in candidate_keys:
                candidate_keys.append(key)
        if normalized and ":" not in normalized:
            prefixed = f"NFO:{normalized}"
            if prefixed not in candidate_keys:
                candidate_keys.append(prefixed)
        if symbol and ":" in symbol:
            unprefixed = symbol.split(":", 1)[-1]
            if unprefixed not in candidate_keys:
                candidate_keys.append(unprefixed)
        if self._market_data is not None and normalized:
            snap = None
            for candidate_symbol in candidate_keys:
                try:
                    candidate_snap = self._market_data.get_symbol_snapshot(
                        candidate_symbol
                    )
                except Exception:
                    continue
                if candidate_snap is None:
                    continue
                snap = candidate_snap
                snapshot_key_used = candidate_symbol
                break
            if snap is not None:
                quote = {
                    "ltp": getattr(snap, "ltp", None),
                    "last_price": getattr(snap, "last_price", None),
                    "bid": getattr(snap, "bid", None),
                    "ask": getattr(snap, "ask", None),
                    "best_bid": getattr(snap, "best_bid", None),
                    "best_ask": getattr(snap, "best_ask", None),
                    "depth": getattr(snap, "depth", None),
                    "depth_available": getattr(snap, "depth_available", False),
                    "tradable_quote": getattr(snap, "tradable_quote", False),
                    "spread_pct": getattr(snap, "spread_pct", None),
                    "tick_age_ms": getattr(snap, "tick_age_ms", None),
                    "tick_age_s": getattr(snap, "tick_age_s", None),
                    "real_ticks_last_60s": getattr(snap, "real_ticks_last_60s", None),
                    "source": getattr(snap, "source", None),
                }
                max_spread_pct = float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5")
                quote_readiness = evaluate_execution_quote(
                    normalized,
                    quote,
                    live_mode=True,
                    max_tick_age_ms=float(max_quote_age_ms),
                    max_spread_pct=max_spread_pct,
                    require_depth=False,
                    min_real_ticks_last_60s=0,
                )
                bid = quote_readiness.bid
                ask = quote_readiness.ask
                spread_pct = quote_readiness.spread_pct
                quote_source = getattr(snap, "source", None)
                ltp = _extract_float(quote, "ltp", "last_price") or 0.0
                tradable_quote = bool(quote_readiness.tradable_quote and ltp > 0)
                tick_age_ms = (
                    int(quote_readiness.tick_age_ms)
                    if quote_readiness.tick_age_ms is not None
                    else None
                )
                depth_available = quote_readiness.depth_available
            else:
                reason = "quote_missing"
        lot_size_key_used: str | None = None
        if self._order_manager is not None and hasattr(
            self._order_manager, "resolve_lot_size"
        ):
            for lot_key in candidate_keys or [symbol, normalized]:
                if not lot_key:
                    continue
                try:
                    resolved_lot = int(
                        self._order_manager.resolve_lot_size(lot_key) or 0
                    )
                    if resolved_lot > 0:
                        lot_size = resolved_lot
                        lot_size_resolved = True
                        lot_size_key_used = lot_key
                        break
                except Exception:
                    continue
            if not lot_size_resolved:
                reason = "lot_size_unresolved"
        quote_source = None
        history_count = 0
        startup_marked_ready = bool(
            self._runtime_execution_ready_by_symbol.get(runtime_key, False)
        )
        dynamic_revalidation_attempted = True
        dynamic_revalidation_passed = False
        history_fallback = "none"
        spread_pct = locals().get("spread_pct")
        if snap is not None:
            quote_source = locals().get("quote_source") or getattr(snap, "source", None)
            try:
                history_count = int(getattr(snap, "real_ticks_last_60s", 0) or 0)
            except (TypeError, ValueError):
                history_count = 0
        min_history = int(os.getenv("RUNNER_MIN_REAL_TICKS_60S", "1") or "1")
        allow_fresh_without_tick_count = _env_flag(
            "RUNNER_ALLOW_FRESH_QUOTE_WITHOUT_TICK_COUNT", default=True
        )
        if snap is None:
            reason = "quote_missing"
        elif ltp <= 0:
            reason = "ltp_missing"
        elif not quote_readiness.allowed:
            reason = quote_readiness.reason
        elif not lot_size_resolved or lot_size <= 0:
            reason = "lot_size_unresolved"
        elif history_count < min_history and not allow_fresh_without_tick_count:
            reason = "option_history_insufficient"
        elif history_count < min_history and allow_fresh_without_tick_count:
            history_fallback = "fresh_quote"
            dynamic_revalidation_passed = True
            reason = "fresh_runtime_revalidation"
        else:
            dynamic_revalidation_passed = True
            reason = "fresh_runtime_revalidation"
        final_ready = bool(dynamic_revalidation_passed)
        if final_ready and runtime_key:
            self._runtime_execution_ready_by_symbol[runtime_key] = True
            self._runtime_symbol_last_ready_at[runtime_key] = time.time()
            self._logger.info(
                "EXECUTION_READY_DYNAMIC_MARK symbol=%s runtime_key=%s reason=%s tick_age_ms=%s bid=%s ask=%s lot_size=%s history_count=%s trace_id=%s",
                normalized,
                runtime_key,
                reason,
                tick_age_ms,
                bid,
                ask,
                lot_size,
                history_count,
                trace_id,
            )
        depth_available = (
            bool(
                depth_available
                or getattr(snap, "depth_available", False)
                or getattr(snap, "depth", None)
            )
            if snap is not None
            else False
        )
        self._logger.info(
            "ORDER_READINESS_REVALIDATION symbol=%s runtime_key=%s trace_id=%s was_ready=%s refreshed=%s final_ready=%s reason=%s startup_marked_ready=%s dynamic_revalidation_attempted=%s dynamic_revalidation_passed=%s quote_source=%s history_count=%s history_fallback=%s lot_size=%s final_reason=%s tick_age_ms=%s max_quote_age_ms=%s snapshot_key_used=%s lot_size_key_used=%s bid=%s ask=%s spread_pct=%s tradable_quote=%s depth_available=%s lot_size_resolved=%s",
            normalized,
            runtime_key,
            trace_id,
            was_ready,
            True,
            final_ready,
            reason,
            startup_marked_ready,
            dynamic_revalidation_attempted,
            dynamic_revalidation_passed,
            quote_source,
            history_count,
            history_fallback,
            lot_size,
            reason,
            tick_age_ms,
            max_quote_age_ms,
            snapshot_key_used,
            lot_size_key_used,
            bid,
            ask,
            spread_pct,
            tradable_quote,
            depth_available,
            lot_size_resolved,
        )
        return ExecutionReadinessResult(
            final_ready,
            reason,
            {
                "symbol": normalized,
                "runtime_key": runtime_key,
                "tick_age_ms": tick_age_ms,
                "bid": bid,
                "ask": ask,
                "spread_pct": spread_pct,
                "quote_source": quote_source,
                "snapshot_key_used": snapshot_key_used,
                "tradable_quote": tradable_quote,
                "depth_available": depth_available,
                "lot_size_resolved": lot_size_resolved,
            },
        )

    def _execution_reject_cooldown_result(
        self, symbol: str, reason_key: str, now_epoch: float, trace_id: str | None
    ) -> SignalExecutionResult | None:
        reject_reason_cooldown = {
            "runtime_symbol_execution_not_ready": self._exec_reject_runtime_not_ready_seconds,
            "invalid_lot_quantity": self._exec_reject_invalid_lot_seconds,
            "entry_rr_below_floor": self._exec_reject_rr_seconds,
            "risk_capacity_unavailable": self._exec_reject_margin_seconds,
            "position_conflict": self._exec_reject_position_seconds,
        }
        normalized_reject_symbol = normalize_symbol(symbol)
        for reject_reason, seconds in reject_reason_cooldown.items():
            reject_key = f"{normalized_reject_symbol}:{reason_key}:{reject_reason}"
            last_ts = self._execution_reject_cooldown_ts.get(reject_key)
            if last_ts is None:
                continue
            remaining = seconds - (now_epoch - float(last_ts))
            if remaining > 0:
                log_throttled(
                    self._logger,
                    f"exec_reject_cooldown_active_{normalized_reject_symbol}_{reason_key}_{reject_reason}",
                    "EXEC_REJECT_COOLDOWN_ACTIVE symbol=%s reason=%s seconds_remaining=%.2f trace_id=%s",
                    normalized_reject_symbol,
                    reject_reason,
                    remaining,
                    trace_id,
                    interval_sec=15.0,
                    level=logging.INFO,
                )
                return SignalExecutionResult(
                    False,
                    f"{reject_reason}_reject_cooldown",
                    details={"broker_attempted": False},
                )
        return None

    @staticmethod
    def _deterministic_execution_reject_reason(reason: object) -> str | None:
        normalized = str(reason or "").strip().lower()
        if any(
            marker in normalized
            for marker in (
                "entry_rr_below_floor",
                "net reward-risk insufficient",
                "net_rr_insufficient",
            )
        ):
            return "entry_rr_below_floor"
        if any(
            marker in normalized
            for marker in (
                "no_qty_after_risk",
                "insufficient_margin",
                "margin needed=",
                "margin_no_qty",
                "available_balance_unavailable",
                "no_affordable_execution_candidate",
            )
        ):
            return "risk_capacity_unavailable"
        if any(
            marker in normalized
            for marker in ("single_position_gate", "open_position_exists")
        ):
            return "position_conflict"
        return None

    def _mark_deterministic_execution_reject_cooldown(
        self,
        *,
        symbol: str,
        reason_key: str,
        reason: object,
        now_epoch: float,
        broker_attempted: bool,
    ) -> str | None:
        if broker_attempted:
            return None
        reject_reason = self._deterministic_execution_reject_reason(reason)
        if reject_reason is None:
            return None
        reject_key = f"{normalize_symbol(symbol)}:{reason_key}:{reject_reason}"
        self._execution_reject_cooldown_ts[reject_key] = now_epoch
        return reject_reason

    def _candidate_replacement_contract_guard(
        self,
        *,
        original_symbol: str,
        selected_symbol: str,
        original_trade_price: float,
        candidate_trade_price: float,
    ) -> tuple[str | None, dict[str, object]]:
        """Apply the same static contract restrictions before and after ranking.

        The final readiness and order-preflight checks remain mandatory and
        are never replaced by this static eligibility check.
        """
        original_symbol = normalize_symbol(original_symbol)
        selected_symbol = normalize_symbol(selected_symbol)
        allow_replace = _env_flag("ALLOW_CANDIDATE_REPLACEMENT", default=True)
        strict_replace = _env_flag("STRICT_CANDIDATE_REPLACEMENT", default=True)
        max_strike_dist = float(
            os.getenv(
                "MAX_REPLACEMENT_STRIKE_DISTANCE",
                os.getenv("CANDIDATE_REPLACEMENT_MAX_STRIKE_DISTANCE", "50"),
            )
            or "50"
        )
        max_premium_pct = float(
            os.getenv(
                "MAX_REPLACEMENT_PREMIUM_DEVIATION_PCT",
                os.getenv("CANDIDATE_REPLACEMENT_MAX_PREMIUM_PCT", "35"),
            )
            or "35"
        )
        policy: dict[str, object] = {
            "allow_candidate_replacement": allow_replace,
            "strict_candidate_replacement": strict_replace,
            "max_replacement_strike_distance": max_strike_dist,
            "max_replacement_premium_deviation_pct": max_premium_pct,
        }
        if original_symbol == selected_symbol:
            return None, policy
        if not allow_replace:
            return "config_disabled", policy

        orig_side = self._contract_side_from_symbol(original_symbol)
        new_side = self._contract_side_from_symbol(selected_symbol)
        if orig_side not in {"CE", "PE"} or new_side not in {"CE", "PE"}:
            return "side_unverified", policy
        if orig_side != new_side:
            return "side_mismatch", policy

        def expiry_key(symbol: str) -> str | None:
            normalized = normalize_symbol(symbol).split(":", 1)[-1]
            side = self._contract_side_from_symbol(normalized)
            strike = self._extract_strike_from_symbol(normalized)
            if side in {"CE", "PE"} and strike is not None:
                suffix = f"{int(strike)}{side}"
                if normalized.endswith(suffix):
                    return normalized[: -len(suffix)]
            match = re.search(
                r"NIFTY(\d{1,2}[A-Z]{3})\d{4,5}(CE|PE)$",
                normalized,
            )
            return match.group(1) if match else None

        expiry_reason = _strict_replacement_expiry_block_reason(
            expiry_key(original_symbol),
            expiry_key(selected_symbol),
            strict=strict_replace,
        )
        if expiry_reason is not None:
            return expiry_reason, policy

        orig_strike = self._extract_strike_from_symbol(original_symbol)
        new_strike = self._extract_strike_from_symbol(selected_symbol)
        if orig_strike is None or new_strike is None:
            return "strike_unverified", policy
        if abs(float(new_strike) - float(orig_strike)) > max_strike_dist:
            return "strike_jump", policy
        # A cheaper adjacent contract is not inherently lower quality.
        # Its own executable quote, stop geometry, net R:R and cost-inclusive
        # one-lot risk are independently checked by the candidate selector,
        # affordability gate and final broker preflight. Keep the premium
        # deviation guard for more expensive replacements.
        if (
            original_trade_price > 0.0
            and candidate_trade_price > original_trade_price
            and (candidate_trade_price - original_trade_price)
            / original_trade_price
            * 100.0
            > max_premium_pct
        ):
            return "premium_jump", policy

        active_symbols = {
            normalize_symbol(str(item))
            for item in (getattr(self, "_active_option_symbols", set()) or set())
        }
        active_symbols.update(
            normalize_symbol(str(item))
            for item in (getattr(self, "_active_basket_all_symbols", set()) or set())
        )
        active_symbols.update(
            normalize_symbol(str(item))
            for item in (
                getattr(self, "_active_basket_token_by_symbol", {}) or {}
            ).keys()
        )
        if active_symbols and selected_symbol not in active_symbols:
            return "not_in_active_basket", policy
        return None, policy

    def _select_capital_eligible_candidate(
        self,
        *,
        ranked_candidates: Sequence[Any],
        candidate_snapshots: Sequence[Mapping[str, Any]],
        is_live_mode: bool,
        trace_id: str | None,
        preferred_symbol: str | None = None,
        preferred_entry_price: float | None = None,
        preferred_stop_loss: float | None = None,
        preferred_stop_is_absolute: bool = False,
    ) -> tuple[Any | None, dict[str, dict[str, object]]]:
        """Evaluate each ranked same-side candidate independently, then select.

        Default LIVE keeps an eligible preferred/ATM contract. Alternatives are
        ranked only after that preferred contract fails, unless the opt-in
        universe-ranking switch is enabled.
        """
        snapshots_by_symbol = {
            normalize_symbol(str(snapshot.get("symbol") or "")): snapshot
            for snapshot in candidate_snapshots
            if snapshot.get("symbol")
        }
        decisions: dict[str, dict[str, object]] = {}
        fallback_balance = getattr(
            getattr(self, "_risk_manager", None), "available_balance", None
        )
        preferred = normalize_symbol(str(preferred_symbol or ""))
        ordered_candidates = list(ranked_candidates)
        if preferred:
            ordered_candidates.sort(
                key=lambda ranked: normalize_symbol(str(ranked.symbol)) != preferred
            )
        # Default LIVE does not rank alternatives while the preferred/ATM
        # contract is still independently eligible. Fallback ranking starts
        # only after that preferred contract fails a binding check, unless
        # the operator explicitly enables universe ranking.
        if (
            is_live_mode
            and preferred
            and not _env_flag("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", False)
            and self._selected_atm_binding_eligible(preferred)
        ):
            ordered_candidates = [
                ranked
                for ranked in ordered_candidates
                if normalize_symbol(str(ranked.symbol)) == preferred
            ]

        # Refresh realised P&L once for the entire materialised candidate batch.
        # Reusing this RiskManager snapshot prevents both stale prefilters and
        # repeated broker-diagnostic refreshes for ranked fallback contracts.
        risk_snapshot = None
        risk_manager = getattr(
            getattr(self, "_order_manager", None), "_risk_manager", None
        )
        snapshot_reader = getattr(risk_manager, "snapshot", None)
        has_materialized_plan = (
            preferred_entry_price is not None
            or preferred_stop_loss is not None
            or any(
                getattr(ranked, "entry_price", None) is not None
                or getattr(ranked, "stop_loss", None) is not None
                for ranked in ordered_candidates
            )
        )
        if is_live_mode and has_materialized_plan and callable(snapshot_reader):
            try:
                risk_snapshot = snapshot_reader()
                if risk_snapshot is None:
                    risk_snapshot = object()
            except Exception:
                # A missing authoritative risk read blocks planned candidates.
                # Never silently fall back to switches that may lag broker P&L.
                risk_snapshot = object()
                self._logger.warning(
                    "CANDIDATE_RISK_SNAPSHOT_UNAVAILABLE trace_id=%s",
                    trace_id,
                )

        for ranked in ordered_candidates:
            ranked_symbol = normalize_symbol(str(ranked.symbol))
            if is_live_mode and preferred and ranked_symbol != preferred:
                replacement_blocker, replacement_policy = (
                    self._candidate_replacement_contract_guard(
                        original_symbol=preferred,
                        selected_symbol=ranked_symbol,
                        original_trade_price=float(preferred_entry_price or 0.0),
                        candidate_trade_price=float(
                            getattr(ranked, "entry_price", 0.0) or 0.0
                        ),
                    )
                )
                if replacement_blocker is not None:
                    decisions[ranked_symbol] = {
                        "symbol": ranked_symbol,
                        "original_symbol": preferred,
                        "reason": "replacement_not_permitted",
                        "replacement_blocker": replacement_blocker,
                        "original_trade_price": float(preferred_entry_price or 0.0),
                        "candidate_trade_price": float(
                            getattr(ranked, "entry_price", 0.0) or 0.0
                        ),
                        "execution_min_option_premium": getattr(
                            getattr(self, "_trade_candidate_selector", None),
                            "min_option_premium",
                            None,
                        ),
                        "trace_id": trace_id,
                        **replacement_policy,
                    }
                    self._logger.info(
                        "CANDIDATE_REPLACEMENT_PREFILTER_BLOCKED original_symbol=%s selected_symbol=%s reason=%s trace_id=%s",
                        preferred,
                        ranked_symbol,
                        replacement_blocker,
                        trace_id,
                        extra={
                            "event": "CANDIDATE_REPLACEMENT_PREFILTER_BLOCKED",
                            **decisions[ranked_symbol],
                        },
                    )
                    continue
            ready_before = self._is_symbol_execution_ready(ranked_symbol)
            ready_after = bool(
                ready_before
                or (
                    is_live_mode
                    and self._ensure_symbol_execution_ready_for_order(
                        ranked_symbol, trace_id=trace_id
                    )
                )
            )
            if not ready_after:
                decisions[ranked_symbol] = {
                    "symbol": ranked_symbol,
                    "reason": "execution_not_ready",
                    "execution_ready_before": bool(ready_before),
                    "execution_ready_after": False,
                }
                continue
            if not is_live_mode:
                decisions[ranked_symbol] = {
                    "symbol": ranked_symbol,
                    "reason": "capacity_not_required",
                    "execution_ready_before": bool(ready_before),
                    "execution_ready_after": True,
                }
                return ranked, decisions

            capacity = evaluate_minimum_lot_affordability(
                symbol=ranked_symbol,
                quote=snapshots_by_symbol.get(ranked_symbol),
                order_manager=getattr(self, "_order_manager", None),
                data_hub=getattr(self, "_data_hub", None),
                fallback_balance=fallback_balance,
                risk_snapshot=risk_snapshot,
                plan_entry_price=(
                    preferred_entry_price
                    if ranked_symbol == preferred
                    else getattr(ranked, "entry_price", None)
                ),
                plan_stop_loss=(
                    preferred_stop_loss
                    if ranked_symbol == preferred
                    else getattr(ranked, "stop_loss", None)
                ),
                plan_stop_is_absolute=(
                    ranked_symbol == preferred and preferred_stop_is_absolute
                ),
            )
            capacity_details = capacity.to_dict()
            capacity_details.update(
                {
                    "execution_ready_before": bool(ready_before),
                    "execution_ready_after": True,
                    "trace_id": trace_id,
                }
            )
            decisions[ranked_symbol] = capacity_details
            self._logger.info(
                "CANDIDATE_CAPACITY_DECISION symbol=%s affordable=%s "
                "determinate=%s reason=%s capacity_blocker=%s "
                "cash_required=%s executable_capacity=%s "
                "plan_cost_inclusive_risk=%s "
                "plan_stop_limit_cost_inclusive_risk=%s "
                "effective_risk_budget=%s remaining_daily_risk_budget=%s "
                "cash_shortfall=%s plan_risk_shortfall=%s trace_id=%s",
                ranked_symbol,
                capacity.affordable,
                capacity.determinate,
                capacity.reason,
                capacity.capacity_blocker,
                capacity.required,
                capacity.executable_capacity,
                capacity.plan_cost_inclusive_risk,
                capacity.plan_stop_limit_cost_inclusive_risk,
                capacity.effective_one_lot_risk_budget,
                capacity.remaining_daily_risk_budget,
                capacity.cash_shortfall,
                capacity.plan_risk_shortfall,
                trace_id,
                extra={
                    "event": "CANDIDATE_CAPACITY_DECISION",
                    **capacity_details,
                },
            )
            if capacity.determinate and capacity.affordable:
                return ranked, decisions
        if is_live_mode and any(
            decision.get("capacity_blocker") in {"cash", "risk"}
            for decision in decisions.values()
        ):
            self._capital_block_counter = (
                int(getattr(self, "_capital_block_counter", 0) or 0) + 1
            )
        return None, decisions

    def get_runtime_readiness_snapshot(self) -> dict[str, object]:
        """Return runtime readiness snapshot. Args: none. Returns: readiness map. Raises: none."""
        return {
            "startup_ready": self._runtime_startup_ready,
            "data_hard_ready": self._runtime_data_hard_ready,
            "evaluation_ready": self._runtime_evaluation_ready,
            "evaluation_alive": bool(
                (self.get_entry_eval_lifecycle_snapshot() or {}).get("evaluation_alive")
            ),
            "live_orders_armed": self._runtime_live_orders_armed,
            "reason": self._runtime_readiness_reason,
            "selected_ce": self._active_selected_ce,
            "selected_pe": self._active_selected_pe,
            "atm_strike": self._active_atm_strike,
            "option_count": len(self._active_option_symbols),
            "runner_state": str(self._runner_state),
        }

    async def _prepare_signal_for_handling(
        self,
        signal: Signal,
        price: float,
        trace_id: str | None,
    ) -> tuple[Signal | None, str | None]:
        """Prepare signal metadata pre-sync handler. Args: signal, price, trace_id. Returns: prepared signal + block reason. Raises: none."""
        del price
        mode_snapshot = self._resolve_execution_mode_snapshot()
        is_live_mode = bool(mode_snapshot.is_live_mode)
        if not is_live_mode:
            return signal, None
        runtime_ready = bool(getattr(self, "_runtime_data_hard_ready", False))
        if is_live_mode and not runtime_ready:
            return None, str(
                getattr(self, "_runtime_readiness_reason", None)
                or "startup_pipeline_not_ready"
            )
        original_symbol = signal.symbol
        metadata = dict(signal.metadata or {})
        option_side = infer_option_side(signal.symbol, metadata)
        is_directional_option = option_side in {"CE", "PE"}
        if not is_directional_option:
            return dataclasses.replace(signal, metadata=metadata), None
        underlying = self._extract_underlying(signal.symbol) or "NIFTY"
        if underlying in {"NFO", "NSE", ""}:
            underlying = "NIFTY"
        atm_seed = (
            metadata.get("atm_strike")
            or self._extract_strike_from_symbol(signal.symbol)
            or self._active_atm_strike
        )
        atm_strike = int(atm_seed) if atm_seed else None
        candidate_snapshots_obj = metadata.get("candidate_snapshots")
        needs_prebuild = (
            is_live_mode
            and is_directional_option
            and (
                not isinstance(candidate_snapshots_obj, list)
                or len(candidate_snapshots_obj) <= 1
            )
        )
        if needs_prebuild:
            prepared = await self._prepare_execution_candidate_basket_async(
                signal=signal,
                metadata=metadata,
                underlying=underlying,
                option_side=cast(Literal["CE", "PE"], option_side),
                atm_strike=atm_strike,
                trace_id=trace_id,
            )
            metadata["candidate_preparation_attempted"] = True
            metadata["candidate_preparation_source"] = "async_prepared"
            metadata["candidate_preparation_total"] = len(prepared)
            candidate_snapshots_obj = metadata.get("candidate_snapshots")
        if not isinstance(candidate_snapshots_obj, list):
            fallback_candidate = self._build_single_candidate_from_signal(
                signal=signal,
                metadata=metadata,
                option_side=cast(Literal["CE", "PE"], option_side),
            )
            if fallback_candidate is not None:
                metadata["candidate_snapshots"] = [fallback_candidate]
                metadata.setdefault(
                    "atm_strike", int(fallback_candidate.get("atm_strike") or 0)
                )
                self._logger.info(
                    "CANDIDATE_FALLBACK_FROM_SIGNAL_USED symbol=%s",
                    signal.symbol,
                    extra={
                        "event": "CANDIDATE_FALLBACK_FROM_SIGNAL_USED",
                        "symbol": signal.symbol,
                    },
                )
                return dataclasses.replace(signal, metadata=metadata), None
            built, refresh_pending = await self.build_candidate_snapshots_async(
                direction_bias=cast(Literal["CE", "PE"], option_side),
                atm_strike=atm_strike or 0,
                underlying=underlying,
            )
            if refresh_pending or not built:
                fallback_candidate = self._build_single_candidate_from_signal(
                    signal=signal,
                    metadata=metadata,
                    option_side=cast(Literal["CE", "PE"], option_side),
                )
                if fallback_candidate is not None:
                    metadata["candidate_snapshots"] = [fallback_candidate]
                    metadata.setdefault(
                        "atm_strike", int(fallback_candidate.get("atm_strike") or 0)
                    )
                    self._logger.info(
                        "CANDIDATE_FALLBACK_FROM_SIGNAL_USED_AFTER_REFRESH_PENDING symbol=%s",
                        original_symbol,
                        extra={
                            "event": "CANDIDATE_FALLBACK_FROM_SIGNAL_USED_AFTER_REFRESH_PENDING",
                            "symbol": signal.symbol,
                        },
                    )
                    return dataclasses.replace(signal, metadata=metadata), None
            if refresh_pending:
                fallback_candidate = self._build_single_candidate_from_signal(
                    signal=signal,
                    metadata=metadata,
                    option_side=cast(Literal["CE", "PE"], option_side),
                )
                if fallback_candidate is not None:
                    fallback_candidate["source"] = "refresh_pending_fallback"
                    fallback_candidate["candidate_selected"] = True
                    fallback_candidate["is_selected_option"] = True
                    metadata["candidate_snapshots"] = [fallback_candidate]
                    metadata.setdefault(
                        "atm_strike", int(fallback_candidate.get("atm_strike") or 0)
                    )
                    return dataclasses.replace(signal, metadata=metadata), None
                return None, "candidate_refresh_pending"
            if not built:
                return None, "missing_candidate_snapshots"
            metadata["candidate_snapshots"] = built
            if not metadata.get("atm_strike"):
                for snap in built:
                    if isinstance(snap, dict) and snap.get("atm_strike"):
                        metadata["atm_strike"] = int(snap["atm_strike"])
                        break
        if not metadata.get("candidate_snapshots"):
            return None, "missing_candidate_snapshots"
        return dataclasses.replace(signal, metadata=metadata), None

    def _resolve_execution_mode_snapshot(self) -> ExecutionModeSnapshot:
        def _env_truthy(name: str) -> bool:
            return str(os.getenv(name, "false")).strip().lower() in {
                "1",
                "true",
                "yes",
                "y",
                "on",
            }

        mode_source = getattr(self._order_manager, "is_live_mode", None)
        order_manager_live: bool | None = None
        if callable(mode_source):
            try:
                order_manager_live = bool(mode_source())
            except Exception:
                order_manager_live = False
        mode = str(os.getenv("EXECUTION_MODE", "SHADOW")).strip().upper()
        if "ENABLE_LIVE_TRADING" in os.environ:
            env_live_enabled = _env_truthy("ENABLE_LIVE_TRADING")
        else:
            env_live_enabled = _env_truthy("ENABLE_LIVE")
        paper_enabled = _env_truthy("PAPER__ENABLED") or _env_truthy("PAPER_MODE")
        shadow_mode_enabled = _env_truthy("SHADOW_MODE")
        is_live_mode = (
            mode == "LIVE"
            and env_live_enabled
            and not paper_enabled
            and not shadow_mode_enabled
            and (order_manager_live is not False)
        )
        return ExecutionModeSnapshot(
            mode,
            env_live_enabled,
            paper_enabled,
            shadow_mode_enabled,
            order_manager_live,
            is_live_mode,
        )

    def _build_single_candidate_from_signal(
        self,
        *,
        signal: Signal,
        metadata: Mapping[str, Any],
        option_side: Literal["CE", "PE"],
    ) -> dict[str, Any] | None:
        """Build a single candidate snapshot from signal and MDM data. Args: signal/metadata/option_side. Returns: candidate or none. Raises: none."""
        try:
            if self._market_data is None:
                return None
            get_snapshot = getattr(self._market_data, "get_symbol_snapshot", None)
            if not callable(get_snapshot):
                return None
            snapshot = get_snapshot(signal.symbol)
            ltp = (
                float(snapshot.ltp)
                if snapshot.ltp is not None and float(snapshot.ltp) > 0
                else None
            )
            if ltp is None:
                return None
            bid = (
                float(snapshot.bid)
                if snapshot.bid is not None and float(snapshot.bid) > 0
                else 0.0
            )
            ask = (
                float(snapshot.ask)
                if snapshot.ask is not None and float(snapshot.ask) > 0
                else 0.0
            )
            has_bid_ask = bid > 0 and ask > 0
            strike_match = re.search(r"(\d{5})(CE|PE)$", str(signal.symbol).upper())
            parsed_strike = (
                int(strike_match.group(1)) if strike_match is not None else 0
            )
            strike = int(
                metadata.get("strike")
                or parsed_strike
                or metadata.get("atm_strike")
                or 0
            )
            atm_strike = int(metadata.get("atm_strike") or strike)
            signal_norm = normalize_symbol(signal.symbol)
            selected_ce = normalize_symbol(
                str(metadata.get("selected_ce") or self._active_selected_ce or "")
            )
            selected_pe = normalize_symbol(
                str(metadata.get("selected_pe") or self._active_selected_pe or "")
            )
            selected_set = {item for item in (selected_ce, selected_pe) if item}
            try:
                strike_distance = (
                    abs(float(strike) - float(atm_strike))
                    if strike and atm_strike
                    else None
                )
            except (TypeError, ValueError):
                strike_distance = None
            near_threshold = float(
                os.getenv("STRATEGY_NEAR_ATM_THRESHOLD_POINTS", "100") or "100"
            )
            candidate_selected = bool(
                metadata.get("candidate_selected")
                or metadata.get("is_selected_option")
                or signal_norm in selected_set
                or (strike_distance is not None and strike_distance <= near_threshold)
            )
            spread_pct = (
                ((ask - bid) / ltp * 100.0) if has_bid_ask and ltp > 0 else None
            )
            tick_age_s = resolve_tick_age_seconds(snapshot) or 0.0
            real_ticks_raw = getattr(snapshot, "real_ticks_last_60s", None)
            real_ticks_last_60s = (
                int(real_ticks_raw) if real_ticks_raw is not None else 0
            )
            if ltp > 0 and real_ticks_last_60s < 1:
                real_ticks_last_60s = 1
            return {
                "symbol": signal.symbol,
                "side": option_side,
                "option_type": option_side,
                "strike": strike,
                "atm_strike": atm_strike,
                "ltp": ltp,
                "bid": bid,
                "ask": ask,
                "spread_pct": spread_pct,
                "tick_age_s": tick_age_s,
                "real_ticks_last_60s": real_ticks_last_60s,
                "tradable_quote": bool(snapshot.tradable_quote and has_bid_ask),
                "ltp_only_fallback": not has_bid_ask,
                "quote_quality": "bid_ask" if has_bid_ask else "ltp_only",
                "source": str(snapshot.source or "signal_snapshot"),
                "atr_option": float(metadata.get("atr", 0.0) or 0.0),
                "history_bars": int(metadata.get("history_bars", 0) or 0),
                "candidate_selected": candidate_selected,
                "is_selected_option": candidate_selected,
                "selected_ce": selected_ce,
                "selected_pe": selected_pe,
                "strike_distance_from_atm": strike_distance,
                "quote_usable_for_order_plan": bool(
                    snapshot.tradable_quote and has_bid_ask
                ),
                "effective_bars": int(
                    metadata.get("effective_bars", metadata.get("history_bars", 0)) or 0
                ),
            }
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in _build_single_candidate_from_signal: %s", exc, exc_info=exc
            )
            return None

    @staticmethod
    def _call_contract_resolver(
        fetch: Callable[..., Any], *, side: str, target_strikes: set[int]
    ) -> list[Any]:
        """Invoke resolver with compatible kwargs. Args: fetch/side/strikes. Returns: rows. Raises: none."""
        attempts = [
            {
                "underlying": "NIFTY",
                "side": side,
                "option_type": side,
                "strikes": sorted(target_strikes),
                "expiry": "nearest_weekly",
            },
            {
                "underlying": "NIFTY",
                "option_type": side,
                "strikes": sorted(target_strikes),
            },
            {"side": side, "strikes": sorted(target_strikes)},
            {"option_type": side},
            {},
        ]
        for kwargs in attempts:
            try:
                result = fetch(**kwargs)
                return list(result or [])
            except TypeError:
                continue
            except Exception:
                continue
        return []

    @staticmethod
    def _decision_research_context(
        *,
        metadata: Mapping[str, Any],
        stage: str,
        rejection_reasons: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Build provenance only from facts known at the current decision stage."""
        context: dict[str, Any] = {
            "strategy": str(
                metadata.get("strategy_name") or metadata.get("strategy") or ""
            ),
            "regime": str(metadata.get("runtime_regime") or metadata.get("regime") or ""),
            "approval_path": str(metadata.get("approval_path") or ""),
            "decision_stage": str(stage),
        }

        # Preserve decision-time facts that already exist on the strategy signal.
        # This is an observability allow-list only: it must never calculate a
        # feature, infer direction, or create a second strategy/runtime owner.
        provenance_fields = (
            "setup_id",
            "setup_structure_id",
            "setup_name",
            "strategy_key",
            "strategy_role",
            "signal_family",
            "contract_side",
            "trade_side",
            "direction_contract",
            "setup_contract",
            "confirmation_contract",
            "confirming_trigger_strategies",
            "context_confirmation_strategies",
            "context_confirmation_evidence",
            "vwap_reference_source",
            "vwap_reference_evidence",
            "vwap_signal_bar_evidence",
            "setup_invalidation_premium",
            "setup_target_premium",
            "vwap_structural_invalidation",
            "underlying_direction_bias",
            "underlying_direction_confidence",
            "context_age_seconds",
            "futures_vwap_slope",
            "futures_volume_ratio",
            "spread_pct",
            "iv_rank",
            "expiry",
            "dte",
        )
        for provenance_field in provenance_fields:
            value = metadata.get(provenance_field)
            if value not in (None, ""):
                context[provenance_field] = value
        if rejection_reasons:
            context["rejection_reasons"] = list(rejection_reasons)
        return context

    def _record_trade_decision_snapshot(
        self,
        *,
        symbol: str | None,
        direction: str | None,
        final_reason: str | None,
        candidate_count: int | None = None,
        candidate_rejects: Mapping[str, Any] | None = None,
        candidate_capacity_decisions: Mapping[str, Any] | None = None,
        selected_candidate: str | None = None,
        strategy_allowed: bool | None = None,
        risk_allowed: bool | None = None,
        order_submitted: bool = False,
        trace_id: str | None = None,
        signal_id: str | None = None,
        research_context: Mapping[str, Any] | None = None,
    ) -> None:
        """Update diagnostics and persist the decision in the existing journal."""
        try:
            snapshot = TradeDecisionSnapshot(
                timestamp=datetime.now(timezone.utc).isoformat(),
                symbol=symbol,
                direction=direction,
                final_reason=final_reason,
                live_orders_armed=bool(self._runtime_live_orders_armed),
                candidate_count=candidate_count,
                candidate_rejects=dict(candidate_rejects or {}),
                candidate_capacity_decisions={
                    str(symbol): {
                        key: decision.get(key)
                        for key in (
                            "reason",
                            "capacity_blocker",
                            "cash_affordable",
                            "plan_risk_affordable",
                            "required",
                            "executable_capacity",
                            "plan_cost_inclusive_risk",
                            "plan_stop_limit_cost_inclusive_risk",
                            "cash_shortfall",
                            "plan_risk_shortfall",
                            "effective_one_lot_risk_budget",
                            "remaining_daily_risk_budget",
                            # Preserve the actual replacement rejection in the
                            # existing journal, rather than only the generic
                            # "replacement_not_permitted" summary.
                            "replacement_blocker",
                            "original_symbol",
                            "original_trade_price",
                            "candidate_trade_price",
                            "execution_min_option_premium",
                            "max_replacement_premium_deviation_pct",
                            "max_replacement_strike_distance",
                        )
                        if key in decision
                    }
                    for symbol, decision in (candidate_capacity_decisions or {}).items()
                    if isinstance(decision, Mapping)
                },
                selected_candidate=selected_candidate,
                strategy_allowed=strategy_allowed,
                risk_allowed=risk_allowed,
                order_submitted=bool(order_submitted),
            )
            self._last_trade_decision = snapshot
            globals()["LAST_TRADE_DECISION_SNAPSHOT"] = snapshot
            recorder = getattr(self._order_manager, "record_trade_decision", None)
            if callable(recorder):
                payload = dataclasses.asdict(snapshot)
                if research_context:
                    payload["research_context"] = dict(research_context)
                if order_submitted and signal_id:
                    payload["signal_id"] = signal_id
                    payload["trade_id"] = f"TRD_{signal_id}"
                recorder(payload, trace_id=trace_id)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never block trading
            self._logger.debug(
                "TRADE_DECISION_SNAPSHOT_UPDATE_FAILED error_type=%s",
                type(exc).__name__,
            )

    @property
    def last_trade_decision(self) -> TradeDecisionSnapshot | None:
        return self._last_trade_decision

    def _reject_signal_execution(
        self,
        *,
        symbol: str,
        trace_id: str,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> SignalExecutionResult:
        """Log and return rejection. Args: symbol/trace_id/reason/details. Returns: result. Raises: none."""
        payload = dict(details or {})
        payload.setdefault("broker_attempted", False)
        result = SignalExecutionResult(False, reason, details=payload)
        self._emit_signal_execution_result(
            symbol=symbol,
            trace_id=trace_id,
            result=result,
            broker_attempted=False,
        )
        self._record_trade_decision_snapshot(
            symbol=symbol,
            direction=str(payload.get("direction") or payload.get("option_side") or "")
            or None,
            final_reason=reason,
            candidate_count=(
                payload.get("candidate_total")
                if isinstance(payload.get("candidate_total"), int)
                else None
            ),
            candidate_rejects=(
                payload.get("candidate_rejects")
                if isinstance(payload.get("candidate_rejects"), Mapping)
                else None
            ),
            candidate_capacity_decisions=(
                payload.get("candidate_capacity_decisions")
                if isinstance(payload.get("candidate_capacity_decisions"), Mapping)
                else None
            ),
            selected_candidate=str(payload.get("selected_candidate") or "") or None,
            strategy_allowed=False,
            risk_allowed=None,
            order_submitted=False,
            trace_id=trace_id,
            research_context=(
                payload.get("research_context")
                if isinstance(payload.get("research_context"), Mapping)
                else None
            ),
        )
        if reason == "candidate_refresh_pending" and not bool(
            payload.get("event_loop_active", False)
        ):
            self._logger.info(
                "SIGNAL_DROPPED_CANDIDATE_REFRESH_PENDING symbol=%s trace_id=%s reason=%s",
                symbol,
                trace_id,
                str(payload.get("reason") or "candidate_snapshot_refresh_pending"),
                extra={
                    "event": "SIGNAL_DROPPED_CANDIDATE_REFRESH_PENDING",
                    "symbol": symbol,
                    "signal_id": trace_id,
                    "reason": str(
                        payload.get("reason") or "candidate_snapshot_refresh_pending"
                    ),
                },
            )
        return result

    def _emit_signal_execution_result(
        self,
        *,
        symbol: str,
        trace_id: str,
        result: SignalExecutionResult,
        broker_attempted: bool | None = None,
    ) -> bool:
        """Emit one unthrottled terminal event for a generated candidate trace."""
        terminal_ids = getattr(self, "_terminal_signal_trace_ids", None)
        if not isinstance(terminal_ids, dict):
            terminal_ids = {}
            self._terminal_signal_trace_ids = terminal_ids
        lock = getattr(self, "_terminal_signal_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._terminal_signal_lock = lock
        trace_key = (
            str(trace_id)
            if trace_id
            else f"{symbol}:untracked:{time_module.monotonic_ns()}"
        )
        with lock:
            if trace_key in terminal_ids:
                return False
            if len(terminal_ids) >= 4096:
                terminal_ids.pop(next(iter(terminal_ids)))
            terminal_ids[trace_key] = time.time()

        details = dict(result.details or {})
        attempted = (
            bool(broker_attempted)
            if broker_attempted is not None
            else bool(details.get("broker_attempted", result.accepted))
        )
        details["broker_attempted"] = attempted
        if not result.accepted:
            self._latest_execution_rejection = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol": str(symbol),
                "reason": str(result.reason),
                "trace_id": str(trace_id) if trace_id else None,
                "broker_attempted": attempted,
            }
        self._logger.info(
            "SIGNAL_EXECUTION_RESULT symbol=%s accepted=%s reason=%s order_id=%s "
            "trace_id=%s broker_attempted=%s",
            symbol,
            result.accepted,
            result.reason,
            result.order_id,
            trace_id,
            attempted,
            extra={
                **details,
                "event": "SIGNAL_EXECUTION_RESULT",
                "symbol": symbol,
                "accepted": result.accepted,
                "reason": result.reason,
                "order_id": result.order_id,
                "trace_id": trace_id,
                "broker_attempted": attempted,
                "bypass_filters": True,
            },
        )
        return True

    def _directional_dedup_key(
        self, *, underlying: str, option_side: str, reason: str
    ) -> str:
        return f"{underlying}:{option_side}:{reason}"

    def _directional_dedup_key_from_parts(
        self, *, underlying: str, option_side: str, reason: str
    ) -> str:
        return self._directional_dedup_key(
            underlying=underlying, option_side=option_side, reason=reason
        )

    @staticmethod
    def _reason_order_cooldown_key(
        *, underlying: str, reason_key: str, option_side: str | None
    ) -> str:
        """Return the reason cooldown key while preserving legacy non-option behavior."""

        side = str(option_side or "").upper()
        if side in {"CE", "PE"}:
            return f"{underlying}:{side}:{reason_key}"
        return f"{underlying}:{reason_key}"

    def _mark_directional_dedup_submitted(
        self, *, underlying: str, option_side: str, reason: str, order_id: str
    ) -> None:
        key = self._directional_dedup_key_from_parts(
            underlying=underlying, option_side=option_side, reason=reason
        )
        prev = self._signal_attempt_debounce_state.get(key) or {}
        self._signal_attempt_debounce_state[key] = {
            **prev,
            "status": "submitted",
            "order_id": order_id,
            "submitted_ts": time.time(),
        }

    def _mark_directional_dedup_uncertain(
        self,
        *,
        underlying: str,
        option_side: str,
        reason: str,
        trace_id: str | None,
        ttl_s: float | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        key = self._directional_dedup_key_from_parts(
            underlying=underlying, option_side=option_side, reason=reason
        )
        now_ts = time.time()
        ttl_value = float(ttl_s if ttl_s is not None else 30.0)
        prev = self._signal_attempt_debounce_state.get(key) or {}
        self._signal_attempt_debounce_state[key] = {
            **prev,
            "status": "uncertain",
            "ts": now_ts,
            "expires_at": now_ts + max(1.0, ttl_value),
            "trace_id": trace_id,
            "reason": reason,
            "details": dict(details or {}),
        }

    def _mark_directional_dedup_failed(
        self, *, underlying: str, option_side: str, reason: str
    ) -> None:
        key = self._directional_dedup_key_from_parts(
            underlying=underlying, option_side=option_side, reason=reason
        )
        state = self._signal_attempt_debounce_state.get(key)
        if isinstance(state, dict):
            state["status"] = "failed"
            self._signal_attempt_debounce_state.pop(key, None)

    def _resolve_candidate_contracts(
        self, *, side: str, target_strikes: set[int]
    ) -> list[tuple[str, int]]:
        """Args: side and strikes. Returns: symbol/strike list. Raises: none."""
        # SSOT first: the active contract basket already holds the exact
        # selected/near-ATM CE/PE symbols (with tokens) that we subscribe and
        # trade. Resolving from it directly avoids the resolver_empty path when
        # the external contract sources are unpopulated.
        active_syms = getattr(self, "_active_option_symbols", set()) or set()
        if active_syms:
            basket_selected: list[tuple[str, int]] = []
            for sym in active_syms:
                norm = enforce_canonical(normalize_symbol(str(sym)))
                if not norm.endswith(side):
                    continue
                strike = extract_symbol_strike(norm)
                if strike is None or strike not in target_strikes:
                    continue
                basket_selected.append((norm, int(strike)))
            if basket_selected:
                self._logger.info(
                    "CANDIDATE_RESOLVER_USED source=active_contract_basket count=%s",
                    len(basket_selected),
                    extra={
                        "event": "CANDIDATE_RESOLVER_USED",
                        "source": "active_contract_basket",
                        "count": len(basket_selected),
                    },
                )
                return basket_selected
        sources = [
            (
                "OptionsContractStore",
                getattr(self, "_options_contract_store", None)
                or getattr(self, "_contract_store", None),
            ),
            ("InstrumentManager", getattr(self, "_instrument_manager", None)),
            ("ContractSelector", getattr(self, "_contract_selector", None)),
        ]
        methods = (
            "get_atm_window",
            "get_contracts",
            "select_atm_contracts",
            "get_nearest_weekly_options",
        )
        for source_name, source in sources:
            if source is None:
                continue
            for method in methods:
                fetch = getattr(source, method, None)
                if not callable(fetch):
                    continue
                rows = self._call_contract_resolver(
                    fetch, side=side, target_strikes=target_strikes
                )
                if not rows:
                    continue
                selected: list[tuple[str, int]] = []
                for row in rows:
                    row_mapping: Mapping[str, Any]
                    if isinstance(row, Mapping):
                        row_mapping = row
                    elif hasattr(row, "__dict__"):
                        row_mapping = cast(Mapping[str, Any], vars(row))
                    else:
                        continue
                    option_type = str(row_mapping.get("option_type") or "").upper()
                    tradingsymbol = str(row_mapping.get("tradingsymbol") or "").upper()
                    if option_type not in {"CE", "PE"}:
                        if tradingsymbol.endswith("CE"):
                            option_type = "CE"
                        elif tradingsymbol.endswith("PE"):
                            option_type = "PE"
                    if option_type not in {"CE", "PE"}:
                        continue
                    try:
                        strike = int(float(row_mapping.get("strike") or 0))
                    except (TypeError, ValueError):
                        continue
                    exchange = str(row_mapping.get("exchange") or "NFO").upper()
                    expiry = str(row_mapping.get("expiry") or "").upper()
                    if (
                        option_type != side
                        or strike not in target_strikes
                        or not tradingsymbol
                        or not expiry
                        or re.search(r"\d{1,2}[A-Z]{3}", tradingsymbol) is None
                    ):
                        continue
                    selected.append((f"{exchange}:{tradingsymbol}", strike))
                if selected:
                    self._logger.info(
                        "CANDIDATE_RESOLVER_USED source=%s count=%s",
                        source_name,
                        len(selected),
                        extra={
                            "event": "CANDIDATE_RESOLVER_USED",
                            "source": source_name,
                            "count": len(selected),
                        },
                    )
                    return selected
        selected = []
        tracked = []
        tracked_fn = getattr(self._market_data, "tracked_snapshot", None)
        if callable(tracked_fn):
            tracked = [str(sym) for sym in tracked_fn()]
        for sym in tracked:
            norm = enforce_canonical(normalize_symbol(sym))
            if not norm.startswith("NFO:NIFTY") or not norm.endswith(side):
                continue
            match = re.search(r"^NFO:NIFTY\d{1,2}[A-Z]{3}(\d{5})(CE|PE)$", norm)
            if match is None:
                continue
            strike = int(match.group(1))
            if strike in target_strikes:
                selected.append((norm, strike))
        self._logger.info(
            "CANDIDATE_RESOLVER_FALLBACK source=tracked_symbols reason=resolver_unavailable count=%s",
            len(selected),
            extra={
                "event": "CANDIDATE_RESOLVER_FALLBACK",
                "source": "tracked_symbols",
                "reason": "resolver_unavailable",
                "count": len(selected),
            },
        )
        if not selected:
            self._logger.warning(
                "CANDIDATE_SNAPSHOT_BUILD_FAILED reason=resolver_empty",
                extra={
                    "event": "CANDIDATE_SNAPSHOT_BUILD_FAILED",
                    "reason": "resolver_empty",
                },
            )
        return selected

    # ==================== STATE & PERSISTENCE ====================

    def attach_persistent_state(self, manager: "PersistentStateManager") -> None:
        """Attach persistent state manager used for trade recovery."""
        self._logger.debug(
            "Entered attach_persistent_state",
            extra={"event": "runner_attach_persistent"},
        )
        self._persistent_state = manager

    def restore_trades(
        self, trades: Iterable["TradeDict | Mapping[str, object]"]
    ) -> None:
        """Restore trade history from persisted *trades* payloads."""
        self._logger.debug(
            "Entered restore_trades",
            extra={"event": "runner_restore_trades"},
        )

        restored = 0
        for trade in trades:
            if not isinstance(trade, Mapping):
                continue

            symbol_raw = trade.get("symbol") or trade.get("instrument")
            symbol = str(symbol_raw or "").strip().upper()
            if not symbol:
                continue

            timestamp = datetime.now(timezone.utc)
            raw_ts = trade.get("timestamp")

            if isinstance(raw_ts, datetime):
                ts_value = raw_ts
                if ts_value.tzinfo is None:
                    timestamp = ts_value.replace(tzinfo=timezone.utc)
                else:
                    timestamp = ts_value.astimezone(timezone.utc)
            elif isinstance(raw_ts, str):
                try:
                    parsed = datetime.fromisoformat(raw_ts)
                except ValueError:
                    parsed = timestamp

                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)

                timestamp = parsed.astimezone(timezone.utc)

            action = str(trade.get("action") or trade.get("side") or "").upper()
            quantity = _extract_int(trade, "quantity")
            price_value = _extract_float(trade, "price")
            price = price_value if price_value is not None else 0.0
            status = str(trade.get("status") or "").upper()

            if not action or quantity == 0 or price <= 0.0 or not status:
                continue

            reason = trade.get("reason")
            order_id = trade.get("order_id") or trade.get("orderId")

            record = TradeRecord(
                timestamp=timestamp,
                action=action,
                quantity=quantity,
                price=price,
                status=status,
                reason=str(reason) if reason is not None else None,
                order_id=str(order_id) if order_id is not None else None,
            )

            with self._lock:
                state = self._symbol_state.get(symbol)
                if state is None:
                    state = SymbolRuntimeState(
                        symbol=symbol,
                        history_limit=self._config.max_trade_history,
                    )
                    state.active = False
                    self._symbol_state[symbol] = state

                state.trade_history.append(record)
                if self._is_authoritative_accepted_entry_record(record):
                    state.last_trade_at = _coerce_epoch_seconds(record.timestamp)
                    state.last_order_id = record.order_id
                    state.last_trade_symbol = symbol

            restored += 1

        if restored == 0:
            self._logger.info(
                "Condition met: restore_trades_empty",
                extra={"event": "runner_restore_trades_empty"},
            )
        else:
            self._logger.info(
                "Condition met: restore_trades_applied",
                extra={"event": "runner_restore_trades", "count": restored},
            )

    def get_status(self) -> dict[str, Any]:
        """Return current runner status including symbol level state."""
        manager_observability: dict[str, Any] = {}
        manager = getattr(self, "_strategy_manager", None)
        getter = getattr(manager, "get_signal_observability_snapshot", None)
        if callable(getter):
            with suppress(Exception):
                manager_observability = dict(getter(reset_window=False) or {})
        lifecycle = SETUP_LIFECYCLE.snapshot()
        last_trigger_age = (
            lifecycle.get("last_transition_age_sec", {}) or {}
        ).get(SetupStage.TRIGGER_QUALIFIED.value)
        with self._lock:
            symbols = {
                symbol: state.snapshot() for symbol, state in self._symbol_state.items()
            }
            status = {
                "running": self._running,
                "trading_paused": self._trading_paused,
                "runner_state": str(self._runner_state),
                "active_symbols": sorted(self._active_symbols),
                "symbols": symbols,
                "candidate_generated_count": getattr(
                    self, "_candidate_total_count", getattr(self, "_candidate_counter", 0)
                ),
                "approved_candidate_count": getattr(
                    self, "_structural_approved_total_count",
                    getattr(self, "_structural_approved_counter", 0)
                ),
                "candidate_generated_window_count": getattr(self, "_candidate_counter", 0),
                "approved_candidate_window_count": getattr(
                    self, "_structural_approved_counter", 0
                ),
                "setup_lifecycle": lifecycle,
                "last_trigger_qualified_age_sec": last_trigger_age,
                "latest_execution_rejection": getattr(
                    self, "_latest_execution_rejection", None
                ),
                "completed_strategy_evaluations_window": manager_observability.get(
                    "completed_strategy_evaluations_window", {}
                ),
                "completed_strategy_evaluations_total": manager_observability.get(
                    "completed_strategy_evaluations_total", {}
                ),
                "no_vote_reason_counts_by_strategy_window": manager_observability.get(
                    "no_vote_reason_counts_by_strategy_window", {}
                ),
                "no_vote_reason_counts_by_strategy_total": manager_observability.get(
                    "no_vote_reason_counts_by_strategy_total", {}
                ),
                "tick_count": getattr(self, "_runner_tick_counter", 0),
                "phase9_evaluation_count": getattr(self, "_phase9_eval_counter", 0),
                "legacy_activity_count": getattr(self, "_eval_counter", 0),
                "last_tick_age_sec": (
                    round(time.monotonic() - self._last_tick_seen_ts, 1)
                    if getattr(self, "_last_tick_seen_ts", 0) > 0
                    else None
                ),
                "last_eval_age_sec": (
                    round(time.monotonic() - self._last_global_eval_ts, 1)
                    if getattr(self, "_last_global_eval_ts", 0) > 0
                    else None
                ),
            }

        # ── Pipeline health (non-blocking, best-effort) ──────────────────────
        try:
            from nifty_scalper_bot.data.pipeline import (  # noqa: PLC0415
                get_dropped_candles,
                get_dropped_ticks,
                get_pipeline,
            )

            _pl = get_pipeline()
            _pl_syms = _pl.store.symbols()
            status["pipeline"] = {
                "dropped_ticks": get_dropped_ticks(),
                "dropped_candles": get_dropped_candles(),
                "candle_counts": {sym: len(_pl.store.get(sym)) for sym in _pl_syms},
                "symbols_tracked": len(_pl_syms),
                "ready_symbols": sum(
                    1 for sym in _pl_syms if _pl.candles_ready(sym, 50)
                ),
            }
        except Exception as _exc:
            status["pipeline"] = {"error": str(_exc)}

        return status

    # ==================== INTERNAL HELPERS ====================

    def _subscribe_symbol(self, symbol: str) -> None:
        """Subscribe to tick updates for a symbol."""
        normalized_symbol = normalize_symbol(symbol)
        if not hasattr(self, "_datahub_registered_symbols"):
            self._datahub_registered_symbols = set()
        if not hasattr(self, "_callbacks"):
            self._callbacks = {}
        if self._data_hub is not None:
            checker = getattr(self._data_hub, "has_tick_subscription", None)
            actually_registered = (
                bool(checker(normalized_symbol, self.on_datahub_tick))
                if callable(checker)
                else normalized_symbol in self._datahub_registered_symbols
            )
            if not actually_registered:
                self._data_hub.subscribe_ticks(symbol, self.on_datahub_tick)
            self._datahub_registered_symbols.add(normalized_symbol)
            return
        callback = self._callbacks.get(symbol)
        callback_already_registered = callback is not None
        if callback is None:

            def _callback(tick: Mapping[str, Any], sym: str = symbol) -> None:
                try:
                    # 1. Guard against empty or malformed ticks (prevents dict() TypeError)
                    if not tick:
                        return

                    # 2. Defensive copy to a mutable dictionary
                    payload = dict(tick)
                    payload["symbol"] = sym

                    # Lightweight per-tick trace id so we can follow a tick
                    # from callback → event bus → runner → evaluation → order.
                    try:
                        _trace_id = f"{sym}-{time_module.monotonic_ns()}"
                    except Exception:  # noqa: BLE001
                        _trace_id = f"{sym}-{int(time.time()*1e9)}"
                    payload.setdefault("trace_id", _trace_id)

                    # Observability: runner received tick from DataHub/MDM
                    try:
                        _price = (
                            tick.get("ltp")
                            or tick.get("last_price")
                            or tick.get("price")
                        )
                        self._logger.debug(
                            "RUNNER_CALLBACK_TICK symbol=%s trace_id=%s price=%s",
                            sym,
                            _trace_id,
                            _price,
                            extra={
                                "event": "RUNNER_CALLBACK_TICK",
                                "symbol": sym,
                                "trace_id": _trace_id,
                                "price": _price,
                                "payload_keys": sorted(list(payload.keys())),
                                "published_to_event_bus": False,
                            },
                        )
                    except Exception:  # pragma: no cover - defensive
                        pass

                    # Dispatch directly to evaluation path; event-bus fanout is
                    # kept best-effort for observability compatibility.
                    self._on_tick_safe(payload)
                    publish_scheduled = False
                    try:
                        self._event_bus.publish(payload)
                        publish_scheduled = True
                    except Exception as exc:  # noqa: BLE001
                        self._logger.debug(
                            "Runner local event bus publish failed for %s: %s",
                            sym,
                            exc,
                        )
                    self._logger.debug(
                        "RUNNER_CALLBACK_DISPATCH symbol=%s mode=%s success=%s",
                        sym,
                        "direct",
                        True,
                        extra={
                            "event": "RUNNER_CALLBACK_DISPATCH",
                            "symbol": sym,
                            "trace_id": _trace_id,
                            "dispatch_mode": "direct",
                            "publish_scheduled": publish_scheduled,
                            "success": True,
                            "reason": "direct_tick_consume",
                        },
                    )
                except Exception:
                    # Capture full stack trace AND the raw tick data for senior-level debugging
                    self._logger.exception(
                        "CRITICAL: Failure in StrategyRunner._subscribe_symbol callback for %s. Raw tick: %s",
                        sym,
                        tick,
                    )
                    self._logger.debug(
                        "RUNNER_CALLBACK_DISPATCH symbol=%s mode=%s success=%s",
                        sym,
                        "direct",
                        False,
                        extra={
                            "event": "RUNNER_CALLBACK_DISPATCH",
                            "symbol": sym,
                            "dispatch_mode": "direct",
                            "publish_scheduled": False,
                            "success": False,
                            "reason": "callback_exception",
                        },
                    )

            callback = _callback
            self._callbacks[symbol] = callback

        self._safe_subscribe(
            symbol, callback, callback_already_registered=callback_already_registered
        )

    def has_datahub_subscription(self, symbol: str, token: int | None = None) -> bool:
        """Return actual DataHub-to-runner callback registration state."""
        normalized = normalize_symbol(symbol)
        registered = normalized in self._datahub_registered_symbols
        checker = getattr(self._data_hub, "has_tick_subscription", None)
        if callable(checker):
            registered = bool(checker(normalized, self.on_datahub_tick, token=token))
            if registered:
                self._datahub_registered_symbols.add(normalized)
            else:
                self._datahub_registered_symbols.discard(normalized)
        return registered

    def _safe_subscribe(
        self,
        symbol: str,
        callback: Callable[[Mapping[str, Any]], None],
        *,
        callback_already_registered: bool = False,
    ) -> None:
        """Subscribe symbol safely. Args: symbol/callback. Returns: None. Raises: None."""
        try:
            _trace_id = f"{symbol}-{time_module.monotonic_ns()}"
        except Exception:  # noqa: BLE001
            _trace_id = f"{symbol}-{int(time.time()*1e9)}"
        using_data_hub = self._data_hub is not None
        try:
            if self._data_hub is not None:
                self._data_hub.subscribe_ticks(symbol, callback)
                self._logger.info(
                    "RUNNER_SUBSCRIBE_REQUEST symbol=%s via=data_hub success=true",
                    symbol,
                    extra={
                        "event": "RUNNER_SUBSCRIBE_REQUEST",
                        "symbol": symbol,
                        "trace_id": _trace_id,
                        "using_data_hub": True,
                        "callback_registered": True,
                        "callback_already_registered": callback_already_registered,
                        "success": True,
                        "error": None,
                    },
                )
                return
            if self._legacy_tick_subscription_mode:
                self._market_data.subscribe(symbol, callback)
                self._logger.info(
                    "RUNNER_SUBSCRIBE_REQUEST symbol=%s via=market_data success=true",
                    symbol,
                    extra={
                        "event": "RUNNER_SUBSCRIBE_REQUEST",
                        "symbol": symbol,
                        "trace_id": _trace_id,
                        "using_data_hub": False,
                        "callback_registered": True,
                        "callback_already_registered": callback_already_registered,
                        "success": True,
                        "error": None,
                    },
                )
                return
            raise RuntimeError("DataHub unavailable and legacy subscription disabled")
        except Exception as exc:
            self._logger.error("SUBSCRIBE_FAIL %s: %s", symbol, exc)
            self._logger.error(
                "RUNNER_SUBSCRIBE_REQUEST symbol=%s success=false error=%s",
                symbol,
                exc,
                extra={
                    "event": "RUNNER_SUBSCRIBE_REQUEST",
                    "symbol": symbol,
                    "trace_id": _trace_id,
                    "using_data_hub": using_data_hub,
                    "callback_registered": False,
                    "callback_already_registered": callback_already_registered,
                    "success": False,
                    "error": str(exc),
                },
            )

    def _ingest_historical_bar_unlocked(self, data: dict[str, Any]) -> None:
        """Ingest one historical candle into runner state. Args: data. Returns: None. Raises: None."""
        try:
            if not is_observed_completed_row(data):
                return
            # 1. Extract + normalise timestamp
            ts = data["timestamp"]

            # BUG-ε FIX: defensive string → datetime conversion.
            # If upstream parsing silently failed (bare except: pass) ts may
            # still be a string.  ts + timedelta would then raise TypeError.
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            elif not isinstance(ts, datetime):
                try:
                    ts = datetime.fromtimestamp(float(ts), tz=timezone.utc)
                except Exception as _ts_err:
                    self._logger.error(
                        f"❌ Hydration Ingest: unparseable timestamp for "
                        f"{data.get('symbol')}: {ts!r} — {_ts_err}"
                    )
                    return

            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)

            symbol = canonical(str(data["symbol"]))
            if _should_skip_live_nifty_candle(symbol, ts):
                return
            end_ts = ts + timedelta(minutes=1)

            # 2. Construct EXACTLY matching the signature
            bar = OneMinuteBar(
                open=float(data["open"]),
                high=float(data["high"]),
                low=float(data["low"]),
                close=float(data["close"]),
                volume=int(data["volume"]),
                start=ts,
                end=end_ts,
            )

            # 3. Ingest — but never the in-progress minute. Zerodha's minute
            # history includes the current PARTIAL candle; ingesting it
            # advances last_bar_ts to the live minute, so the builder's
            # correct closed bar is then dropped as out-of-order and the
            # indicators keep the partial OHLC (seen as the every-minute
            # "Dropping out-of-order candle" warnings on 2026-07-06).
            # The live builder owns the current minute.
            if end_ts > datetime.now(timezone.utc):
                return
            # This callback receives both REST hydration and MDM's *finalized*
            # WebSocket/clock-flush candles. Historically all of them were
            # marked as backfill, so indicators advanced but LIVE candle versions
            # stayed at zero all session and the entry runner remained HYDRATION.
            # Only these MDM canonical close markers may advance live provenance;
            # REST/other historical rows remain non-live, and the completed-
            # minute/monotonicity checks above and in _ingest_bar still apply.
            is_canonical_live_close = str(data.get("source") or "").strip().lower() in {
                "ws_candle",
                "clock_flush_candle",
            }
            self._ingest_bar(symbol, bar, is_backfill=not is_canonical_live_close)

            # 4. Force Registration
            with self._lock:
                self._active_symbols.add(symbol)
                self._data_phase.setdefault(symbol, "HYDRATION")
                if symbol not in self._symbol_state:
                    self._symbol_state[symbol] = SymbolRuntimeState(
                        symbol=symbol, history_limit=2000
                    )
                self._symbol_states.setdefault(symbol, SymbolState.DISCOVERED)

        except Exception as exc:
            self._logger.error(
                f"❌ Hydration Ingest Failed for {data.get('symbol')}: {exc}"
            )

    def ingest_historical_bar(self, data: dict) -> None:
        """Public API for startup hydration ingestion. Args: data. Returns: None. Raises: None."""
        self._startup_hydrated = True
        symbol = (
            self._normalize_symbol(data.get("symbol", ""))
            if isinstance(data, dict)
            else ""
        )
        normalized = (
            normalize_history_row(
                symbol,
                data,
                source=(
                    data.get("source", "historical")
                    if isinstance(data, dict)
                    else "historical"
                ),
            )
            if symbol
            else None
        )
        if normalized is None:
            return
        try:
            self._ingest_historical_bar_unlocked(normalized)
            indicator_count = 0
            if hasattr(self._indicator_engine, "history_count"):
                indicator_count = int(self._indicator_engine.history_count(symbol))
            self._logger.debug(
                "RUNNER_BAR_INGESTED symbol=%s source=%s runner_bars=%d indicator_bars=%d",
                symbol,
                normalized.get("source"),
                len(self._symbol_history.get(symbol, [])),
                indicator_count,
            )
        except Exception as e:
            self._logger.error(
                "RUNNER_BAR_INGEST_FAILED symbol=%s error=%s",
                symbol,
                e,
                extra={
                    "event": "RUNNER_BAR_INGEST_FAILED",
                    "symbol": symbol,
                    "error": str(e),
                },
            )
            raise

    def reseed_history_from_bars(
        self,
        symbol: str,
        bars: Iterable[Mapping[str, Any]],
        source: str = "mdm_reseed",
        min_bars: int = 1,
    ) -> int:
        """Args: symbol/bars/source/min_bars. Returns: runner history count. Raises: Exception."""
        try:
            normalized_symbol = self._normalize_symbol(symbol)
            if not normalized_symbol:
                return 0
            normalized_rows: dict[datetime, dict[str, Any]] = {}
            for row in bars or ():
                normalized = normalize_history_row(
                    normalized_symbol, dict(row), source=source
                )
                if normalized is None:
                    continue
                ts_value = normalized.get("timestamp")
                if not isinstance(ts_value, datetime):
                    continue
                timestamp = ts_value.astimezone(timezone.utc).replace(microsecond=0)
                if _should_skip_live_nifty_candle(normalized_symbol, timestamp):
                    continue
                normalized_rows[timestamp] = {
                    "timestamp": timestamp,
                    "open": float(normalized["open"]),
                    "high": float(normalized["high"]),
                    "low": float(normalized["low"]),
                    "close": float(normalized["close"]),
                    "volume": int(normalized.get("volume", 0) or 0),
                }
            selected_rows = sorted(
                normalized_rows.values(), key=lambda item: item["timestamp"]
            )
            one_minute_bars: list[OneMinuteBar] = []
            for row in selected_rows:
                start_ts = row["timestamp"]
                one_minute_bars.append(
                    OneMinuteBar(
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=int(row["volume"]),
                        start=start_ts,
                        end=start_ts + timedelta(minutes=1),
                    )
                )
            with self._lock:
                # Intraday-only retention: a 1-minute scalper needs the current
                # session (~375 bars), not days of history. Cap well above a single
                # session for indicator warmup, but far below the old 2000 (≈5 days)
                # that bloated RAM on the memory-tight host. Env-tunable.
                _hist_cap = _runner_history_cap()
                self._symbol_history[normalized_symbol] = list(
                    one_minute_bars[-_hist_cap:]
                )
                if one_minute_bars:
                    self._last_bar_ts[normalized_symbol] = one_minute_bars[-1].start
                self._data_phase.setdefault(normalized_symbol, "HYDRATION")
            indicator_count = self._indicator_engine.replace_history(
                normalized_symbol,
                selected_rows,
                source=source,
                min_bars=min_bars,
            )
            target_min_bars = max(1, int(min_bars or 1))
            if indicator_count >= target_min_bars:
                self._set_symbol_hydration_state(normalized_symbol, SymbolState.READY)
                self._seed_pipeline_store(normalized_symbol)
                # Keep the canonical registry mirror, not a reverse history import.
                if hasattr(self, "_candle_engines"):
                    self._mirror_authoritative_candle_engine(normalized_symbol)
            else:
                self._set_symbol_hydration_state(
                    normalized_symbol, SymbolState.DEGRADED
                )
            runner_count = len(self._symbol_history.get(normalized_symbol, []))
            self._logger.info(
                "RUNNER_HISTORY_RESEEDED symbol=%s runner_bars=%d indicator_bars=%d min_bars=%d source=%s",
                normalized_symbol,
                runner_count,
                indicator_count,
                target_min_bars,
                source,
            )
            self._maybe_promote_pending_active_basket(source=source)
            return min(runner_count, int(indicator_count or 0))
        except Exception as e:
            self._logger.exception(
                "RUNNER_HISTORY_RESEED_FAILED symbol=%s source=%s error=%s",
                symbol,
                source,
                e,
            )
            raise

    async def safe_ingest(self, data: dict[str, Any]) -> None:
        """Synchronize hydration ingestion on event loop. Args: data. Returns: None. Raises: None."""
        self._startup_hydrated = True
        async with self._ingest_lock:
            self._ingest_historical_bar_unlocked(data)

    def mark_ready(self, symbols: list[str]) -> bool:
        """
        Public API to finalize startup hydration.
        Explicitly registers symbols and sets readiness flags.
        """
        valid_symbols: list[str] = []
        self._hydration_complete = True
        with self._lock:
            for sym in symbols:
                normalized = enforce_canonical(normalize_symbol(sym))
                # 1. Register Active (Critical for main loop)
                self._active_symbols.add(normalized)
                self._data_phase.setdefault(normalized, "HYDRATION")
                self._tracked_symbols.add(normalized)

                # 2. Ensure SymbolState exists (Critical for Strategy Context)
                if normalized not in self._symbol_state:
                    self._symbol_state[normalized] = SymbolRuntimeState(
                        symbol=normalized, history_limit=2000
                    )
                self._symbol_states.setdefault(normalized, SymbolState.DISCOVERED)
                self._set_symbol_hydration_state(normalized, SymbolState.READY)

                # 3. Initialize BarBuilder (Prevent KeyErrors in internal checks)
                if normalized not in self._bar_builders:
                    self._bar_builders[normalized] = OneMinuteBarBuilder()

                # 4. Set High-Water Mark (Prevent dropping first live tick)
                # Do not fabricate _last_bar_ts for dynamic symbols; it is set
                # only by accepted historical/live candles.

                # FIX: _symbol_has_valid_data checked MDM._ohlc_builder (live ticks only —
                # always empty at startup) → valid_symbols=[] → EXECUTION_ENABLED never set
                # → every tick returned at Phase-6 gate → zero trades.
                # Correct gate: use IndicatorEngine.has_min_bars (reflects hydrated bars).
                # Require ≥1 bar so any hydrated symbol qualifies; the 20/50-bar minimum
                # is enforced at strategy evaluation time by indicator_engine.has_min_bars().
                has_history = (
                    self._indicator_engine is not None
                    and self._indicator_engine.has_min_bars(normalized, 1)
                )
                if has_history:
                    valid_symbols.append(normalized)
                    # FIX (STEP 2): Seed pipeline CandleStore from IndicatorEngine
                    # PriceHistory so pipeline.candles_ready() passes immediately on
                    # the first tick — no broker API calls needed for warmup.
                    # STEP 6: CandleStore.seed() is a no-op if already seeded.
                    self._seed_pipeline_store(normalized)
                    # FIX (legacy path): Also seed CandleEngine.df so ensure_valid_data
                    # passes on first tick (avoids _hydrate_missing_bars broker calls).
                    self._seed_candle_engine_from_history(normalized)
                else:
                    self._logger.info(
                        "mark_ready: no hydrated bars for symbol — leaving unready",
                        extra={"event": "mark_ready_no_bars", "symbol": normalized},
                    )

        # 5. Keep _startup_hydrated=True
        self._startup_hydrated = True
        self.ready = len(valid_symbols) >= self._required_symbol_count
        if self.ready:
            self._runner_state = RunnerState.EXECUTION_ENABLED
            self._logger.info("🚀 StrategyRunner execution enabled")
            self._logger.info(
                "execution_enabled",
                extra={
                    "event": "execution_enabled",
                    "valid_symbols": sorted(valid_symbols),
                    "required_symbol_count": self._required_symbol_count,
                },
            )
            self._logger.info(
                f"✅ StrategyRunner marked READY with {len(valid_symbols)} active symbols"
            )
        else:
            self._runner_state = (
                RunnerState.WARMING_UP
                if len(valid_symbols) == 0
                else RunnerState.HISTORICAL_READY
            )
            self._logger.info(
                "mark_ready: HISTORICAL_READY "
                f"(valid={len(valid_symbols)}/{len(symbols)}, "
                f"required={self._required_symbol_count})",
                extra={
                    "event": "mark_ready_historical_ready",
                    "valid_symbols": len(valid_symbols),
                    "total_symbols": len(symbols),
                    "required": self._required_symbol_count,
                },
            )

        # BUG W1 FIX: Removed deadlocking tick-wait that caused 21s startup delay.
        # mark_ready() is called from startup_sequence() (event-loop thread).
        # asyncio.run_coroutine_threadsafe(...).result(timeout=10.5) schedules a
        # coroutine on the SAME loop that is currently blocked on .result() →
        # wait_for_live_tick() can never yield → both calls always time out → bot
        # spends 21 extra seconds blocked before becoming EXECUTION_ENABLED.
        # Tick availability is already handled per-evaluation (spot_stale=True path).

        # REMOVE the hardcoded logger at the bottom of the function:
        # self._logger.info(f"✅ StrategyRunner marked READY with {len(symbols)} symbols")

        # BUG W2 FIX: Log per-symbol bar-count summary at mark_ready() so Railway logs
        # confirm exactly how many indicator bars each symbol has at the moment strategies
        # are unlocked.  This bridges the gap between "Indicators hydrated" (app.py) and
        # the per-symbol "WARMUP COMPLETE" log emitted on the first tick.
        for _sym in symbols:
            norm_sym = enforce_canonical(normalize_symbol(_sym))
            try:
                _bc = int(self._indicator_engine.history_count(norm_sym))
                _ok = self._indicator_engine.has_min_bars(
                    norm_sym, self._required_candles
                )
            except Exception:
                _bc, _ok = 0, False
            self._logger.info(
                f"📊 WARMUP SUMMARY: {norm_sym} | bars={_bc} | "
                f"min_required={self._required_candles} | ready={_ok}",
                extra={
                    "event": "warmup_summary",
                    "symbol": norm_sym,
                    "bar_count": _bc,
                    "required": self._required_candles,
                    "ready": _ok,
                },
            )
        return self.ready

    def _set_symbol_hydration_state(
        self,
        symbol: str,
        next_state: SymbolState,
        *,
        allow_downgrade: bool = False,
    ) -> SymbolState:
        """Update per-symbol hydration state with READY downgrade protection."""
        current = self._symbol_states.get(symbol, SymbolState.DISCOVERED)
        if current == SymbolState.READY and not allow_downgrade:
            if next_state in {SymbolState.HYDRATING, SymbolState.DEGRADED}:
                return current
        self._symbol_states[symbol] = next_state
        self._history_ready_by_symbol[symbol] = next_state == SymbolState.READY
        if current != next_state:
            self._logger.info(
                "hydration_status_transition",
                extra={
                    "event": "hydration_status_transition",
                    "symbol": symbol,
                    "old_state": current.value,
                    "new_state": next_state.value,
                },
            )
        return next_state

    def _history_cache_path(self, symbol: str) -> Path:
        """Return per-symbol local candle cache path."""
        safe = self._normalize_symbol(symbol).replace("/", "_")
        return self._history_cache_dir / f"{safe}.json"

    def _load_history_cache(self, symbol: str) -> list[dict[str, Any]]:
        """Load locally cached candles when broker history is unavailable."""
        path = self._history_cache_path(symbol)
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(payload, list):
            return []
        rows: list[dict[str, Any]] = []
        for row in payload:
            if not isinstance(row, dict):
                continue
            ts = row.get("timestamp")
            if isinstance(ts, str):
                try:
                    row["timestamp"] = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except Exception:
                    continue
            if isinstance(row.get("timestamp"), datetime) and (
                _should_skip_live_nifty_candle(symbol, row["timestamp"])
            ):
                continue
            rows.append(row)
        return rows

    def _write_history_cache(self, symbol: str, rows: list[dict[str, Any]]) -> None:
        """Persist normalized candles for retry-safe hydration."""
        serializable: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            ts = item.get("timestamp")
            if isinstance(ts, datetime):
                item["timestamp"] = ts.isoformat()
            serializable.append(item)
        try:
            self._history_cache_path(symbol).write_text(
                json.dumps(serializable),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("history_cache_write_failed: %s", exc)

    def _repair_candle_gap(
        self,
        symbol: str,
        previous_bar: OneMinuteBar,
        incoming_bar: OneMinuteBar,
    ) -> list[OneMinuteBar]:
        """Recover missing candles. Args: symbol, previous_bar, incoming_bar; Returns: recovered bars; Raises: none."""
        repaired: list[OneMinuteBar] = []
        gap_seconds = max(
            0.0,
            (incoming_bar.timestamp - previous_bar.timestamp).total_seconds(),
        )
        if gap_seconds <= 60.0:
            return repaired
        # Prefer the same finalized CandleEngine that owns live indicators.
        # Disk-cache recovery is retained only for unbound/offline callers.
        engine = getattr(self, "_candle_engines", {}).get(symbol)
        get_tail = getattr(engine, "get_completed_tail", None)
        limit = min(375, max(8, int(gap_seconds // 60) + 1))
        if callable(get_tail):
            rows = get_tail(limit)
        elif getattr(self, "_market_data", None) is not None or getattr(
            self, "_data_hub", None
        ) is not None:
            rows = self._get_mdm_bars(symbol, limit)
        else:
            rows = self._load_history_cache(symbol)
        # Iterate observed rows, not every elapsed overnight/weekend minute.
        cache_by_minute: dict[datetime, dict[str, Any]] = {}
        for row in rows:
            row_ts = row.get("timestamp")
            if (
                not isinstance(row_ts, datetime)
                or row_ts.tzinfo is None
                or row_ts.second
                or row_ts.microsecond
                or row.get("is_complete") is False
                or row.get("is_provisional")
                or row.get("provisional")
                or row.get("synthetic")
            ):
                continue
            ts_utc = row_ts.astimezone(timezone.utc)
            if previous_bar.timestamp < ts_utc < incoming_bar.timestamp:
                cache_by_minute[ts_utc] = row

        for expected, row in sorted(cache_by_minute.items()):
            try:
                opening, high, low, close, volume = (
                    float(row[field]) for field in ("open", "high", "low", "close", "volume")
                )
                if (
                    not all(math.isfinite(v) for v in (opening, high, low, close, volume))
                    or not 0 < low <= min(opening, close) <= max(opening, close) <= high
                    or volume < 0
                    or not volume.is_integer()
                ):
                    continue
                repaired.append(OneMinuteBar(
                    open=opening,
                    high=high,
                    low=low,
                    close=close,
                    volume=int(volume),
                    start=expected,
                    end=expected + timedelta(seconds=59),
                    synthetic=False,
                ))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue

        if repaired:
            if self._should_log_throttled(f"candle_gap_repaired:{symbol}", 300.0):
                self._logger.info(
                    "candle_gap_repaired",
                    extra={
                        "event": "candle_gap_repaired",
                        "symbol": symbol,
                        "count": len(repaired),
                    },
                )
        previous = previous_bar.timestamp.astimezone(ZoneInfo("Asia/Kolkata"))
        incoming = incoming_bar.timestamp.astimezone(ZoneInfo("Asia/Kolkata"))
        missing = max(0, int(gap_seconds // 60) - 1)
        if (
            len(repaired) < missing
            and previous.date() == incoming.date()
            and not _should_skip_live_nifty_candle(symbol, previous_bar.timestamp)
            and not _should_skip_live_nifty_candle(symbol, incoming_bar.timestamp)
            and getattr(self, "_main_loop", None) is not None
            and self._main_loop.is_running()
        ):
            role = self._history_role_for_symbol(symbol)
            # The active-basket readiness pass already owns bounded quality
            # repair for non-gating option context. A retired contract is not
            # eligible for entry and does not need immediate REST recovery.
            # Require positive evidence of a committed selected pair before
            # deferring out-of-basket work; retain recovery during transitions,
            # for exposure, and when basket or position state is unknown.
            basket_symbols = getattr(self, "_active_basket_all_symbols", ())
            retired_context = (
                bool(basket_symbols)
                and getattr(self, "_active_selected_ce", None) in basket_symbols
                and getattr(self, "_active_selected_pe", None) in basket_symbols
                and symbol not in basket_symbols
                and symbol not in getattr(self, "_active_option_symbols", ())
                and symbol not in getattr(self, "_active_basket_token_by_symbol", {})
                and symbol not in (
                    getattr(self, "_pending_selected_ce", None),
                    getattr(self, "_pending_selected_pe", None),
                )
            )
            if (
                role == "option_context"
                and (symbol in basket_symbols or retired_context)
                and callable(getattr(self, "_runtime_history_ensurer", None))
            ):
                pm = getattr(self, "_position_manager", None)
                try:
                    if pm is not None and pm.has_position(symbol) is False:
                        pending_orders = pm.get_pending_orders(symbol)
                        if pending_orders is not None and not pending_orders:
                            return repaired
                except Exception:  # noqa: BLE001 - unknown exposure retains immediate repair
                    pass
            required = self._required_bars_for_symbol(symbol)
            # The canonical ensurer deduplicates and clears its own inflight
            # state. Recovery forces gap repair even when counts look warm.
            self._schedule_runtime_history_ensure(
                symbol,
                role=role,
                phase="recovery",
                reason="recovery_gap_fill",
                required_bars=required,
                target_bars=max(required, limit),
            )
        return repaired

    async def _refresh_gap_history_async(self, symbol: str) -> None:
        """Refresh repaired symbol history from MDM cache only. Args: symbol. Returns: None. Raises: None."""
        target = self._required_bars_for_symbol(symbol)
        try:
            rows = self._get_mdm_bars(symbol, target)
            if rows:
                self._write_history_cache(symbol, rows)
                for row in rows:
                    with suppress(Exception):
                        self.ingest_historical_bar(row)
            else:
                self._request_mdm_hydration(symbol, target)
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("gap_history_refresh_failed for %s: %s", symbol, exc)
        finally:
            self._gap_repair_inflight.discard(symbol)

    def _emit_composite_reports(self) -> None:
        """Emit periodic system/strategy aggregate logs. Args: none; Returns: none; Raises: none."""
        now = time.monotonic()
        if now - self._last_system_heartbeat_log >= 120.0:
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=6)
                stale_symbols = [
                    k for k in self._symbol_history if not self._symbol_history.get(k)
                ]
                for key in stale_symbols:
                    self._symbol_history.pop(key, None)
                with self._orders_lock:
                    stale_inflight = [
                        k
                        for k, ts in self._orders_in_flight.items()
                        if (time.time() - ts) > 3600.0
                    ]
                    for key in stale_inflight:
                        self._orders_in_flight.pop(key, None)
                with self._trade_counter_lock:
                    stale_candles = [
                        key
                        for key in self._trade_counter_by_symbol_candle
                        if key[1] < cutoff
                    ]
                    for key in stale_candles:
                        self._trade_counter_by_symbol_candle.pop(key, None)
            except Exception as exc:
                self._logger.error(
                    "Failure in StrategyRunner._emit_composite_reports: %s", exc
                )
            open_positions = 0
            if hasattr(self._position_manager, "get_all_positions"):
                try:
                    open_positions = len(
                        self._position_manager.get_all_positions() or []
                    )
                except Exception:
                    open_positions = 0
            self._logger.info(
                "SYSTEM_HEARTBEAT",
                extra={
                    "event": "system_heartbeat",
                    "active_symbols": len(self._active_symbols),
                    "tick_flow": (
                        "ACTIVE" if (now - self._last_tick_seen_ts) <= 5.0 else "STALE"
                    ),
                    "last_tick_age_s": round(
                        max(0.0, now - self._last_tick_seen_ts), 2
                    ),
                    "candle_builder": "HEALTHY",
                    "indicator_engine": (
                        "HEALTHY"
                        if self._indicator_engine is not None
                        else "UNAVAILABLE"
                    ),
                    "strategy_runner": (
                        "ACTIVE"
                        if self._running and not self._trading_paused
                        else "PAUSED"
                    ),
                    "open_positions": open_positions,
                    "data_integrity": "OK",
                },
            )
            self._last_system_heartbeat_log = now

        if now - self._last_strategy_status_log >= 150.0:
            positions_active = len(
                getattr(self._position_manager, "get_all_positions", lambda: [])() or []
            )
            manager_observability: dict[str, Any] = {}
            getter = getattr(
                self._strategy_manager, "get_signal_observability_snapshot", None
            )
            if callable(getter):
                with suppress(Exception):
                    manager_observability = dict(getter(reset_window=True) or {})
            lifecycle = SETUP_LIFECYCLE.snapshot()
            last_trigger_age = (
                lifecycle.get("last_transition_age_sec", {}) or {}
            ).get(SetupStage.TRIGGER_QUALIFIED.value)
            evals_by_strategy = manager_observability.get(
                "completed_strategy_evaluations_window", {}
            )
            no_votes_by_strategy = manager_observability.get(
                "no_vote_reason_counts_by_strategy_window", {}
            )
            self._logger.info(
                "STRATEGY_STATUS_REPORT symbols_evaluated=%d "
                "strategy_evals=%s no_vote_reasons=%s "
                "last_trigger_qualified_age_sec=%s signals_generated=%d "
                "trailing_updates=%d positions_active=%d",
                len(self._strategy_window_symbols),
                evals_by_strategy,
                no_votes_by_strategy,
                last_trigger_age,
                int(self._strategy_window_signals),
                int(self._strategy_window_trailing_updates),
                positions_active,
                extra={
                    "event": "strategy_status_report",
                    "symbols_evaluated": len(self._strategy_window_symbols),
                    "completed_strategy_evaluations": evals_by_strategy,
                    "no_vote_reason_counts_by_strategy": no_votes_by_strategy,
                    "last_trigger_qualified_age_sec": last_trigger_age,
                    "signals_generated": int(self._strategy_window_signals),
                    "trailing_updates": int(self._strategy_window_trailing_updates),
                    "positions_active": positions_active,
                },
            )
            self._strategy_window_symbols.clear()
            self._strategy_window_signals = 0
            self._strategy_window_trailing_updates = 0
            self._last_strategy_status_log = now

    def _has_session_candle_gaps(self, symbol: str) -> bool:
        """Return True when RECENT live session history has timestamp gaps.

        Only the last 90 minutes of today's session bars are examined.
        Historical hydration bars span multiple days and always leave a
        gap at the hydration-to-live boundary (typically 5-30 min at
        market open).  Including that boundary in the gap check would
        permanently degrade every symbol at startup, blocking all signal
        evaluation.  Restricting the window to 90 minutes means:
          • The hydration gap is ignored on startup.
          • Any real mid-session data outage (>2 min gap) is still caught.
          • Symbols recover automatically once continuous live bars arrive.
        """
        history = self._symbol_history.get(symbol, [])
        if len(history) < 2:
            self._session_gap_count[symbol] = 0
            return False
        now_utc = datetime.now(timezone.utc)
        session_date = now_utc.date()
        cutoff = now_utc - timedelta(minutes=90)
        # Only inspect today's bars that fall within the 90-minute window.
        session_bars = [
            bar
            for bar in history
            if bar.timestamp.date() == session_date and bar.timestamp >= cutoff
        ]
        if len(session_bars) < 2:
            # Not enough recent bars to assess gaps — treat as gap-free.
            self._session_gap_count[symbol] = 0
            return False
        gaps = 0
        for prev, curr in zip(session_bars, session_bars[1:]):
            if (curr.timestamp - prev.timestamp).total_seconds() > 120:
                gaps += 1
        self._session_gap_count[symbol] = gaps
        return gaps > 0

    def _update_symbol_readiness(self, symbol: str) -> SymbolState:
        """Update lifecycle state from bar history and cumulative VWAP health.

        Uses _symbol_history for volume/VWAP when live bars exist.
        When _symbol_history is empty (startup, before first live minute bar),
        falls back to indicator_engine bar count (which includes the 1125 hydrated
        bars loaded at startup) so the bar-count gate does not falsely return HYDRATING.
        """
        with self._lock:
            bars = list(self._symbol_history.get(symbol, []))
            state = self._symbol_state.get(symbol)
            vwap_snapshot = dict(self._vwap_state.get(symbol, {}))
        vol_sum = sum(float(getattr(bar, "volume", 0)) for bar in bars)
        vwap_val = float(state.vwap) if state and state.vwap else 0.0

        # When no live bars exist yet, try to supplement VWAP/volume from the
        # tick-based accumulator so the hydration check has real numbers to work with.
        if not bars:
            vwap_state = vwap_snapshot
            cum_vol = float(vwap_state.get("cum_vol", 0.0))
            cum_pv = float(vwap_state.get("cum_pv", 0.0))
            vol_sum = cum_vol
            if vwap_val == 0.0 and cum_vol > 0.0:
                vwap_val = cum_pv / cum_vol

        indicators = {symbol: {"vwap": vwap_val, "cum_volume": vol_sum}}

        # ── Bar-count: prefer live bars; fall back to indicator_engine ──────────
        # update_symbol_hydration uses len(bars) as the bar-count gate.  Passing
        # the raw (empty) _symbol_history list at startup gives bar_count=0, which
        # is always < required_candles → HYDRATING — overriding the READY state
        # that mark_ready() already set.  If the indicator engine holds enough bars
        # (it does after startup hydration), synthesise a dummy list of that length.
        # update_symbol_hydration never iterates bar items — it only calls len().
        effective_bars: list = bars
        if len(bars) < self._required_candles and self._indicator_engine is not None:
            try:
                ind_history = self._indicator_engine.get_history(symbol) or []
                if len(ind_history) >= self._required_candles:
                    # Provide a list of the correct length; individual items unused.
                    effective_bars = [None] * len(ind_history)  # type: ignore[list-item]
            except Exception:
                LOGGER.exception("[CRITICAL] unhandled exception", exc_info=True)
                raise  # fall through to actual bars — hydration will be HYDRATING

        return self.update_symbol_hydration(symbol, effective_bars, indicators)

    def update_symbol_hydration(
        self,
        symbol: str,
        bars: list[float],
        indicators: dict[str, dict[str, Any]],
    ) -> SymbolState:
        """Update hydration lifecycle using strict warmup and cumulative VWAP checks."""
        bar_count = len(bars)
        self._symbol_bar_count[symbol] = bar_count

        if bar_count < self._required_candles:
            self._hydration_ready_streak[symbol] = 0
            return self._set_symbol_hydration_state(symbol, SymbolState.HYDRATING)

        symbol_indicators = indicators.get(symbol, {})
        raw_vwap = symbol_indicators.get("vwap")
        vwap_val = float(raw_vwap) if isinstance(raw_vwap, (int, float)) else 0.0
        raw_volume = symbol_indicators.get("cum_volume", 0)
        vol_sum = float(raw_volume) if isinstance(raw_volume, (int, float)) else 0.0
        valid_vwap = vwap_val > 0
        valid_volume = vol_sum > 0

        if self._has_session_candle_gaps(symbol):
            gap_count = int(self._session_gap_count.get(symbol, 0))
            if (
                post_market_suppress_candle_gap_warnings()
                and get_runtime_market_mode() in {"POST_MARKET", "HOLIDAY"}
            ):
                if self._should_log_throttled(
                    f"postmarket_candle_gap_suppressed:{symbol}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                ):
                    self._logger.info(
                        "SOFT_DATA_ISSUE_SUPPRESSED symbol=%s reason=post_market_quiet_mode gaps=%s",
                        symbol,
                        gap_count,
                        extra={
                            "event": "SOFT_DATA_ISSUE_SUPPRESSED",
                            "symbol": symbol,
                            "reason": "post_market_quiet_mode",
                            "gaps": gap_count,
                            "market_mode": get_runtime_market_mode(),
                        },
                    )
                return self._set_symbol_hydration_state(symbol, SymbolState.READY)
            is_option = symbol.startswith("NFO:") and symbol.endswith(("CE", "PE"))
            now_wall = time.time()
            candle_interval_s = float(
                os.getenv("RUNNER_CANDLE_GAP_INTERVAL_SECONDS", "60") or "60"
            )
            gap_grace_s = float(
                os.getenv("RUNNER_CANDLE_GAP_GRACE_SECONDS", "10") or "10"
            )
            last_tick_ts = float(self._last_tick_time_by_symbol.get(symbol, 0.0) or 0.0)
            tick_age_s = round(now_wall - last_tick_ts, 2) if last_tick_ts > 0 else None
            fresh_tick = bool(tick_age_s is not None and tick_age_s < gap_grace_s)
            last_bar_ts = 0.0
            try:
                last_bar = bars[-1] if bars else None
                bar_ts = getattr(last_bar, "timestamp", None)
                if isinstance(last_bar, Mapping):
                    bar_ts = last_bar.get("timestamp")
                parsed_bar_ts = pd.to_datetime(bar_ts, utc=True, errors="coerce")
                if not pd.isna(parsed_bar_ts):
                    last_bar_ts = float(pd.Timestamp(parsed_bar_ts).timestamp())
            except Exception:
                last_bar_ts = 0.0
            elapsed_since_last_bar_s = (
                (now_wall - last_bar_ts) if last_bar_ts > 0 else 0.0
            )
            no_candle_close_produced = bool(
                last_bar_ts <= 0
                or elapsed_since_last_bar_s > (candle_interval_s + gap_grace_s)
            )
            if fresh_tick:
                log_throttled_live(
                    self._logger,
                    logging.INFO,
                    "CANDLE_GAP_SUPPRESSED_FRESH_TICK",
                    f"CANDLE_GAP_SUPPRESSED_FRESH_TICK:{symbol}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                    "CANDLE_GAP_SUPPRESSED_FRESH_TICK symbol=%s gaps=%s age_s=%s grace_s=%s",
                    symbol,
                    gap_count,
                    tick_age_s,
                    gap_grace_s,
                    extra={
                        "event": "CANDLE_GAP_SUPPRESSED_FRESH_TICK",
                        "symbol": symbol,
                        "gaps": gap_count,
                        "age_s": tick_age_s,
                        "grace_s": gap_grace_s,
                        "gap_classification": (
                            "option_sparse_interval_unverified"
                            if is_option else "underlying_gap_unverified"
                        ),
                        "backfill_policy": "verified_bars_only",
                    },
                )
                gap_summary = getattr(self, "_candle_gap_summary", None)
                if gap_summary is None:
                    gap_summary = {}
                    self._candle_gap_summary = gap_summary
                gap_summary[symbol] = int(gap_summary.get(symbol, 0)) + 1
            elif last_tick_ts <= 0:
                reason = "no_recent_tick_for_gap_assessment"
                log_throttled_live(
                    self._logger,
                    logging.WARNING,
                    "SOFT_DATA_ISSUE",
                    f"SOFT_DATA_ISSUE:{symbol}:{reason}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                    f"SOFT_DATA_ISSUE symbol={symbol} reason={reason} source=candle_gap_detector age_s={tick_age_s}",
                    extra={
                        "event": "SOFT_DATA_ISSUE",
                        "symbol": symbol,
                        "reason": reason,
                        "source": "candle_gap_detector",
                        "age_s": tick_age_s,
                        "details": {"gaps": gap_count},
                        "gaps": gap_count,
                    },
                )
            elif gap_count > 1 and elapsed_since_last_bar_s <= (
                candle_interval_s + gap_grace_s
            ):
                reason = "stale_tick_for_gap_assessment"
                log_throttled_live(
                    self._logger,
                    logging.INFO,
                    "SOFT_DATA_ISSUE",
                    f"SOFT_DATA_ISSUE:{symbol}:{reason}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                    f"SOFT_DATA_ISSUE symbol={symbol} reason={reason} source=candle_gap_detector age_s={tick_age_s}",
                    extra={
                        "event": "SOFT_DATA_ISSUE",
                        "symbol": symbol,
                        "reason": reason,
                        "source": "candle_gap_detector",
                        "age_s": tick_age_s,
                        "details": {"gaps": gap_count},
                        "gaps": gap_count,
                    },
                )
            elif gap_count > 1 and no_candle_close_produced:
                reason = "repeated_missing_candles"
                log_level = logging.INFO if is_option else logging.WARNING
                log_throttled_live(
                    self._logger,
                    log_level,
                    "SOFT_DATA_ISSUE",
                    f"SOFT_DATA_ISSUE:{symbol}:{reason}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                    f"SOFT_DATA_ISSUE symbol={symbol} reason={reason} source=candle_gap_detector age_s={tick_age_s}",
                    extra={
                        "event": "SOFT_DATA_ISSUE",
                        "symbol": symbol,
                        "reason": reason,
                        "source": "candle_gap_detector",
                        "age_s": tick_age_s,
                        "details": {"gaps": gap_count},
                        "gaps": gap_count,
                    },
                )
                return self._set_symbol_hydration_state(symbol, SymbolState.DEGRADED)
            else:
                gap_summary = getattr(self, "_candle_gap_summary", None)
                if gap_summary is None:
                    gap_summary = {}
                    self._candle_gap_summary = gap_summary
                gap_summary[symbol] = int(gap_summary.get(symbol, 0)) + 1
                log_throttled_live(
                    self._logger,
                    logging.INFO,
                    "CANDLE_GAP_SUMMARY",
                    f"CANDLE_GAP_SUMMARY:{symbol}",
                    float(os.getenv("LOG_THROTTLE_SOFT_DATA_SECONDS", "60") or "60"),
                    "CANDLE_GAP_SUMMARY symbol=%s suppressed=%s gaps=%s age_s=%s elapsed_since_last_bar_s=%.2f",
                    symbol,
                    gap_summary.get(symbol, 0),
                    gap_count,
                    tick_age_s,
                    elapsed_since_last_bar_s,
                    extra={
                        "event": "CANDLE_GAP_SUMMARY",
                        "symbol": symbol,
                        "suppressed": gap_summary.get(symbol, 0),
                        "gaps": gap_count,
                        "age_s": tick_age_s,
                        "elapsed_since_last_bar_s": elapsed_since_last_bar_s,
                    },
                )

        if valid_vwap and valid_volume:
            self._hydration_ready_streak[symbol] = (
                int(self._hydration_ready_streak.get(symbol, 0)) + 1
            )
        else:
            self._hydration_ready_streak[symbol] = max(
                1, int(self._hydration_ready_streak.get(symbol, 0))
            )
        return self._set_symbol_hydration_state(symbol, SymbolState.READY)

    def _ensure_symbol_vwap_state(self, symbol: str, now: datetime) -> dict[str, Any]:
        """Return session-scoped VWAP accumulator for symbol."""
        session_date = now.date()
        state = self._vwap_state.setdefault(
            symbol,
            {
                "cum_pv": 0.0,
                "cum_vol": 0.0,
                "last_reset_date": session_date,
                "last_valid_vwap": 0.0,
                "mode": "primary",
            },
        )
        if state.get("last_reset_date") != session_date:
            state["cum_pv"] = 0.0
            state["cum_vol"] = 0.0
            state["last_valid_vwap"] = 0.0
            state["mode"] = "primary"
            state["last_reset_date"] = session_date
            # Reset the VWAP-readiness streak so a new day's VWAP must be validated
            # from scratch before being considered "ready".
            self._hydration_ready_streak[symbol] = 0
            # ── FIX (2026-02-26): DO NOT set hydration state to HYDRATING here.
            # _ensure_symbol_vwap_state is responsible for VWAP session data only.
            # Resetting hydration state here with allow_downgrade=True was forcibly
            # overriding the READY state set by mark_ready() on the first tick of
            # every trading day, causing all strategy evaluation to be blocked until
            # the bar-count check slowly promoted back.  Hydration state transitions
            # are the responsibility of _update_symbol_readiness, not the VWAP layer.
        return state

    def _ingest_live_canonical_completed_bars(
        self, symbol: str
    ) -> OneMinuteBar | None:
        """Project MDM's finalized candles, never a coalesced worker tick.

        The entry worker evaluates the latest quote but does NOT receive every
        tick. Its independent OneMinuteBarBuilder therefore cannot preserve
        the OHLCV or per-minute volume already owned by MDM's CandleEngine.
        Only finalized canonical bars can advance LIVE indicator history.
        Args: symbol. Returns: most recently accepted bar or none.
        Raises: none for absent or malformed canonical rows.
        """
        engine = getattr(self, "_candle_engines", {}).get(symbol)
        get_tail = getattr(engine, "get_completed_tail", None)
        if not callable(get_tail):
            return None
        last_known = getattr(self, "_last_bar_ts", {}).get(symbol)
        get_history = getattr(
            getattr(self, "_indicator_engine", None), "get_history", None
        )
        if callable(get_history):
            history = get_history(symbol, count=1, field="bars") or []
            if history and isinstance(history[-1], Mapping):
                last_raw = history[-1].get("timestamp") or history[-1].get("start")
                try:
                    last_hist = pd.Timestamp(last_raw)
                    if last_hist.tzinfo is not None and not pd.isna(last_hist):
                        history_ts = last_hist.to_pydatetime().astimezone(timezone.utc)
                        if last_known is None or history_ts > last_known:
                            last_known = history_ts
                except (TypeError, ValueError, OverflowError):
                    pass

        accepted: OneMinuteBar | None = None
        rows = get_tail(8)
        if last_known is not None and rows:
            try:
                newest = pd.Timestamp(rows[-1]["timestamp"])
                if not pd.isna(newest) and newest.tzinfo is not None:
                    missing = int((newest.to_pydatetime() - last_known).total_seconds() // 60)
                    if missing > 8:
                        # Preserve the fast path while recovering the complete
                        # available session tail after a worker interruption.
                        rows = get_tail(min(missing, 375))
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        for row in rows:
            if (
                not isinstance(row, Mapping)
                or row.get("is_complete") is False
                or row.get("is_provisional")
                or row.get("provisional")
                or row.get("synthetic")
            ):
                continue
            try:
                ts = pd.Timestamp(row["timestamp"])
                if pd.isna(ts) or ts.tzinfo is None:
                    continue
                start = ts.to_pydatetime().astimezone(timezone.utc)
                if last_known is not None and start <= last_known:
                    continue
                prices = tuple(
                    float(row[field]) for field in ("open", "high", "low", "close")
                )
                volume = float(row["volume"])
                if (
                    not all(math.isfinite(v) and v > 0 for v in prices)
                    or not prices[2] <= min(prices[0], prices[3]) <= max(prices[0], prices[3]) <= prices[1]
                    or not math.isfinite(volume)
                    or volume < 0
                    or not volume.is_integer()
                ):
                    continue
                bar = OneMinuteBar(
                    open=prices[0],
                    high=prices[1],
                    low=prices[2],
                    close=prices[3],
                    volume=int(volume),
                    start=start,
                    end=start + timedelta(minutes=1),
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            self._ingest_bar(symbol, bar)
            if self._last_bar_ts.get(symbol) == start:
                accepted = bar
                last_known = start
            elif not _should_skip_live_nifty_candle(symbol, start):
                # A valid completed row that failed ingestion must remain
                # retryable; do not advance past it in this catch-up batch.
                break
        return accepted

    def _ingest_bar(
        self, symbol: str, bar: OneMinuteBar, is_backfill: bool = False
    ) -> None:
        """
        Ingest a completed minute bar.
        Updates Indicators, Bracket Manager, and Triggers Strategies.

        World-Class Design:
        - Respects OneMinuteBar immutability (slots=True).
        - Uses canonical .timestamp property (Contract).
        - Maps Bar object to IndicatorEngine.update_price API.
        """
        # Reject an independent LIVE runner bar built outside the exchange
        # session even if a caller bypassed the normal tick builder. Do not
        # suppress order-protection ticks or valid historical imports.
        if not is_backfill and _should_skip_live_nifty_candle(
            symbol, bar.timestamp
        ):
            return

        if bar.synthetic:
            return

        # 1. Monotonicity Check (Prevent out-of-order processing)
        last_ts = self._last_bar_ts.get(symbol)

        # Use the public .timestamp property (wraps .start)
        # Backfill is subject to the same monotonic minute identity as live
        # candles. A delayed REST/history callback must never append an
        # already-ingested minute or rewind the indicator projection.
        if last_ts and bar.timestamp <= last_ts:
            duplicate = bar.timestamp == last_ts
            if self._should_log_throttled(f"bar_ooo:{symbol}", 60.0):
                self._logger.log(
                    logging.DEBUG if duplicate else logging.WARNING,
                    "Dropping out-of-order candle symbol=%s bar_ts=%s last_ts=%s duplicate=%s",
                    symbol,
                    bar.timestamp,
                    last_ts,
                    duplicate,
                    extra={
                        "symbol": symbol,
                        "bar_ts": bar.timestamp,
                        "last_ts": last_ts,
                    },
                )
            return

        # 2. Repair observed gaps before ingesting the new completed minute.
        history = self._symbol_history.get(symbol, [])
        if not is_backfill and last_ts and history:
            expected_next = last_ts + timedelta(minutes=1)
            if bar.timestamp > expected_next:
                repaired = self._repair_candle_gap(symbol, history[-1], bar)
                for repaired_bar in repaired:
                    self._ingest_bar(symbol, repaired_bar, is_backfill=True)
                    if self._last_bar_ts.get(symbol) != repaired_bar.timestamp:
                        return

        try:
            # 3. INDICATORS: Feed the Engine before committing runner state.
            if hasattr(self._indicator_engine, "update_bar"):
                self._indicator_engine.update_bar(symbol, bar)
            else:
                # FIX S12-3: was float(bar.close) — scalar input causes _normalize_price
                # to use close for ALL of open/high/low/close, destroying ATR/EMA accuracy.
                # Pass bar.as_mapping() so the full OHLC is stored correctly.
                self._indicator_engine.update_price(
                    symbol,
                    bar.as_mapping(),
                    volume=bar.volume,
                    timestamp=bar.timestamp,
                    is_complete=True,
                    is_provisional=False,
                )

            # Commit the minute only after indicator ingestion succeeds.
            # The canonical completed row can be retried on a failed update.
            self._last_bar_ts[symbol] = bar.timestamp
            history = self._symbol_history.setdefault(symbol, [])
            history.append(bar)
            if not is_backfill:
                self._candle_versions[symbol] += 1
            history_cap = _runner_history_cap()
            if len(history) > history_cap:
                del history[:-history_cap]

            # The manager owns refresh scheduling. Publish observed closes
            # before unrelated readiness and bracket-statistics work.
            if not is_backfill:
                regime_mgr = getattr(getattr(self, "_strategy_manager", None), "_regime_manager", None)
                request_refresh = getattr(regime_mgr, "request_refresh", None)
                if callable(request_refresh):
                    request_refresh(symbol)

            self._update_symbol_readiness(symbol)

            # 4. BRACKET MANAGER: Inject Dynamic ATR (Volatility)
            if self._bracket_manager:
                # Compute ATR (Period 14 is standard)
                raw_atr = self._indicator_engine.compute_atr(symbol, period=14)

                # Robust Unwrapping
                atr_value = 0.0
                if isinstance(raw_atr, (int, float)):
                    atr_value = float(raw_atr)
                elif hasattr(raw_atr, "value"):
                    atr_value = float(raw_atr.value)
                elif hasattr(raw_atr, "atr"):
                    atr_value = float(raw_atr.atr)

                if atr_value > 0 and hasattr(
                    self._bracket_manager, "update_market_stats"
                ):
                    self._bracket_manager.update_market_stats(symbol, atr=atr_value)

            # 5. EXECUTION: Trigger Strategies
            # CRITICAL: Do NOT run strategies during backfill
            if is_backfill:
                # BUG W3 FIX: state.vwap was never seeded during historical ingest because
                # the full VWAP accumulator block below requires is_backfill=False. After
                # warmup, _update_symbol_readiness read state.vwap=None → valid_vwap=False
                # → symbol permanently DEGRADED with valid_vwap=False until 2+ live bars.
                # In strategy_manager.generate_signal(), vwap=None from indicators +
                # exchange_vwap=0 from a not-yet-traded option → invalid_reason="vwap_zero"
                # → symbol suspended after 10 consecutive evaluations. Fix: after feeding
                # the bar to indicator_engine, read the computed VWAP back and seed state.vwap
                # once for the LAST historical bar so readiness check has a valid VWAP to use.
                with self._lock:
                    state = self._symbol_state.get(symbol)
                    if state and state.vwap is None:
                        # Use indicator_engine VWAP (computed over historical close*volume).
                        # Falls back to bar.close if all historical bars had zero volume
                        # (new weekly-expiry option with no prior-day trades).
                        ie_vwap = None
                        try:
                            ie_vwap = self._indicator_engine.get_vwap(symbol)
                        except Exception:
                            LOGGER.exception(
                                "[CRITICAL] unhandled exception", exc_info=True
                            )
                            raise
                        state.vwap = (
                            ie_vwap if ie_vwap and ie_vwap > 0 else float(bar.close)
                        )
                return

            with self._lock:
                state = self._symbol_state.get(symbol)
                if state:
                    state.last_tick = {
                        "last_price": bar.close,
                        "timestamp": bar.timestamp.timestamp(),
                        "volume": bar.volume,
                    }
                    vwap_state = self._ensure_symbol_vwap_state(symbol, bar.timestamp)
                    if bar.volume > 0:
                        vwap_state["cum_vol"] = float(
                            vwap_state.get("cum_vol", 0.0)
                        ) + float(bar.volume)
                        vwap_state["cum_pv"] = float(vwap_state.get("cum_pv", 0.0)) + (
                            float(bar.close) * float(bar.volume)
                        )
                    cum_vol = float(vwap_state.get("cum_vol", 0.0))
                    if cum_vol > 0:
                        computed_vwap = float(vwap_state.get("cum_pv", 0.0)) / cum_vol
                        vwap_state["last_valid_vwap"] = computed_vwap
                        vwap_state["mode"] = "primary"
                        state.vwap = computed_vwap
                    else:
                        last_valid_vwap = float(vwap_state.get("last_valid_vwap", 0.0))
                        if last_valid_vwap > 0:
                            vwap_state["mode"] = "degraded"
                            state.vwap = last_valid_vwap
                        else:
                            vwap_state["mode"] = "fallback_last_close"
                            state.vwap = float(bar.close)
                            vwap_state["last_valid_vwap"] = float(bar.close)
                    # ✅ FIX: Removed _last_cumulative_volume overwrite. cum_vol is
                    # the VWAP accumulator (sum of per-bar deltas), NOT the exchange raw
                    # cumulative volume. Overwriting here corrupts future delta calculations.
                    pass

            # 🔥 THE TRIGGER: Run Strategy Logic
            # [FIX] Removed .on_bar() call as StrategyManager is signal-driven (via ticks), not bar-driven.
            # BUG W1 FIX: Mark symbol as having seen a live bar.  This flag is used by
            # the PHASE-9 stale-bar gate instead of _symbol_history (which contains old
            # hydration bars) so the gate only activates after the FIRST real minute bar
            # completes — not immediately at startup.
            if bar and symbol not in self._live_bar_seen:
                self._mark_live(symbol)
            return

        except Exception as exc:
            self._logger.error(
                f"Failure in _ingest_bar: {exc}",
                exc_info=True,
                extra={"event": "ingest_bar_failed", "symbol": symbol},
            )

    def _mark_live(self, symbol: str) -> None:
        """Mark symbol live phase. Args: symbol. Returns: None. Raises: None."""
        try:
            if self._data_phase.get(symbol) != "LIVE":
                self._data_phase[symbol] = "LIVE"
                self._live_bar_seen.add(symbol)
                self._logger.info(
                    "LIVE_MODE_ENABLED symbol=%s",
                    symbol,
                    extra={"event": "LIVE_MODE_ENABLED", "symbol": symbol},
                )
        except Exception as e:
            self._logger.error("Failure in StrategyRunner._mark_live: %s", e)

    def _apply_premium_targets(
        self,
        signal: Signal,
        premium: float,
        entry_side: OrderSide,
    ) -> Signal:
        """Derive stop-loss and target from option premium metadata."""
        self._logger.debug(
            "Entered StrategyRunner._apply_premium_targets",
            extra={"event": "apply_premium_targets", "side": entry_side},
        )

        metadata = signal.metadata if isinstance(signal.metadata, Mapping) else {}
        stop_pct_raw = cast(Any, metadata.get("premium_stop_pct"))
        target_rr_raw = cast(Any, metadata.get("premium_target_rr"))

        try:
            stop_pct = float(stop_pct_raw)
        except (TypeError, ValueError):
            return signal

        if stop_pct <= 0:
            return signal

        try:
            target_rr = float(target_rr_raw)
        except (TypeError, ValueError):
            target_rr = 2.0

        if target_rr <= 0:
            target_rr = 2.0

        if premium <= 0:
            return signal

        if entry_side == "BUY":
            stop_loss = max(premium * (1.0 - stop_pct), 0.01)
            risk = premium - stop_loss
            if risk <= 0:
                return signal
            take_profit = premium + risk * target_rr
        else:
            stop_loss = premium * (1.0 + stop_pct)
            risk = stop_loss - premium
            if risk <= 0:
                return signal
            take_profit = max(premium - risk * target_rr, 0.01)

        updated_metadata = dict(metadata)
        updated_metadata["computed_from_premium"] = True
        updated_metadata["entry_side"] = entry_side

        self._logger.info(
            "Condition met: premium_targets_computed",
            extra={
                "event": "premium_targets_computed",
                "side": entry_side,
                "stop_pct": stop_pct,
                "target_rr": target_rr,
            },
        )

        return Signal(
            action=signal.action,
            symbol=signal.symbol,
            quantity=signal.quantity,
            confidence=signal.confidence,
            reason=signal.reason,
            stop_loss=stop_loss,
            take_profit=take_profit,
            metadata=updated_metadata,
        )

    def _validate_long_option_geometry(
        self,
        signal: Signal,
        entry_price: float,
        entry_side: OrderSide,
        atr: float,
    ) -> Signal:
        """Validate option exits in the premium price domain."""
        return validate_option_premium_geometry(
            self,
            signal,
            entry_price=entry_price,
            entry_side=entry_side,
            atr=atr,
        )

    def _anchor_sl_tp_to_execution(
        self,
        signal: Signal,
        *,
        signal_price: float,
        execution_price: float,
        entry_side: OrderSide,
        atr: float,
        sl_mult: float = 1.5,
        tp_mult: float = 3.0,
    ) -> Signal:
        """Translate valid distance geometry to execution without widening it."""
        return anchor_option_geometry_to_execution(
            self,
            signal,
            signal_price=signal_price,
            execution_price=execution_price,
            entry_side=entry_side,
            atr=atr,
            sl_mult=sl_mult,
            tp_mult=tp_mult,
        )


    def _get_spot_tick(self) -> dict[str, Any] | None:
        """Resilient spot tick fetcher with aliases and snapshot fallback."""
        aliases = ("NSE:NIFTY", "NIFTY", "NIFTY50", "NSE:NIFTY 50")
        for alias in aliases:
            if self._market_data:
                tick = self._market_data.get_latest_tick(alias)
                if tick:
                    return tick
            if self._data_hub:
                tick = getattr(self._data_hub, "get_latest_tick", lambda *_: None)(
                    alias
                )
                if tick:
                    return tick
                tick = getattr(self._data_hub, "get_quote", lambda *_: None)(alias)
                if tick:
                    return tick
        if self._market_data and hasattr(self._market_data, "get_symbol_snapshot"):
            snap = self._market_data.get_symbol_snapshot("NSE:NIFTY")
            if snap and getattr(snap, "ltp", None):
                tick_age = resolve_tick_age_seconds(snap) or 0.0
                return {
                    "symbol": "NSE:NIFTY",
                    "ltp": float(getattr(snap, "ltp")),
                    "received_at": time.time() - tick_age,
                    "source": getattr(snap, "source", "market_data_snapshot"),
                }
            if isinstance(snap, Mapping):
                ltp = snap.get("ltp") or snap.get("close")
                if ltp:
                    return {
                        "symbol": "NSE:NIFTY",
                        "ltp": float(ltp),
                        "received_at": snap.get("received_at")
                        or snap.get("timestamp")
                        or time.time(),
                        "source": snap.get("source", "market_data_snapshot"),
                    }
        if self._market_data and hasattr(self._market_data, "get_cached_ltp"):
            ltp = self._market_data.get_cached_ltp(
                "NSE:NIFTY", max_age_seconds=300, require_ws=False
            )
            if ltp:
                return {
                    "symbol": "NSE:NIFTY",
                    "ltp": ltp,
                    "received_at": time.time(),
                    "source": "market_data_cached_ltp",
                }
        return None

    def _get_spot_price(self) -> float:
        """Get cached-only spot. Args: none. Returns: price. Raises: none."""
        for source in (self._data_hub, self._market_data):
            if source is None:
                continue
            cached_fn = getattr(source, "get_cached_ltp", None)
            if callable(cached_fn):
                try:
                    price = cached_fn(
                        "NSE:NIFTY", max_age_seconds=300.0, require_ws=False
                    )
                    if price and price > 0:
                        return float(price)
                except Exception:
                    pass
            get_latest_price = getattr(source, "get_latest_price", None)
            if callable(get_latest_price):
                try:
                    price = get_latest_price("NSE:NIFTY", allow_pull=False)
                    if price and price > 0:
                        return float(price)
                except TypeError:
                    pass
                except Exception:
                    pass
        return 0.0


    def _notify_orchestrator_submission(self, signal: Signal, underlying: str) -> None:
        """Inform the orchestrator about a successful submission."""
        self._logger.debug(
            "Entered StrategyRunner._notify_orchestrator_submission",
            extra={"event": "orchestrator_notify_submission", "underlying": underlying},
        )

        orchestrator = self._orchestrator
        if orchestrator is None:
            return

        try:
            orchestrator.notify_submission(signal, underlying)
        except Exception as exc:
            self._logger.debug(
                "orchestrator_notify_submission_failed",
                extra={
                    "event": "orchestrator_notify_submission_failed",
                    "error": str(exc),
                },
            )

    def _notify_orchestrator_exit(self, underlying: str) -> None:
        """Alert the orchestrator when reduce-only exit completes."""
        self._logger.debug(
            "Entered StrategyRunner._notify_orchestrator_exit",
            extra={"event": "orchestrator_notify_exit", "underlying": underlying},
        )

        orchestrator = self._orchestrator
        if orchestrator is None:
            return

        try:
            orchestrator.notify_exit(underlying)
        except Exception as exc:
            self._logger.debug(
                "orchestrator_notify_exit_failed",
                extra={"event": "orchestrator_notify_exit_failed", "error": str(exc)},
            )

    def _is_order_in_flight(self, trade_symbol: str, base_symbol: str) -> bool:
        """Return whether a fresh order is currently in flight for the symbol group."""
        key = trade_symbol or base_symbol
        now = time.time()

        with self._orders_lock:
            for symbol in (key, base_symbol):
                ts = self._orders_in_flight.get(symbol)
                if ts is None:
                    continue
                if now - ts > self._order_timeout_sec:
                    del self._orders_in_flight[symbol]
                    continue
                return True
        return False

    def _acquire_order_in_flight(
        self, symbol: str, underlying: str | None = None
    ) -> bool:
        """Atomically acquire in-flight guards; Args: symbol/underlying. Returns: bool. Raises: None."""
        now = time.time()
        with self._orders_lock:
            for key in (symbol, underlying):
                if not key:
                    continue
                ts = self._orders_in_flight.get(key)
                if ts is not None and now - ts <= self._order_timeout_sec:
                    return False
            self._orders_in_flight[symbol] = now
            self.orders_in_flight.add(symbol)
            if underlying and underlying != symbol:
                self._orders_in_flight[underlying] = now
                self.orders_in_flight.add(underlying)
        return True

    def _mark_order_in_flight(self, symbol: str, underlying: str | None = None) -> None:
        """Record a fresh in-flight order timestamp for symbol and optional underlying."""
        now = time.time()
        with self._orders_lock:
            self._orders_in_flight[symbol] = now
            if underlying and underlying != symbol:
                self._orders_in_flight[underlying] = now

    def _clear_order_in_flight(self, symbol: str) -> None:
        """Clear order in-flight marker for symbol and derived underlying key."""
        with self._orders_lock:
            self._orders_in_flight.pop(symbol, None)
            self.orders_in_flight.discard(symbol)
            try:
                underlying = self._normalize_symbol(symbol)
                if underlying and underlying != symbol:
                    self._orders_in_flight.pop(underlying, None)
                    self.orders_in_flight.discard(underlying)
            except Exception:
                LOGGER.exception("[CRITICAL] unhandled exception", exc_info=True)
                raise

    def _get_execution_state_machine(self, symbol: str) -> OrderStateMachine:
        """Return symbol state machine. Args: symbol. Returns: OrderStateMachine. Raises: none."""
        normalized = normalize_symbol(symbol)
        with self._execution_state_lock:
            if normalized not in self._execution_state_by_symbol:
                self._execution_state_by_symbol[normalized] = OrderStateMachine()
            return self._execution_state_by_symbol[normalized]

    def _transition_execution_state(
        self, symbol: str, new_state: ExecutionState
    ) -> bool:
        """Apply state transition. Args: symbol, new_state. Returns: bool. Raises: none."""
        machine = self._get_execution_state_machine(symbol)
        return machine.transition(new_state)

    def _reconcile_stale_execution_state(
        self, machine: "OrderStateMachine", normalized: str, *, trace_id: str | None
    ) -> None:
        """Recover a wedged execution state before it blocks a valid signal.

        Args: machine, normalized symbol, trace_id. Returns: none. Raises: none.
        ORDER_PENDING with no backing pending order (or aged past the timeout) is
        recovered to IDLE. POSITION_OPEN is recovered ONLY when the position
        manager confirms no open position exists; a real open position is never
        force-cleared here.
        """
        state = machine.state
        if state not in (ExecutionState.ORDER_PENDING, ExecutionState.POSITION_OPEN):
            return
        pm = getattr(self, "_position_manager", None)

        def _has_pending_order() -> bool:
            try:
                getter = getattr(pm, "get_pending_orders", None)
                if callable(getter):
                    return bool(getter(normalized))
            except Exception:  # noqa: BLE001 - reconciliation is best-effort
                return True  # fail safe: assume real, do not clear
            return False

        def _has_open_position() -> bool:
            try:
                checker = getattr(pm, "has_position", None) or getattr(
                    pm, "has_open_position", None
                )
                if callable(checker):
                    return bool(checker(normalized))
            except Exception:  # noqa: BLE001
                return True  # fail safe
            return False

        timeout_s = float(getattr(self, "_order_pending_timeout_seconds", 15.0) or 15.0)
        age = machine.state_age_seconds()

        if state == ExecutionState.ORDER_PENDING:
            backed = _has_pending_order() or _has_open_position()
            if not backed and age >= timeout_s:
                machine.force_idle(reason="stale_order_pending_no_active_order")
                self._logger.error(
                    "STALE_ORDER_PENDING_RECOVERED symbol=%s state_age_s=%.1f order_id=%s trace_id=%s",
                    normalized,
                    age,
                    machine.order_id,
                    trace_id,
                    extra={
                        "event": "STALE_ORDER_PENDING_RECOVERED",
                        "symbol": normalized,
                        "state_age_seconds": age,
                        "order_id": machine.order_id,
                        "trace_id": trace_id,
                    },
                )
        elif state == ExecutionState.POSITION_OPEN:
            if not _has_open_position():
                machine.force_idle(reason="stale_position_open_no_position")
                self._logger.error(
                    "STALE_POSITION_OPEN_RECOVERED symbol=%s state_age_s=%.1f trace_id=%s",
                    normalized,
                    age,
                    trace_id,
                    extra={
                        "event": "STALE_POSITION_OPEN_RECOVERED",
                        "symbol": normalized,
                        "state_age_seconds": age,
                        "trace_id": trace_id,
                    },
                )

    def _prepare_order_state_for_submission(
        self,
        symbol: str,
        *,
        trace_id: str | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Move final trade symbol through signal→order-pending lifecycle."""
        normalized = normalize_symbol(symbol)
        with self._execution_state_lock:
            machine = self._execution_state_by_symbol.setdefault(
                normalized,
                OrderStateMachine(),
            )
            # Reconcile a wedged state against real orders/positions before it
            # blocks an otherwise-valid signal (root cause of signal_state_rejected).
            self._reconcile_stale_execution_state(
                machine, normalized, trace_id=trace_id
            )
            before = machine.current_state_details()

            if not machine.can_accept_signal():
                return (
                    False,
                    "signal_state_rejected",
                    {
                        "before": before,
                        "after": machine.current_state_details(),
                    },
                )

            if machine.state in (ExecutionState.IDLE, ExecutionState.READY):
                if not machine.transition(
                    ExecutionState.SIGNAL_RECEIVED, trace_id=trace_id
                ):
                    return (
                        False,
                        "signal_state_rejected",
                        {
                            "before": before,
                            "after": machine.current_state_details(),
                        },
                    )

            if not machine.transition(
                ExecutionState.ORDER_PENDING, reason="order_submit", trace_id=trace_id
            ):
                return (
                    False,
                    "order_state_rejected",
                    {
                        "before": before,
                        "after": machine.current_state_details(),
                    },
                )

            return (
                True,
                "ok",
                {
                    "before": before,
                    "after": machine.current_state_details(),
                },
            )

    def _reset_execution_state(self, symbol: str) -> None:
        """Reset execution state to IDLE. Args: symbol. Returns: none. Raises: none."""
        machine = self._get_execution_state_machine(symbol)
        machine.force_idle()

    def _release_entry_guards(
        self, symbol: str, *, start_cooldown: bool, reason: str
    ) -> None:
        """Converge runner and order-manager guards from canonical lifecycle state."""
        self._reset_execution_state(symbol)
        releaser = getattr(self._order_manager, "release_entry_reservation", None)
        if callable(releaser):
            releaser(symbol, start_cooldown=start_cooldown)
        self._logger.info(
            "ENTRY_GUARDS_RELEASED symbol=%s reason=%s start_cooldown=%s",
            symbol,
            reason,
            start_cooldown,
            extra={
                "event": "ENTRY_GUARDS_RELEASED",
                "symbol": symbol,
                "reason": reason,
                "start_cooldown": start_cooldown,
            },
        )

    def _on_symbols_flat(self, symbols: list[str]) -> None:
        """Apply broker-confirmed flat state to brackets and entry guards."""
        for symbol in symbols or []:
            if self._bracket_manager is not None:
                try:
                    self._bracket_manager.reconcile_symbol_flat(symbol)
                except Exception as exc:  # noqa: BLE001
                    self._logger.warning(
                        "FLAT_SYMBOL_BRACKET_RECONCILE_FAILED symbol=%s error=%s",
                        symbol,
                        exc,
                    )
            try:
                self._release_entry_guards(
                    symbol,
                    start_cooldown=True,
                    reason="broker_position_flat",
                )
            except Exception as exc:  # noqa: BLE001 - keep other symbols converging
                self._logger.warning(
                    "FLAT_SYMBOL_GUARD_RECONCILE_FAILED symbol=%s error=%s",
                    symbol,
                    exc,
                )


    def _strategy_worker(self) -> None:
        """Consume events and run tick evaluation. Args: none. Returns: none. Raises: none."""
        for event in self._event_bus.consume():
            if not self._running:
                continue
            try:
                self._on_tick_safe(cast(Mapping[str, Any], event))
            except Exception as e:
                self._logger.error("Failure in StrategyRunner._strategy_worker: %s", e)

    def _is_market_open(self, now: datetime) -> bool:
        """Return True only when market state is OPEN."""
        try:
            now_ist = now.astimezone(_IST) if now.tzinfo else now.replace(tzinfo=_IST)
            within_session = dt_time(9, 15) <= now_ist.time() <= dt_time(15, 30)
            settings = get_settings()
            env_name = str(getattr(settings, "environment", "")).lower()
            if env_name == "production":
                return within_session and get_market_state() == MarketState.OPEN
            if bool(getattr(settings, "allow_offmarket_trading", False)):
                return True
            return within_session and get_market_state() == MarketState.OPEN
        except Exception as e:
            self._logger.warning(
                f"Market time check failed: {e}. Defaulting to CLOSED."
            )
            return False

    def _on_tick_from_bus(self, tick: Mapping[str, Any]) -> None:
        """Args: tick; Returns: none; Raises: none."""
        try:
            symbol_value = tick.get("symbol")
            trace_id = tick.get("trace_id")
            if not symbol_value:
                self._logger.debug(
                    "RUNNER_TICK_CONSUMED no_symbol",
                    extra={
                        "event": "RUNNER_TICK_CONSUMED",
                        "symbol": None,
                        "trace_id": trace_id,
                        "active_symbol": False,
                        "state_active": False,
                        "phase": None,
                        "reason_if_skipped": "missing_symbol",
                    },
                )
                return
            symbol = enforce_canonical(normalize_symbol(str(symbol_value)))
            active = symbol in self._active_symbols
            if symbol not in self._tracked_symbols:
                if active:
                    self._tracked_symbols.add(symbol)
                else:
                    self._logger.debug(
                        "RUNNER_TICK_CONSUMED symbol=%s skipped=untracked",
                        symbol,
                        extra={
                            "event": "RUNNER_TICK_CONSUMED",
                            "symbol": symbol,
                            "trace_id": trace_id,
                            "active_symbol": False,
                            "state_active": False,
                            "phase": self._data_phase.get(symbol),
                            "reason_if_skipped": "symbol_not_in_active_universe",
                        },
                    )
                    return
            price = tick.get("last_price") or tick.get("ltp")
            if not isinstance(price, (int, float)):
                self._logger.debug(
                    "RUNNER_TICK_CONSUMED symbol=%s skipped=no_price",
                    symbol,
                    extra={
                        "event": "RUNNER_TICK_CONSUMED",
                        "symbol": symbol,
                        "trace_id": trace_id,
                        "active_symbol": active,
                        "state_active": symbol in self._symbol_state,
                        "phase": self._data_phase.get(symbol),
                        "reason_if_skipped": "missing_or_invalid_price",
                    },
                )
                return
            self._logger.debug(
                "RUNNER_TICK_CONSUMED symbol=%s trace_id=%s price=%s",
                symbol,
                trace_id,
                price,
                extra={
                    "event": "RUNNER_TICK_CONSUMED",
                    "symbol": symbol,
                    "trace_id": trace_id,
                    "price": float(price),
                    "active_symbol": active,
                    "state_active": symbol in self._symbol_state,
                    "phase": self._data_phase.get(symbol),
                    "reason_if_skipped": None,
                },
            )
            self._on_tick_safe(
                {**dict(tick), "symbol": symbol, "last_price": float(price)}
            )
        except Exception as e:
            self._logger.error("Failure in StrategyRunner._on_tick_from_bus: %s", e)

    async def on_data(self, message: "Message") -> None:
        payload = dict(message.data or {})
        payload.setdefault("trace_id", f"bus-{time_module.monotonic_ns()}")
        if not payload.get("symbol"):
            token = payload.get("token") or payload.get("instrument_token")
            if token is not None and self._market_data is not None:
                symbol_map = getattr(self._market_data, "_symbol_by_token", {}) or {}
                resolved = symbol_map.get(int(token)) if str(token).isdigit() else None
                if resolved:
                    payload["symbol"] = resolved
        self.on_tick_event(payload)

    def on_tick_event(self, tick: dict[str, Any]) -> None:
        """Args: tick; Returns: none; Raises: none."""
        try:
            symbol = str(tick.get("symbol") or "")
            if not symbol:
                self._logger.info(
                    "RUNNER_EVAL_DECISION",
                    extra={
                        "event": "RUNNER_EVAL_DECISION",
                        "symbol": "UNKNOWN",
                        "trace_id": tick.get("trace_id"),
                        "stage": "message_ingress",
                        "allowed": False,
                        "reason": "missing_symbol",
                    },
                )
                return
            price = tick.get("last_price") or tick.get("ltp")
            try:
                price = float(price) if price is not None else None
            except (TypeError, ValueError):
                price = None
            if not isinstance(price, (int, float)) or price <= 0:
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="message_ingress",
                    reason="missing_price",
                    allowed=False,
                    trace_id=str(tick.get("trace_id") or ""),
                )
                return
            self._on_tick_safe({**tick, "symbol": symbol, "last_price": float(price)})
        except Exception as e:
            self._logger.error("Failure in StrategyRunner.on_tick_event: %s", e)

    def on_datahub_tick(self, tick: dict[str, Any]) -> None:
        """Consume a DataHub tick and report slow callback latency."""
        started = time.perf_counter()
        try:
            self.on_tick_event(tick)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            if duration_ms >= 50.0:
                symbol = normalize_symbol(str(tick.get("symbol") or ""))
                try:
                    route = self._entry_evaluation_route(symbol)
                    route_value = str(getattr(route, "value", route))
                except Exception:
                    route_value = "unknown"
                log_throttled(
                    self._logger,
                    f"runner_datahub_tick_slow:{symbol}:{route_value}",
                    "RUNNER_DATAHUB_TICK_SLOW symbol=%s route=%s duration_ms=%.1f",
                    symbol,
                    route_value,
                    duration_ms,
                    interval_sec=30.0,
                    level=logging.WARNING,
                    extra={
                        "event": "RUNNER_DATAHUB_TICK_SLOW",
                        "symbol": symbol,
                        "route": route_value,
                        "duration_ms": duration_ms,
                    },
                )

    def _with_temporal_ofi(
        self,
        symbol: str,
        tick: Mapping[str, Any],
        *,
        observed_at: float,
    ) -> dict[str, Any]:
        """Attach OFI from this tick's canonical WS book without changing tick truth."""
        payload = dict(tick)
        try:
            book_tick = payload
            depth = payload.get("depth")
            if (
                str(payload.get("source") or "").lower() in {"ws", "ws_full", "full", "websocket", "stream"}
                and payload.get("quote_update_version") not in (None, "", 0)
                and (
                    not isinstance(depth, Mapping)
                    or not depth.get("buy")
                    or not depth.get("sell")
                    or not (payload.get("bid") or payload.get("best_bid"))
                    or not (payload.get("ask") or payload.get("best_ask"))
                )
            ):
                # The callback may be LTP-only while DataHub already holds the
                # same tick's FULL book. Never combine distinct ticks or poll data.
                read_quote = getattr(getattr(self, "_data_hub", None), "get_quote", None)
                quote = read_quote(symbol, allow_pull=False) if callable(read_quote) else None
                if isinstance(quote, Mapping):
                    tick_ms = _extract_float(payload, "timestamp_ms")
                    quote_ms = _extract_float(quote, "timestamp_ms")
                    tick_token = payload.get("instrument_token") or payload.get("token")
                    quote_token = quote.get("instrument_token") or quote.get("token")
                    if (
                        str(quote.get("source") or "").lower() in {"ws", "ws_full", "full", "websocket", "stream"}
                        and quote.get("symbol") == symbol
                        and quote.get("quote_update_version") == payload["quote_update_version"]
                        and tick_token is not None
                        and str(tick_token) == str(quote_token)
                        and tick_ms is not None
                        and quote_ms is not None
                        and 0.0 <= tick_ms - quote_ms <= 100.0
                    ):
                        book_tick = {
                            **payload,
                            "bid": quote.get("bid") or quote.get("best_bid"),
                            "ask": quote.get("ask") or quote.get("best_ask"),
                            "depth": quote.get("depth"),
                        }
            payload.update(
                self._temporal_ofi.update(
                    symbol,
                    book_tick,
                    update_version=payload.get("quote_update_version"),
                    observed_at=observed_at,
                )
            )
            if payload.get("ofi_update_count_1s") == 0 and symbol.endswith(("CE", "PE")):
                book_depth = book_tick.get("depth")
                two_sided_book = bool(
                    isinstance(book_depth, Mapping)
                    and book_depth.get("buy")
                    and book_depth.get("sell")
                )
                log_throttled(
                    self._logger,
                    f"temporal_ofi_book_input:{symbol}",
                    "TEMPORAL_OFI_INPUT symbol=%s source=%s two_sided_book=%s "
                    "bid_ask=%s quote_version=%s updates_1s=0",
                    symbol,
                    book_tick.get("source"),
                    two_sided_book,
                    bool(
                        (book_tick.get("bid") or book_tick.get("best_bid"))
                        and (book_tick.get("ask") or book_tick.get("best_ask"))
                    ),
                    payload.get("quote_update_version"),
                    interval_sec=60.0,
                    level=logging.INFO,
                )
        except Exception as exc:
            self._logger.debug(
                "TEMPORAL_OFI_UPDATE_FAILED symbol=%s error=%s",
                symbol,
                exc,
            )
        return payload

    def _on_tick_safe(self, tick: Mapping[str, Any]) -> None:
        """Safe wrapper for _on_tick to handle exceptions."""
        symbol = tick.get("symbol")
        if not symbol:
            return

        try:
            normalized_symbol = enforce_canonical(normalize_symbol(str(symbol)))
            if normalized_symbol.count(":") != 1:
                raise RuntimeError(f"Malformed canonical symbol: {normalized_symbol}")
            # Reuse an upstream trace_id if the tick payload already carries one
            # (set by RunnerCallback or by an outer caller); otherwise mint here.
            trace_id = (
                tick.get("trace_id")
                or f"{normalized_symbol}-{time_module.monotonic_ns()}"
            )
            # Context-symbol readiness fires on every tick ingress with a constant
            # reason — pure steady-state noise on a memory-tight host. Throttle per
            # symbol (the message never changes, so nothing is lost).
            if self._is_context_symbol(
                normalized_symbol
            ) and self._should_log_throttled(
                f"global_readiness_ctx:{normalized_symbol}",
                float(
                    os.getenv("RUNNER_GLOBAL_READINESS_LOG_INTERVAL_SECONDS", "300")
                    or "300"
                ),
            ):
                self._logger.info(
                    "RUNNER_GLOBAL_READINESS_DECISION symbol=%s allowed=%s reason=%s trade_candidate=%s",
                    normalized_symbol,
                    True,
                    "context_symbol_snapshot_update",
                    False,
                    extra={
                        "event": "RUNNER_GLOBAL_READINESS_DECISION",
                        "symbol": normalized_symbol,
                        "trace_id": trace_id,
                        "stage": "tick_ingress",
                        "allowed": True,
                        "reason": "context_symbol_snapshot_update",
                        "trade_candidate": False,
                    },
                )
            # RUNNER_TICK_CONSUMED: the tick has been pulled off the event bus
            # and accepted by the runner's evaluation entry point.  This is the
            # canonical observability breakpoint between publication and
            # evaluation, independent of which caller invoked _on_tick_safe.
            try:
                _price_consumed = (
                    tick.get("last_price") or tick.get("ltp") or tick.get("price")
                )
                _phase = self._data_phase.get(normalized_symbol)
                _state_active = False
                _state_obj = self._symbol_state.get(normalized_symbol)
                if _state_obj is not None:
                    _state_active = bool(getattr(_state_obj, "active", False))
                self._logger.debug(
                    "RUNNER_TICK_CONSUMED symbol=%s trace_id=%s price=%s phase=%s",
                    normalized_symbol,
                    trace_id,
                    _price_consumed,
                    _phase,
                    extra={
                        "event": "RUNNER_TICK_CONSUMED",
                        "symbol": normalized_symbol,
                        "trace_id": trace_id,
                        "price": _price_consumed,
                        "active_symbol": normalized_symbol in self._active_symbols,
                        "state_active": _state_active,
                        "phase": _phase,
                        "reason_if_skipped": None,
                    },
                )
            except Exception:  # pragma: no cover - defensive
                pass
            now_mono = time.monotonic()
            self._last_tick_time_by_symbol[normalized_symbol] = time.time()
            ofi_started = time.perf_counter()
            self._last_tick[normalized_symbol] = self._with_temporal_ofi(
                normalized_symbol,
                tick,
                observed_at=now_mono,
            )
            ofi_duration_ms = (time.perf_counter() - ofi_started) * 1000.0
            if ofi_duration_ms >= 30.0:
                log_throttled(
                    self._logger,
                    f"runner_tick_ofi_slow:{normalized_symbol}",
                    "RUNNER_TICK_STAGE_SLOW stage=temporal_ofi symbol=%s duration_ms=%.1f",
                    normalized_symbol,
                    ofi_duration_ms,
                    interval_sec=30.0,
                    level=logging.WARNING,
                )
            if not hasattr(self, "_first_tick_ingested_symbols"):
                self._first_tick_ingested_symbols = set()
            if normalized_symbol not in self._first_tick_ingested_symbols:
                self._first_tick_ingested_symbols.add(normalized_symbol)
                history_count = len(
                    self._indicator_engine.get_history(normalized_symbol) or []
                )
                self._logger.info(
                    "RUNNER_TICK_INGESTED symbol=%s history_count=%d",
                    normalized_symbol,
                    history_count,
                    extra={
                        "event": "RUNNER_TICK_INGESTED",
                        "symbol": normalized_symbol,
                        "history_count": history_count,
                    },
                )
            # MDM remains the CandleEngine owner; after initial binding the
            # runner already holds the same engine object. Avoid redundant
            # symbol normalization and registry lookup on every live tick.
            if normalized_symbol not in self._candle_engines:
                self._mirror_authoritative_candle_engine(normalized_symbol)
            self._last_tick_seen_ts = now_mono
            self._runner_tick_received_count = (
                int(getattr(self, "_runner_tick_received_count", 0) or 0) + 1
            )
            self._last_runner_tick_received_at = now_mono
            if self._is_selected_option_symbol(normalized_symbol):
                self._last_selected_option_tick_ts = now_mono

            # ── OBSERVABILITY ────────────────────────────────────────────────
            # Pipeline candles are populated exclusively by MDM's closed bars
            # (MarketDataManager._publish_closed_bar → _push_bar_to_pipeline).
            # The former pipeline.on_tick feed here was a second live candle
            # builder racing MDM's feed, causing out-of-order candle drops.
            self._logger.debug(
                "TICK_RECEIVED symbol=%s ltp=%s",
                normalized_symbol,
                tick.get("ltp") or tick.get("last_price", "?"),
            )
            watchdog_started = time.perf_counter()
            self._run_health_watchdog_on_cadence()
            watchdog_duration_ms = (time.perf_counter() - watchdog_started) * 1000.0
            if watchdog_duration_ms >= 30.0:
                log_throttled(
                    self._logger,
                    f"runner_tick_watchdog_dispatch_slow:{normalized_symbol}",
                    "RUNNER_TICK_STAGE_SLOW stage=watchdog_dispatch "
                    "symbol=%s duration_ms=%.1f",
                    normalized_symbol,
                    watchdog_duration_ms,
                    interval_sec=30.0,
                    level=logging.WARNING,
                )
            self._logger.debug(
                "PIPELINE_OK",
                extra={"symbol": normalized_symbol, "state": str(self._runner_state)},
            )
            self._eval_counter += 1
            self._runner_tick_counter = getattr(self, "_runner_tick_counter", 0) + 1
            skip_inline_duplicate = False
            with self._eval_gate_lock:
                last_eval = self._last_eval_ts[normalized_symbol]
                if now_mono - last_eval < 0.05:
                    skip_inline_duplicate = True
                else:
                    self._last_eval_ts[normalized_symbol] = now_mono
            self._logger.debug(
                "STRATEGY_RECEIVED_TICK",
                extra={"event": "strategy_received_tick", "symbol": normalized_symbol},
            )
            if normalized_symbol not in self._first_tick_logged_symbols:
                self._first_tick_logged_symbols.add(normalized_symbol)
                self._logger.info(
                    "RUNNER_TICK_ACCEPTED symbol=%s trace_id=%s tick_price=%s first_tick=%s",
                    normalized_symbol,
                    trace_id,
                    tick.get("last_price") or tick.get("ltp"),
                    True,
                    extra={
                        "event": "RUNNER_TICK_ACCEPTED",
                        "symbol": normalized_symbol,
                        "trace_id": trace_id,
                        "tick_price": tick.get("last_price") or tick.get("ltp"),
                        "first_tick": True,
                    },
                )
            elif self._should_log_throttled(
                f"runner_tick_accepted_debug:{normalized_symbol}",
                self._tick_log_throttle_seconds,
            ):
                self._logger.debug(
                    "RUNNER_TICK_ACCEPTED symbol=%s trace_id=%s tick_price=%s first_tick=%s",
                    normalized_symbol,
                    trace_id,
                    tick.get("last_price") or tick.get("ltp"),
                    False,
                )

            # 🚨 FIX: Legacy ensure_valid_data() block completely removed.
            # We no longer pause live tick processing to attempt blocking historical
            # backfills. Ticks will now flow directly into Phase 0/1/4 so the
            # OneMinuteBarBuilder can construct live candles autonomously.

            # Category-1 tick/strategy separation.
            #
            # POSITION_MANAGEMENT: protection ONLY, synchronously, right here.
            # Stop-loss / take-profit / trailing must never wait behind a busy
            # entry evaluation, so this route no longer runs the full heavy
            # _on_tick body at all -- just the extracted protective phase.
            #
            # OPTION_CANDIDATE / UNDERLYING / CONTEXT_ONLY: the heavy body is
            # coalesced to latest state and executed on the dedicated
            # single-worker executor, off the MDM/main event loop.
            route = self._entry_evaluation_route(normalized_symbol)
            if route == EntryEvaluationRoute.POSITION_MANAGEMENT:
                self._handle_position_tick_protection(
                    normalized_symbol,
                    {**dict(tick), "trace_id": trace_id},
                )
                return
            if route in _ENTRY_EVAL_COALESCED_ROUTES:
                # Protection still runs immediately for every tick, on this
                # thread, before the heavy evaluation is deferred -- the
                # bracket manager must see every tick regardless of route.
                self._handle_position_tick_protection(
                    normalized_symbol,
                    {**dict(tick), "trace_id": trace_id},
                )
                if route == EntryEvaluationRoute.OPTION_CANDIDATE:
                    self._entry_eligible_tick_count = (
                        int(getattr(self, "_entry_eligible_tick_count", 0) or 0) + 1
                    )
                    self._last_entry_eligible_tick_at = now_mono
                self._notify_entry_eval_pending(normalized_symbol, trace_id=trace_id)
                return
            if skip_inline_duplicate:
                return

            with self._eval_gate_lock:
                if normalized_symbol in self._eval_in_progress_symbols:
                    return
                self._eval_in_progress_symbols.add(normalized_symbol)
            with self._eval_queue_lock:
                self._eval_queue_depth += 1
                self._eval_queue_peak = max(
                    self._eval_queue_peak,
                    self._eval_queue_depth,
                )
                eval_queue_depth = self._eval_queue_depth
                eval_queue_peak = self._eval_queue_peak
            now_queue_log = time.monotonic()
            if now_queue_log - self._last_eval_queue_log_ts > 10.0:
                self._logger.debug(
                    "EvalQueue depth=%d peak=%d",
                    eval_queue_depth,
                    eval_queue_peak,
                    extra={"event": "eval_queue_stats"},
                )
                self._last_eval_queue_log_ts = now_queue_log
            try:
                self._on_tick(normalized_symbol, {**dict(tick), "trace_id": trace_id})
            finally:
                with self._eval_queue_lock:
                    self._eval_queue_depth = max(0, self._eval_queue_depth - 1)
                with self._eval_gate_lock:
                    self._eval_in_progress_symbols.discard(normalized_symbol)
        except Exception as exc:
            from nifty_scalper_bot.data.source import DataIntegrityError as _DIErr

            if isinstance(exc, _DIErr):
                # Stale/out-of-order candle contaminating the live stream is
                # quarantined by the engine's monotonic guard; treat it as a
                # dropped candle (throttled warning), not a repeating CRITICAL
                # storm per tick (2026-07-10: hundreds of _on_tick criticals
                # from one 09:39 candle arriving after 11:16).
                if self._should_log_throttled(f"candle_ooo:{symbol}", 60.0):
                    self._logger.warning(
                        "candle_out_of_order symbol=%s dropped=%s",
                        symbol,
                        exc,
                        extra={"event": "candle_out_of_order", "symbol": symbol},
                    )
            else:
                LOGGER.error(
                    "Critical error in _on_tick for %s: %s",
                    symbol,
                    exc,
                    exc_info=True,
                )
        finally:
            now = time.monotonic()
            report_started = time.perf_counter()
            self._emit_composite_reports()
            report_duration_ms = (time.perf_counter() - report_started) * 1000.0
            if report_duration_ms >= 30.0:
                log_throttled(
                    self._logger,
                    f"runner_tick_reports_slow:{symbol}",
                    "RUNNER_TICK_STAGE_SLOW stage=composite_reports "
                    "symbol=%s duration_ms=%.1f",
                    symbol,
                    report_duration_ms,
                    interval_sec=30.0,
                    level=logging.WARNING,
                )
            if now - self._last_summary_log >= 60.0:
                # StrategyManager owns canonical regime vetoes. Read only its
                # cumulative count and report the interval delta; strategy
                # subtype ineligibility is a distinct no-vote metric.
                counter_getter = getattr(
                    self._strategy_manager, "get_regime_hard_block_count", None
                )
                if callable(counter_getter):
                    try:
                        current = max(0, int(counter_getter()))
                        previous = self._last_regime_hard_block_count
                        self._regime_block_counter = (
                            current - previous if current >= previous else current
                        )
                        self._last_regime_hard_block_count = current
                    except Exception:  # noqa: BLE001 - telemetry cannot interrupt exits
                        self._logger.warning(
                            "ENGINE_REGIME_COUNTER_UNAVAILABLE",
                            extra={"event": "ENGINE_REGIME_COUNTER_UNAVAILABLE"},
                        )
                self._logger.info(
                    "ENGINE_SUMMARY evals=%d evals_semantics=legacy_activity "
                    "runner_ticks=%d phase9_evals=%d candidate_generated=%d "
                    "approved_candidates=%d regime_blocks=%d capital_blocks=%d "
                    "runner_state=%s",
                    self._eval_counter,
                    getattr(self, "_runner_tick_counter", 0),
                    getattr(self, "_phase9_eval_counter", 0),
                    self._candidate_counter,
                    self._structural_approved_counter,
                    self._regime_block_counter,
                    self._capital_block_counter,
                    str(self._runner_state),
                    extra={
                        "evals": self._eval_counter,
                        "evals_semantics": "legacy_activity",
                        "runner_ticks": getattr(self, "_runner_tick_counter", 0),
                        "phase9_evals": getattr(self, "_phase9_eval_counter", 0),
                        "candidate_generated": self._candidate_counter,
                        "approved_candidates": self._structural_approved_counter,
                        "regime_blocks": self._regime_block_counter,
                        "regime_blocks_semantics": "strategy_manager_option_eval_vetoes_per_interval",
                        "capital_blocks": self._capital_block_counter,
                        "runner_state": str(self._runner_state),
                    },
                )
                self._eval_counter = 0
                self._runner_tick_counter = 0
                self._phase9_eval_counter = 0
                self._candidate_counter = 0
                self._structural_approved_counter = 0
                self._regime_block_counter = 0
                self._capital_block_counter = 0
                self._last_summary_log = now

    # ==================== ENTRY-EVAL COALESCING (Category 1) ====================
    # Routing:
    #   POSITION_MANAGEMENT
    #       -> protection-only, synchronous on the ingestion path. Never runs
    #          the heavy _on_tick body and never enters the coalescer.
    #   OPTION_CANDIDATE / UNDERLYING / CONTEXT_ONLY
    #       -> heavy evaluation coalesced to latest state and executed on the
    #          dedicated single-worker executor, off the MDM/main event loop.
    # MDM/DataHub tick ingestion, CandleEngine updates and protective/bracket
    # handling all remain synchronous and ordered -- this changes *when* and
    # *on which thread* the heavy phase9 body runs, never *what* it does.

    def _handle_position_tick_protection(
        self, symbol: str, tick: Mapping[str, Any]
    ) -> None:
        """Protective/open-position lifecycle handling only (former PHASE -1).

        Forwards the tick to the bracket manager, which monitors SL/TP/
        trailing for ALL active positions and MUST receive every tick
        regardless of market hours, stale-tick status, or any other
        condition -- without this, stop losses and take profits never fire.

        This runs synchronously on the ingestion path and is NEVER routed to
        the entry-evaluation worker. Extracted mechanically from _on_tick:
        stop/target/trailing rules, exit quantity, exit idempotency, bracket
        transitions and exception semantics are unchanged; broker submission
        runs on the bracket manager's single-worker exit dispatcher.
        Args: symbol, tick. Returns: none. Raises: none.
        """
        if self._bracket_manager:
            try:
                _ltp_raw = (
                    tick.get("ltp")
                    or tick.get("last_price")
                    or tick.get("price")
                    or 0.0
                )
                _ltp = float(_ltp_raw)
                if _ltp > 0:
                    self._bracket_manager.on_tick(
                        symbol,
                        _ltp,
                        tick_exchange_epoch(tick),
                        defer_submission=True,
                        tick=tick,
                    )
                    tick_err_map = getattr(
                        self._bracket_manager, "_tick_error_logged", None
                    )
                    if isinstance(tick_err_map, dict):
                        tick_err_map[symbol] = False
            except Exception as _bm_err:
                tick_err_map = getattr(
                    self._bracket_manager, "_tick_error_logged", None
                )
                already_logged = bool(
                    isinstance(tick_err_map, dict) and tick_err_map.get(symbol)
                )
                if not already_logged:
                    self._logger.error(
                        "Bracket tick handler error",
                        extra={
                            "event": "bracket_tick_handler_error",
                            "symbol": symbol,
                            "error": str(_bm_err),
                        },
                    )
                    if isinstance(tick_err_map, dict):
                        tick_err_map[symbol] = True

    def attach_runtime_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach the authoritative application event loop used for entry drains.

        Called once by canonical async startup, on the running application
        loop, before live tick subscriptions can deliver ticks. Ticks arrive
        on background websocket/drain threads that have no loop of their own,
        so the drain can only be scheduled onto a loop explicitly handed over
        here -- the Runner never infers or creates one.
        Args: loop. Returns: none. Raises: RuntimeError on a closed or
        non-running loop.
        """
        if loop.is_closed():
            raise RuntimeError("cannot attach closed runtime loop")
        if not loop.is_running():
            raise RuntimeError("runtime loop must be running")
        self._main_loop = loop
        self._runtime_loop_attached = True
        # Recover any work that was marked pending before the loop existed.
        with self._eval_gate_lock:
            should_recover = (
                bool(self._pending_entry_eval_symbols)
                and not self._entry_eval_active
                and not self._entry_eval_drain_scheduled
                and not self._entry_eval_shutdown
            )
            if should_recover:
                self._entry_eval_drain_scheduled = True
        if should_recover and not self._schedule_entry_eval_drain():
            with self._eval_gate_lock:
                self._entry_eval_drain_scheduled = False

    def _schedule_entry_eval_drain(self) -> bool:
        """Schedule exactly one entry-eval drain on the attached runtime loop.

        Only ever schedules onto the explicitly attached live loop: it does
        not discover, create or replace a loop, and never runs evaluation
        inline. Returns True when a drain was scheduled.
        Args: none. Returns: bool. Raises: none.
        """
        loop = self._main_loop
        if loop is None or loop.is_closed():
            return False
        if not loop.is_running() and not self._runtime_loop_attached:
            # A loop that was never handed over by attach_runtime_loop() and
            # is not currently running may be a dormant/inferred loop -- never
            # schedule onto it. The attached loop is authoritative (attach
            # itself requires a running loop), so it may be queued onto with
            # call_soon_threadsafe even between pump slices; the callback runs
            # the next time the loop is driven. Evaluation is never inline.
            return False
        try:

            def _start_drain() -> None:
                try:
                    safe_task(self._drain_pending_entry_evaluations())
                except Exception:
                    with self._eval_gate_lock:
                        self._entry_eval_drain_scheduled = False

            loop.call_soon_threadsafe(_start_drain)
            return True
        except RuntimeError:
            # Loop closed between the check and the submission.
            return False
        except Exception:
            return False

    def _notify_entry_eval_pending(
        self, symbol: str, *, trace_id: str | None = None
    ) -> None:
        """Mark a new-entry candidate pending and schedule at most one bounded
        drain. Must stay cheap: no strategy evaluation happens here.
        Args: symbol, trace_id. Returns: none. Raises: none (fails closed by
        logging and leaving the symbol pending on any scheduling error).
        """
        try:
            with self._eval_gate_lock:
                if self._entry_eval_shutdown:
                    return
                self._entry_eval_generation_by_symbol[symbol] += 1
                generation = self._entry_eval_generation_by_symbol[symbol]
                already_pending = symbol in self._pending_entry_eval_symbols
                if (
                    not already_pending
                    and not self._pending_entry_eval_symbols
                    and not self._entry_eval_active
                ):
                    self._entry_eval_last_progress_ts = time.monotonic()
                self._pending_entry_eval_symbols.add(symbol)
                self._entry_eval_enqueue_count = (
                    int(getattr(self, "_entry_eval_enqueue_count", 0) or 0) + 1
                )
                self._last_entry_eval_enqueued_at = time.monotonic()
                if trace_id:
                    self._entry_eval_trace_id_by_symbol[symbol] = trace_id
                should_schedule = (
                    not self._entry_eval_drain_scheduled and not self._entry_eval_active
                )
                if should_schedule:
                    self._entry_eval_drain_scheduled = True
            self._logger.debug(
                "ENTRY_EVAL_COALESCED symbol=%s generation=%d already_pending=%s",
                symbol,
                generation,
                already_pending,
                extra={
                    "event": "ENTRY_EVAL_COALESCED",
                    "symbol": symbol,
                    "generation": generation,
                    "already_pending": already_pending,
                    "trace_id": trace_id,
                },
            )
            if should_schedule and not self._schedule_entry_eval_drain():
                # No running loop reachable. The symbol STAYS pending and is
                # retried by a later tick or an explicit scheduler recovery.
                # Never run heavy evaluation inline on the ingestion path,
                # and never asyncio.run() here.
                loop = self._main_loop
                with self._eval_gate_lock:
                    self._entry_eval_drain_scheduled = False
                log_throttled(
                    self._logger,
                    "entry_eval_scheduler_unavailable",
                    "ENTRY_EVAL_SCHEDULER_UNAVAILABLE symbol=%s generation=%d"
                    % (symbol, generation),
                    interval_sec=30.0,
                    extra={
                        "event": "ENTRY_EVAL_SCHEDULER_UNAVAILABLE",
                        "symbol": symbol,
                        "generation": generation,
                        "loop_present": loop is not None,
                        "loop_closed": bool(loop is not None and loop.is_closed()),
                        "loop_running": bool(
                            loop is not None
                            and not loop.is_closed()
                            and loop.is_running()
                        ),
                        "runtime_loop_attached": loop is not None,
                        "shutdown_state": self._entry_eval_shutdown,
                        "trace_id": trace_id,
                    },
                )
        except Exception as exc:  # noqa: BLE001 - must never crash MDM ingestion
            with self._eval_gate_lock:
                self._entry_eval_drain_scheduled = False
            self._logger.error(
                "ENTRY_EVAL_SCHEDULE_FAILED symbol=%s error_type=%s",
                symbol,
                type(exc).__name__,
                extra={
                    "event": "ENTRY_EVAL_SCHEDULE_FAILED",
                    "symbol": symbol,
                    "error_type": type(exc).__name__,
                    "trace_id": trace_id,
                },
            )

    _entry_eval_liveness_snapshot = _entry_eval_liveness_snapshot

    _disarm_stalled_entry_worker_if_needed = _disarm_stalled_entry_worker_if_needed

    async def _drain_pending_entry_evaluations(self) -> None:
        """Single-flight bounded drain of pending new-entry candidates.
        Reads the latest canonical tick per symbol (never the stale payload
        captured at notification time). Args: none. Returns: none.
        Raises: none (isolates one symbol's failure from the rest).
        """
        with self._eval_gate_lock:
            if self._entry_eval_active or self._entry_eval_shutdown:
                return
            self._entry_eval_active = True
            self._entry_eval_drain_scheduled = False
            self._entry_eval_last_progress_ts = time.monotonic()
            # ONE bounded batch per invocation: snapshot and clear. Symbols
            # that receive newer ticks during this batch are re-added below
            # and handled by exactly one follow-up drain, so a continuously
            # busy symbol can never monopolise the drain (no `while True`).
            pending = tuple(sorted(self._pending_entry_eval_symbols))
            self._pending_entry_eval_symbols.clear()
            captured = {
                sym: self._entry_eval_generation_by_symbol[sym] for sym in pending
            }
            captured_trace = {
                sym: self._entry_eval_trace_id_by_symbol.get(sym) for sym in pending
            }
        drain_started = time.monotonic()
        processed = 0
        rescheduled = 0
        loop = asyncio.get_running_loop()
        try:
            for symbol in pending:
                if self._entry_eval_shutdown:
                    break
                try:
                    with self._eval_gate_lock:
                        self._entry_eval_active_started_at = time.monotonic()
                        self._entry_eval_active_symbol = symbol
                        self._entry_eval_active_phase = "evaluate_latest_state"
                    # Heavy phase9 body runs on the dedicated single worker,
                    # NOT on this event loop -- tick drain, candle updates and
                    # heartbeat keep running while it executes. One symbol at
                    # a time (max_workers=1 plus the single-flight drain), so
                    # no concurrent evaluation of the same or another symbol.
                    await loop.run_in_executor(
                        self._entry_eval_executor,
                        functools.partial(
                            self._evaluate_entry_from_latest_state,
                            symbol,
                            trace_id=captured_trace.get(symbol),
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 - isolate one symbol
                    self._logger.error(
                        "SIGNAL_EVALUATION_FAILURE symbol=%s error_type=%s",
                        symbol,
                        type(exc).__name__,
                        extra={
                            "event": "SIGNAL_EVALUATION_FAILURE",
                            "symbol": symbol,
                            "error_type": type(exc).__name__,
                        },
                    )
                finally:
                    with self._eval_gate_lock:
                        self._entry_eval_active_started_at = None
                        self._entry_eval_active_symbol = None
                        self._entry_eval_active_phase = None
                        self._entry_eval_last_progress_ts = time.monotonic()
                    processed += 1
                    with self._eval_gate_lock:
                        self._entry_eval_drained_generation[symbol] = captured[symbol]
                        if (
                            self._entry_eval_generation_by_symbol[symbol]
                            != captured[symbol]
                            and not self._entry_eval_shutdown
                        ):
                            self._pending_entry_eval_symbols.add(symbol)
                            rescheduled += 1
        finally:
            with self._eval_gate_lock:
                self._entry_eval_active = False
                self._entry_eval_active_started_at = None
                self._entry_eval_active_symbol = None
                self._entry_eval_active_phase = None
                needs_next = bool(self._pending_entry_eval_symbols) and not (
                    self._entry_eval_shutdown
                )
                if needs_next and not self._entry_eval_drain_scheduled:
                    self._entry_eval_drain_scheduled = True
                else:
                    needs_next = False
                self._entry_eval_drain_count += 1
                self._entry_eval_reschedule_count += rescheduled
                self._entry_eval_last_progress_ts = time.monotonic()
            duration_ms = (time.monotonic() - drain_started) * 1000.0
            self._logger.debug(
                "ENTRY_EVAL_DRAIN pending_count=%d processed_count=%d "
                "rescheduled_count=%d duration_ms=%.1f",
                len(pending),
                processed,
                rescheduled,
                duration_ms,
                extra={
                    "event": "ENTRY_EVAL_DRAIN",
                    "pending_count": len(pending),
                    "processed_count": processed,
                    "rescheduled_count": rescheduled,
                    "duration_ms": round(duration_ms, 1),
                    "active_basket_size": len(getattr(self, "_active_symbols", ())),
                },
            )
            if needs_next and not self._schedule_entry_eval_drain():
                with self._eval_gate_lock:
                    self._entry_eval_drain_scheduled = False

    def _evaluate_entry_from_latest_state(
        self,
        symbol: str,
        *,
        trace_id: str | None = None,
    ) -> None:
        """Evaluate one coalesced new-entry candidate using the latest
        canonical tick (not a stale payload captured at notification time).
        Delegates to the existing, unmodified heavy _on_tick body -- no
        strategy/risk/order behaviour changes here. Args: symbol, trace_id.
        Returns: none. Raises: propagates to the drain's per-symbol isolation.
        """
        if self._entry_eval_shutdown:
            return
        latest_tick = self._last_tick.get(symbol)
        if not latest_tick:
            # No canonical tick observed yet for this symbol; nothing to
            # evaluate against. Same "missing state" outcome _on_tick already
            # produces when it cannot resolve a price.
            return
        # Re-assert canonical symbol authority on the worker: between the tick
        # that marked this symbol pending and this evaluation, the basket may
        # have rolled to a new subscription generation / a different selected
        # contract. _entry_evaluation_route is the existing single authority
        # (role, active basket, selected-candidate status) -- if the symbol is
        # no longer an entry candidate, skip rather than trade a stale one.
        route = self._entry_evaluation_route(symbol)
        if route not in _ENTRY_EVAL_COALESCED_ROUTES:
            self._logger.debug(
                "ENTRY_EVAL_SKIPPED_SUPERSEDED symbol=%s route=%s",
                symbol,
                getattr(route, "value", route),
                extra={
                    "event": "ENTRY_EVAL_SKIPPED_SUPERSEDED",
                    "symbol": symbol,
                    "route": getattr(route, "value", str(route)),
                    "trace_id": trace_id,
                },
            )
            return
        self._entry_eval_started_count = (
            int(getattr(self, "_entry_eval_started_count", 0) or 0) + 1
        )
        self._last_entry_eval_started_at = time.monotonic()
        tick_payload = dict(latest_tick)
        tick_payload["trace_id"] = (
            trace_id or tick_payload.get("trace_id") or f"{symbol}-drain"
        )
        # Protection already ran synchronously in _on_tick_safe when this tick
        # was ingested, so _on_tick must not run it a second time.
        tick_payload["_protection_already_handled"] = True
        self._on_tick(symbol, tick_payload)
        self._entry_eval_completed_count = (
            int(getattr(self, "_entry_eval_completed_count", 0) or 0) + 1
        )
        self._last_entry_eval_completed_at = time.monotonic()
        if route == EntryEvaluationRoute.OPTION_CANDIDATE:
            self._selected_candidate_eval_completed_count = (
                int(getattr(self, "_selected_candidate_eval_completed_count", 0) or 0)
                + 1
            )
            self._last_selected_candidate_eval_completed_ts = (
                self._last_entry_eval_completed_at
            )
            self._clear_entry_eval_stall_after_selected_eval()

    def _run_health_watchdog_on_cadence(self) -> None:
        """Dispatch the health watchdog off-thread at most once per interval.

        _health_watchdog() was invoked for EVERY accepted tick from inside
        _on_tick_safe, i.e. synchronously on the market-data tick thread. It
        scans all active symbols and can perform bar hydration, historical
        repair, MDM history ingestion and stale-symbol recovery assessment,
        which produced indivisible 176-1,088 ms tick callbacks. The tick drain
        budget cannot pre-empt that: it is only checked BETWEEN processed ticks,
        never inside one callback.

        Gating by cadence makes health scanning independent of tick frequency.
        The accepted scan runs in the runtime executor so history/hydration
        work cannot block either the synchronous tick callback or the event
        loop that drains queued ticks. Overlap remains prohibited.
        Args: none. Returns: none. Raises: none.
        """
        now = time.monotonic()
        interval = self._health_watchdog_interval_s
        with self._health_watchdog_lock:
            if self._health_watchdog_running:
                self._health_watchdog_skipped += 1
                return
            if (now - self._health_watchdog_last_run) < interval:
                self._health_watchdog_skipped += 1
                return
            self._health_watchdog_running = True
            self._health_watchdog_last_run = now

        def _run() -> None:
            try:
                self._health_watchdog()
            except Exception:
                self._logger.exception("HEALTH_WATCHDOG_FAILED")
            finally:
                duration_ms = (time.monotonic() - now) * 1000.0
                with self._health_watchdog_lock:
                    self._health_watchdog_running = False
                    skipped = self._health_watchdog_skipped
                    self._health_watchdog_skipped = 0
                if duration_ms >= 100.0:
                    log_throttled(
                        self._logger,
                        "health_watchdog_slow",
                        "HEALTH_WATCHDOG_SLOW duration_ms=%.1f ticks_skipped=%d interval_s=%.1f"
                        % (duration_ms, skipped, interval),
                        interval_sec=60.0,
                        level=logging.WARNING,
                        extra={
                            "event": "HEALTH_WATCHDOG_SLOW",
                            "duration_ms": round(duration_ms, 1),
                            "ticks_skipped": skipped,
                            "interval_s": interval,
                        },
                    )

        runtime_loop = self._main_loop
        if (
            runtime_loop is not None
            and runtime_loop.is_running()
            and not runtime_loop.is_closed()
        ):
            watchdog_coro = asyncio.to_thread(_run)
            try:
                asyncio.run_coroutine_threadsafe(watchdog_coro, runtime_loop)
                return
            except RuntimeError:
                watchdog_coro.close()
        try:
            threading.Thread(
                target=_run,
                name="strategy-health-watchdog",
                daemon=True,
            ).start()
        except Exception:
            with self._health_watchdog_lock:
                self._health_watchdog_running = False
            self._logger.exception("HEALTH_WATCHDOG_DISPATCH_FAILED")

    def _health_watchdog(self) -> None:
        """Args: none; Returns: none; Raises: none."""
        now = time.monotonic()
        market_open = is_market_open_now()
        tick_flowing = (now - self._last_tick_seen_ts) <= 5.0
        worker_state = self._entry_eval_liveness_snapshot(now)
        worker_stalled = bool(worker_state.get("worker_stalled"))
        if self.ready and tick_flowing and worker_stalled:
            if not market_open:
                log_throttled(
                    self._logger,
                    "strategy_stall_check_skipped_market_closed",
                    "STALL_CHECK_SKIPPED reason=market_closed",
                    interval_sec=300.0,
                    level=logging.DEBUG,
                    extra={
                        "event": "STALL_CHECK_SKIPPED",
                        "reason": "market_closed",
                    },
                )
            else:
                stall_sec = max(
                    float(worker_state.get("drain_active_age_s") or 0.0),
                    float(worker_state.get("last_progress_age_s") or 0.0),
                )
                log_throttled(
                    self._logger,
                    "health_watchdog_genuine_stall",
                    "Entry evaluation worker stalled while work is outstanding",
                    interval_sec=120.0,
                    level=logging.WARNING,
                    extra={
                        "event": "strategy_eval_stall",
                        "stall_sec": round(stall_sec, 1),
                        **worker_state,
                    },
                )
                self._disarm_stalled_entry_worker_if_needed(worker_state)
                if not self._eval_stall_recovery_attempted:
                    self._eval_stall_recovery_attempted = True
                    self._recover_strategy_eval_stall_once(now)
        elif self._eval_stall_recovery_attempted and not worker_stalled:
            self._eval_stall_recovery_attempted = False

        now_wall = time.time()
        stale_reasons: dict[str, str] = {}
        active_option_symbols = {
            normalize_symbol(str(sym))
            for sym in (getattr(self, "_active_option_symbols", set()) or set())
            if sym
        }
        required_live_symbols: set[str] | None = None
        required_symbols_getter = getattr(
            self._market_data, "_required_live_symbols", None
        )
        if callable(required_symbols_getter):
            try:
                required_live_symbols = {
                    normalize_symbol(str(sym))
                    for sym in (required_symbols_getter() or set())
                    if sym
                }
            except Exception:
                self._logger.exception(
                    "CRITICAL: Failure in StrategyRunner._health_watchdog.required_symbols"
                )
                required_live_symbols = None
        live_tick_age = getattr(self._market_data, "time_since_last_live_ws_tick", None)
        classify_live_tick = getattr(
            self._market_data, "classify_live_tick_readiness", None
        )

        def _mark_stale(symbol: str, reason: str) -> None:
            stale_reasons.setdefault(normalize_symbol(str(symbol)), reason)

        def _resolve_mdm_token(symbol: str) -> int | None:
            resolver = getattr(self._market_data, "current_live_token", None)
            if callable(resolver):
                try:
                    token = resolver(symbol)
                    return int(token) if token is not None else None
                except Exception:
                    self._logger.exception(
                        "CRITICAL: Failure in StrategyRunner._health_watchdog.token_resolve for %s",
                        symbol,
                    )
                    return None
            for attr in ("_symbol_to_token", "_token_by_symbol"):
                mapping = getattr(self._market_data, attr, None)
                if isinstance(mapping, dict):
                    token = mapping.get(symbol)
                    if token is not None:
                        try:
                            return int(token)
                        except (TypeError, ValueError):
                            return None
            return None

        def _mdm_required_freshness(symbol: str) -> tuple[bool, float | None, str]:
            symbol_stale_threshold = stale_threshold_for_symbol(symbol, market_open)
            token = _resolve_mdm_token(symbol)
            if callable(classify_live_tick) and token is not None:
                try:
                    readiness = classify_live_tick(
                        symbol, token, max_age_s=symbol_stale_threshold
                    )
                except Exception:
                    self._logger.exception(
                        "CRITICAL: Failure in StrategyRunner._health_watchdog.live_tick_readiness for %s",
                        symbol,
                    )
                else:
                    reason = str(readiness.get("reason") or "unknown")
                    age = readiness.get("tick_age_s")
                    try:
                        age_value = float(age) if age is not None else None
                    except (TypeError, ValueError):
                        age_value = None
                    return bool(readiness.get("ready")), age_value, reason
            if callable(live_tick_age):
                try:
                    age = live_tick_age(symbol)
                except Exception:
                    self._logger.exception(
                        "CRITICAL: Failure in StrategyRunner._health_watchdog.live_tick_age for %s",
                        symbol,
                    )
                else:
                    if age is None:
                        return False, None, "never_received_tick"
                    age_value = float(age)
                    if age_value > symbol_stale_threshold:
                        return False, age_value, "tick_stale"
                    return True, age_value, "ready"
            return False, None, "live_tick_readiness_unavailable"

        for required_symbol in sorted(required_live_symbols or set()):
            ready, _age, reason = _mdm_required_freshness(required_symbol)
            if not ready:
                _mark_stale(required_symbol, reason)

        watchdog_symbols = set(self._candle_engines)
        if required_live_symbols is not None:
            watchdog_symbols.update(required_live_symbols)
        for symbol in sorted(watchdog_symbols):
            self._mirror_authoritative_candle_engine(symbol)
            if (
                required_live_symbols is not None
                and symbol not in required_live_symbols
            ):
                if self._should_log_throttled(
                    f"ws_stale_skipped_not_required:{symbol}", 300.0
                ):
                    self._logger.debug(
                        "WS_STALE_SKIPPED symbol=%s reason=outside_required_live_symbols",
                        symbol,
                        extra={
                            "event": "WS_STALE_SKIPPED",
                            "symbol": symbol,
                            "reason": "outside_required_live_symbols",
                        },
                    )
                continue
            if symbol not in self._active_symbols:
                last_tick_ts = float(
                    self._last_tick_time_by_symbol.get(symbol, 0.0) or 0.0
                )
                has_recent_tick = (
                    last_tick_ts > 0 and (now_wall - last_tick_ts) <= 120.0
                )

                if has_recent_tick and symbol in self._tracked_symbols:
                    self._active_symbols.add(symbol)
                    self._logger.info(
                        "SYMBOL_REACTIVATED_FROM_LIVE_TICK symbol=%s",
                        symbol,
                        extra={
                            "event": "SYMBOL_REACTIVATED_FROM_LIVE_TICK",
                            "symbol": symbol,
                        },
                    )
                else:
                    if self._should_log_throttled(
                        f"backfill_skipped_removed:{symbol}", 300.0
                    ):
                        self._logger.debug(
                            "BACKFILL_SKIPPED_REMOVED_SYMBOL symbol=%s",
                            symbol,
                            extra={
                                "event": "BACKFILL_SKIPPED_REMOVED_SYMBOL",
                                "symbol": symbol,
                            },
                        )
                    continue
            if (
                is_nifty_option_symbol(symbol)
                and symbol not in active_option_symbols
                and not self._is_selected_option_symbol(symbol)
            ):
                if self._should_log_throttled(
                    f"ws_stale_skipped_inactive_option:{symbol}", 300.0
                ):
                    self._logger.debug(
                        "WS_STALE_SKIPPED symbol=%s reason=outside_active_option_basket",
                        symbol,
                        extra={
                            "event": "WS_STALE_SKIPPED",
                            "symbol": symbol,
                            "reason": "outside_active_option_basket",
                        },
                    )
                continue

            if required_live_symbols is not None and symbol in required_live_symbols:
                ready, age_from_mdm, reason = _mdm_required_freshness(symbol)
                if not ready:
                    _mark_stale(symbol, reason)
                    if age_from_mdm is None:
                        continue
                    stale_for = age_from_mdm
                else:
                    continue
            else:
                last_tick_ts = self._last_tick_time_by_symbol.get(symbol)
                if last_tick_ts is None:
                    age_from_mdm = None
                    if callable(live_tick_age):
                        try:
                            age_from_mdm = live_tick_age(symbol)
                        except Exception:
                            self._logger.exception(
                                "CRITICAL: Failure in StrategyRunner._health_watchdog.live_tick_age for %s",
                                symbol,
                            )
                    if age_from_mdm is None:
                        _mark_stale(symbol, "never_received_tick")
                        continue
                    stale_for = float(age_from_mdm)
                else:
                    stale_for = now_wall - float(last_tick_ts)

            # 2. Use the centralised, market-session-aware threshold so that
            # off-market option/index tick gaps are not treated as faults.
            symbol_stale_threshold = stale_threshold_for_symbol(symbol, market_open)
            if stale_for > symbol_stale_threshold:
                _mark_stale(symbol, "tick_stale")

                # Off-market: never trigger a per-symbol WS-stale backfill or
                # zombie restart. Just emit one DEBUG/throttled trace.
                if not market_open:
                    continue

                last_log_ts = self._last_ws_stale_log_ts_by_symbol.get(symbol, 0.0)
                # 3. GATE THE ENTIRE BACKFILL PROCESS, not just the logger
                if now_wall - last_log_ts >= 60.0:
                    self._logger.warning(
                        "⚠️ %s: WS stale (%.1fs) → triggering backfill",
                        symbol,
                        stale_for,
                    )
                    self._last_ws_stale_log_ts_by_symbol[symbol] = now_wall

                    try:
                        repair_input = pd.DataFrame(
                            self._hydrate_missing_bars(
                                symbol, max(self._required_candles, 50)
                            )
                        )
                        if repair_input.empty:
                            continue

                        with self._symbol_locks[symbol]:
                            ingest = getattr(
                                self._market_data, "ingest_historical_ohlc", None
                            )
                            if callable(ingest):
                                ingest(symbol, repair_input.to_dict("records"))
                            elif self._resolve_execution_mode_snapshot().is_live_mode:
                                raise RuntimeError(
                                    "MarketDataManager backfill unavailable"
                                )
                    except Exception:
                        # 4. Use .exception to capture traceback and stop silent failures
                        self._logger.exception(
                            "CRITICAL: Failure in StrategyRunner._health_watchdog backfill for %s",
                            symbol,
                        )

        sorted_stale_symbols = sorted(stale_reasons)
        stale_count = len(sorted_stale_symbols)

        # 5. Move WS Reconnect OUTSIDE the symbol loop.
        # We only want to evaluate a WS restart once per cycle, not once per symbol.
        if stale_count > 0:
            if not market_open:
                log_throttled(
                    self._logger,
                    "zombie_ws_restart_skipped_market_closed",
                    "WS_RESTART_SKIPPED reason=market_closed stale_symbols=%d"
                    % stale_count,
                    interval_sec=300.0,
                    level=logging.DEBUG,
                    extra={
                        "event": "WS_RESTART_SKIPPED",
                        "reason": "market_closed",
                        "stale_symbols": sorted_stale_symbols[:32],
                        "stale_count": stale_count,
                    },
                )
                return
            last_reconnect_ts = getattr(self, "_last_ws_reconnect_attempt_ts", 0.0)
            # Increase WS restart throttle to 30s to prevent bouncing the connection
            if now_wall - last_reconnect_ts >= 30.0:
                self._last_ws_reconnect_attempt_ts = now_wall
                try:
                    check_zombie_ticks = getattr(
                        self._market_data, "_check_zombie_ticks", None
                    )
                    if callable(check_zombie_ticks):
                        # Preserve the first warning on state transition and
                        # throttle identical follow-ups per Runner instance.
                        # MDM still performs every scheduled recovery assessment.
                        delegation_logs = getattr(
                            self, "_watchdog_delegate_log_mono", None
                        )
                        if not isinstance(delegation_logs, dict):
                            delegation_logs = {}
                            self._watchdog_delegate_log_mono = delegation_logs
                        warning_at = delegation_logs.get(stale_count)
                        now_mono = time.monotonic()
                        if warning_at is None or now_mono - float(warning_at) >= 300.0:
                            delegation_logs[stale_count] = now_mono
                            self._logger.warning(
                                "🔎 Watchdog delegating stale-symbol recovery assessment (%d symbols stale)",
                                stale_count,
                            )
                        check_zombie_ticks()
                    else:
                        self._logger.warning(
                            "WS_RESTART_SKIPPED reason=transport_evidence_unavailable stale_count=%d",
                            stale_count,
                            extra={
                                "event": "WS_RESTART_SKIPPED",
                                "reason": "transport_evidence_unavailable",
                                "stale_symbols": sorted_stale_symbols[:32],
                                "stale_count": stale_count,
                            },
                        )
                except Exception:
                    self._logger.exception(
                        "CRITICAL: Failure in StrategyRunner._health_watchdog.reconnect"
                    )

    # Watchdog recovery for a genuine live eval stall while ticks are flowing.
    def _clear_entry_eval_stall_after_selected_eval(self) -> None:
        """Clear the fail-closed stall latch only after a real selected eval."""
        if not bool(getattr(self, "_entry_eval_stall_disarmed", False)):
            return
        mdm = getattr(self, "_market_data", None) or getattr(self, "_data_hub", None)
        overloaded = bool(getattr(mdm, "_pipeline_overloaded", False))
        if overloaded:
            self._logger.warning(
                "ENTRY_EVAL_RECOVERY_FAILED reason=pipeline_overload",
                extra={
                    "event": "ENTRY_EVAL_RECOVERY_FAILED",
                    "reason": "pipeline_overload",
                },
            )
            return
        reason = str(getattr(self, "_runtime_readiness_reason", "") or "")
        if reason and reason not in {
            "strategy_evaluation_stalled",
            "entry_eval_worker_stalled",
            "ready",
            "",
        }:
            self._logger.warning(
                "ENTRY_EVAL_RECOVERY_FAILED reason=%s",
                reason,
                extra={"event": "ENTRY_EVAL_RECOVERY_FAILED", "reason": reason},
            )
            return
        with self._eval_gate_lock:
            self._entry_eval_stall_disarmed = False
        self._logger.info(
            "ENTRY_EVAL_RECOVERY_SUCCEEDED selected_ce=%s selected_pe=%s",
            getattr(self, "_active_selected_ce", None),
            getattr(self, "_active_selected_pe", None),
            extra={
                "event": "ENTRY_EVAL_RECOVERY_SUCCEEDED",
                "selected_ce": getattr(self, "_active_selected_ce", None),
                "selected_pe": getattr(self, "_active_selected_pe", None),
            },
        )
        self._logger.info(
            "ENTRY_EVAL_REARMED",
            extra={"event": "ENTRY_EVAL_REARMED"},
        )

    get_entry_eval_lifecycle_snapshot = get_entry_eval_lifecycle_snapshot

    def _recover_strategy_eval_stall_once(self, now: float | None = None) -> None:
        """Recompute readiness and reschedule one stranded entry-eval drain."""
        now = time.monotonic() if now is None else now
        worker_state = self._entry_eval_liveness_snapshot(now)
        stall_sec = max(
            float(worker_state.get("drain_active_age_s") or 0.0),
            float(worker_state.get("last_progress_age_s") or 0.0),
        )
        self._logger.warning(
            "ENTRY_EVAL_RECOVERY_ATTEMPT stall_sec=%s action=recompute_readiness_and_reschedule_drain",
            round(stall_sec, 1),
            extra={
                "event": "ENTRY_EVAL_RECOVERY_ATTEMPT",
                "stall_sec": round(stall_sec, 1),
                "action": "recompute_readiness_and_reschedule_drain",
            },
        )
        callback = getattr(self, "_runtime_readiness_recompute_callback", None)
        if callable(callback):
            try:
                result = callback("strategy_eval_stall_watchdog")
                if inspect.isawaitable(result):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        runtime_loop = self._main_loop
                        if runtime_loop is not None and not runtime_loop.is_closed():
                            asyncio.run_coroutine_threadsafe(result, runtime_loop)
                        else:
                            result.close()
                            self._logger.warning(
                                "STRATEGY_EVAL_STALL_RECOMPUTE_SKIPPED reason=no_runtime_loop",
                                extra={
                                    "event": "STRATEGY_EVAL_STALL_RECOMPUTE_SKIPPED",
                                    "reason": "no_runtime_loop",
                                },
                            )
                    else:
                        loop.create_task(result)
            except Exception:
                self._logger.exception("STRATEGY_EVAL_STALL_READINESS_RECOMPUTE_FAILED")

        executor = getattr(self, "_entry_eval_executor", None)
        worker_state["executor_alive"] = bool(
            executor is not None and not getattr(executor, "_shutdown", False)
        )
        drain_rescheduled = False
        if not self._entry_eval_shutdown:
            with self._eval_gate_lock:
                scheduled_stuck = bool(
                    self._entry_eval_drain_scheduled
                    and not self._entry_eval_active
                    and float(worker_state.get("last_progress_age_s") or 0.0) >= 90.0
                )
                needs_drain = (
                    bool(self._pending_entry_eval_symbols)
                    and not self._entry_eval_active
                    and (not self._entry_eval_drain_scheduled or scheduled_stuck)
                )
                if needs_drain:
                    self._entry_eval_drain_scheduled = True
            if needs_drain:
                drain_rescheduled = self._schedule_entry_eval_drain()
                if not drain_rescheduled:
                    with self._eval_gate_lock:
                        self._entry_eval_drain_scheduled = False
        self._logger.warning(
            "STRATEGY_EVAL_STALL_WORKER_STATE drain_rescheduled=%s state=%s",
            drain_rescheduled,
            worker_state,
            extra={
                "event": "STRATEGY_EVAL_STALL_WORKER_STATE",
                "drain_rescheduled": drain_rescheduled,
                **worker_state,
            },
        )
        self._last_eval_ts.clear()
        self._last_periodic_eval_at_by_symbol.clear()

    # ✅ FIX: New Method to Prime Indicators
    async def _backfill_history(self) -> None:
        """
        Download historical data to warm up indicators.
        Skips if startup hydration was already performed by App.py.
        """
        total_bars = 0

        try:
            # FIX 1: Verify actual indicator arrays are warmed up
            is_fully_warmed_up = True
            targets = tuple(self._active_symbols)

            for symbol in targets:
                bars = self._indicator_engine.get_history(symbol)
                if not bars or len(bars) < self._required_candles:
                    is_fully_warmed_up = False
                    break

            if is_fully_warmed_up:
                self._logger.info(
                    "⏭️ Skipping historical backfill (indicators fully warmed up)"
                )
                return

            # 2. FALLBACK: Only runs if App.py failed
            self._logger.warning(
                "⚠️ StrategyRunner memory is empty! Triggering fallback backfill..."
            )

            with self._lock:
                targets = list(self._active_symbols)

            if not targets:
                self._logger.warning("⚠️ Backfill skipped: No active symbols found.")
                return

            for symbol in targets:
                try:
                    target = self._required_bars_for_symbol(symbol)
                    rows = self._get_mdm_bars(symbol, target)
                    if rows:
                        reseeded = self.reseed_history_from_bars(
                            symbol,
                            rows,
                            source="runner_fallback",
                            min_bars=target,
                        )
                        total_bars += int(reseeded or 0)
                        if len(rows) >= target:
                            self._set_symbol_hydration_state(symbol, SymbolState.READY)
                        else:
                            self._set_symbol_hydration_state(
                                symbol, SymbolState.HYDRATING
                            )
                            self._request_mdm_hydration(symbol, target)
                    else:
                        self._set_symbol_hydration_state(symbol, SymbolState.HYDRATING)
                        self._request_mdm_hydration(symbol, target)

                except Exception as e:
                    self._set_symbol_hydration_state(symbol, SymbolState.HYDRATING)
                    self._logger.error(f"❌ Fallback fetch failed for {symbol}: {e}")

        except Exception as exc:
            self._logger.error(f"❌ History backfill crashed: {exc}", exc_info=True)

        if total_bars > 0:
            self._logger.info(
                f"✅ Emergency Backfill complete. Ingested {total_bars} bars."
            )

    def _hydrate_missing_bars(self, symbol: str, min_bars: int) -> list[dict[str, Any]]:
        """Fetch missing candles for *symbol* and return normalized OHLC bars."""
        normalized = self._get_mdm_bars(symbol, min_bars)
        for row in normalized:
            payload = dict(row)
            payload["symbol"] = symbol
            self.ingest_historical_bar(payload)
        if len(normalized) < min_bars:
            self._set_symbol_hydration_state(symbol, SymbolState.HYDRATING)
            self._request_mdm_hydration(symbol, min_bars)
            return []
        self._set_symbol_hydration_state(symbol, SymbolState.READY)
        return normalized

    def _compute_regime_snapshot(self, symbol: str) -> MarketRegime:
        """Resolve the accepted regime from the central regime manager SSOT."""
        regime_manager = getattr(self._strategy_manager, "_regime_manager", None)
        if regime_manager is None:
            self._last_regime_inputs_by_symbol[symbol] = {
                "source": "market_regime_manager",
                "reason": "manager_unavailable",
            }
            self._last_regime_by_symbol[symbol] = MarketRegime.UNKNOWN
            return MarketRegime.UNKNOWN

        try:
            stable_getter = getattr(regime_manager, "get_latest_snapshot", None)
            raw_getter = getattr(regime_manager, "get_raw_snapshot", None)
            stable = stable_getter() if callable(stable_getter) else None
            raw = raw_getter() if callable(raw_getter) else stable
            regime = normalize_regime(getattr(stable, "regime", None))
            self._last_regime_inputs_by_symbol[symbol] = {
                "source": "market_regime_manager",
                "stable_regime": getattr(stable, "regime", None),
                "stable_confidence": getattr(stable, "confidence", None),
                "stable_updated_at": getattr(stable, "updated_at", None),
                "raw_regime": getattr(raw, "regime", None),
                "raw_confidence": getattr(raw, "confidence", None),
                "raw_updated_at": getattr(raw, "updated_at", None),
            }
            self._last_regime_by_symbol[symbol] = regime
            return regime
        except Exception as exc:
            self._logger.error(
                "Failure resolving canonical runner regime: %s",
                exc,
                extra={
                    "event": "RUNNER_CANONICAL_REGIME_RESOLUTION_ERROR",
                    "symbol": symbol,
                },
            )
            self._last_regime_by_symbol[symbol] = MarketRegime.UNKNOWN
            return MarketRegime.UNKNOWN

    def detect_market_regime(self, symbol: str) -> str:
        """Return coarse ATR activity state for the separate low-volatility safety guard."""
        try:
            atr_raw = (
                self._indicator_engine.get_atr(symbol)
                if self._indicator_engine
                else None
            )
            atr = float(atr_raw) if atr_raw is not None else None
            if atr is None:
                return "unknown"
            if atr < 10.0:
                return "low_volatility"
            if atr > 40.0:
                return "high_volatility"
            return "normal"
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner.detect_market_regime: %s", exc
            )
            return "unknown"

    def _strategy_slots_available(self) -> bool:
        """Return True when active strategy slots are available for new entries."""
        try:
            active_positions = len(self._position_manager.get_open_positions())
        except Exception:
            active_positions = 0
        with self._orders_lock:
            inflight = len(self._orders_in_flight)
        return (active_positions + inflight) < self._strategy_slot_limit

    def _warn_symbol_gate(
        self,
        event_code: str,
        symbol: str,
        message: str,
        *,
        reason: str,
        **context: Any,
    ) -> None:
        """Emit structured warning logs for symbol-level guard failures.

        Args: event_code, symbol, message, reason, context. Returns: None. Raises: None.
        """
        self._logger.debug(
            "Entered StrategyRunner._warn_symbol_gate",
            extra={"event": "symbol_gate_warn_enter", "symbol": symbol},
        )
        try:
            reserved_extra_keys = set(logging.makeLogRecord({}).__dict__)
            universe_ready, universe_reason = self._emit_live_universe_bootstrap_status(
                symbol=symbol
            )
            payload = {
                "level": "WARNING",
                "symbol": symbol,
                "event": event_code,
                "gate_message": message,
                "reason": reason,
                "time": datetime.now(timezone.utc).isoformat(),
            }
            if context:
                sanitized_context = {
                    (f"context_{key}" if key in reserved_extra_keys else key): value
                    for key, value in context.items()
                }
                payload.update(sanitized_context)
            self._logger.warning(message, extra=payload)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._warn_symbol_gate: %s",
                exc,
                extra={"event": "symbol_gate_warn_error", "symbol": symbol},
                exc_info=exc,
            )

    def _emit_runner_eval_decision(
        self,
        *,
        symbol: str,
        stage: str,
        reason: str,
        allowed: bool,
        trace_id: str | None = None,
        **context: Any,
    ) -> None:
        """Emit a single structured RUNNER_EVAL_DECISION log.

        Captures the full per-symbol evaluation-path decision so every early
        return is traceable. ``stage`` is one of ``phase7``, ``phase9``,
        ``signal_forward``; ``reason`` names the specific gate.
        """
        try:
            reason_str = str(reason or "")
            throttle_reasons = {
                "evaluation_no_signal",
                "same_bar_market_update_eval",
                "same_bar_price_move_eval",
            }
            if (
                allowed
                and not str(stage).startswith("phase10")
                and reason_str in throttle_reasons
                and all(x not in reason_str for x in ("error", "execution", "risk"))
            ):
                key = f"runner_eval_decision:{symbol}:{stage}:{reason_str}"
                if not self._should_log_throttled(
                    key,
                    float(
                        os.getenv("RUNNER_EVAL_NO_SIGNAL_LOG_INTERVAL_SECONDS", "5")
                        or "5"
                    ),
                ):
                    return
            if (
                symbol == "NSE:NIFTY"
                and reason == "insufficient_indicator_bar_count"
                and not self._should_log_throttled(
                    f"runner_eval_insufficient:{symbol}:{stage}:{reason}",
                    30.0,
                )
            ):
                return
            if reason == "insufficient_indicator_bar_count" and str(
                symbol
            ).upper().endswith(("CE", "PE")):
                selected_set = {
                    normalize_symbol(
                        str(getattr(self, "_active_selected_ce", "") or "")
                    ),
                    normalize_symbol(
                        str(getattr(self, "_active_selected_pe", "") or "")
                    ),
                }
                selected_set.discard("")
                normalized_symbol = normalize_symbol(symbol)
                selected_option = normalized_symbol in selected_set
                near_atm = False
                try:
                    sym_strike = self._extract_strike_from_symbol(normalized_symbol)
                    atm = float(getattr(self, "_active_atm_strike", 0) or 0)
                    near_atm = (
                        sym_strike is not None
                        and atm > 0
                        and abs(float(sym_strike) - atm) <= 100.0
                    )
                except Exception:
                    near_atm = False
                warmup_only = not (selected_option or near_atm)
                if warmup_only and not self._should_log_throttled(
                    f"runner_eval_warmup_only:{symbol}:{stage}:{reason}", 30.0
                ):
                    return
                context.setdefault("selected_option", selected_option)
                context.setdefault("near_atm", near_atm)
                context.setdefault("warmup_only", warmup_only)
            state_obj = self._symbol_state.get(symbol)
            state_active = (
                bool(getattr(state_obj, "active", False)) if state_obj else False
            )
            sym_state = self._symbol_states.get(symbol)
            sym_state_val = (
                getattr(sym_state, "value", str(sym_state)) if sym_state else None
            )
            try:
                candle_count = len(self._indicator_engine.get_history(symbol) or [])
            except Exception:  # pragma: no cover - defensive
                candle_count = None
            current_version = int(self._candle_versions.get(symbol, 0))
            last_version = int(self._last_strategy_versions.get(symbol, 0))
            last_bar_ts = self._last_bar_ts.get(symbol)
            last_bar_ts_iso = last_bar_ts.isoformat() if last_bar_ts else None
            last_eval_bar_ts = None
            if state_obj is not None:
                _leb = getattr(state_obj, "_last_eval_bar_ts", None)
                if _leb is not None:
                    try:
                        last_eval_bar_ts = _leb.isoformat()
                    except Exception:
                        last_eval_bar_ts = str(_leb)
            mdm_last_tick_age = None
            tick_age_ms = None
            try:
                mdm_last_map = getattr(self._market_data, "_last_tick_time", {}) or {}
                last_tick_wall = mdm_last_map.get(symbol)
                if isinstance(last_tick_wall, (int, float)) and last_tick_wall > 0:
                    mdm_last_tick_age = round(time.time() - float(last_tick_wall), 3)
                    tick_age_ms = int(max(0.0, mdm_last_tick_age * 1000.0))
            except Exception:  # pragma: no cover - defensive
                pass
            has_live_bars = symbol in getattr(self, "_live_bar_seen", set())
            required_bars = self._required_bars_for_symbol(symbol)
            mdm_bars = None
            try:
                mdm_bars = len(self._market_data.get_ohlc_bars(symbol) or [])
            except Exception:
                mdm_bars = None
            quote_update_version = (
                int(self._quote_update_versions.get(symbol, 0))
                if hasattr(self, "_quote_update_versions")
                else 0
            )
            if quote_update_version <= 0:
                for source in (
                    getattr(self, "_data_hub", None),
                    getattr(self, "_market_data", None),
                ):
                    fn = getattr(source, "quote_update_version", None)
                    if callable(fn):
                        try:
                            value = fn(symbol)
                        except Exception:
                            value = None
                        if value is not None:
                            quote_update_version = int(value)
                            break
            payload = {
                "event": "RUNNER_EVAL_DECISION",
                "symbol": symbol,
                "trace_id": trace_id,
                "allowed": allowed,
                "diagnostic_eval_allowed": bool(
                    context.pop("diagnostic_eval_allowed", True)
                ),
                "trading_allowed": bool(context.pop("trading_allowed", allowed)),
                "order_forwarding_allowed": bool(
                    context.pop("order_forwarding_allowed", allowed)
                ),
                "stage": stage,
                "reason": reason,
                "active_symbol": symbol in self._active_symbols,
                "symbol_state": sym_state_val,
                "state_active": state_active,
                "candle_count": candle_count,
                "current_version": current_version,
                "last_version": last_version,
                "indicator_history_count": candle_count,
                "live_candle_version": current_version,
                "last_eval_live_candle_version": last_version,
                "quote_update_version": quote_update_version,
                "last_bar_ts": last_bar_ts_iso,
                "last_eval_bar_ts": last_eval_bar_ts,
                "mdm_last_tick_age_s": mdm_last_tick_age,
                "tick_age_ms": tick_age_ms,
                "has_live_bars": has_live_bars,
                "data_phase": self._data_phase.get(symbol),
                "required_bars": required_bars,
                "runner_bars": candle_count,
                "mdm_bars": mdm_bars,
                "hydration_attempted": symbol in self._hydration_attempted_symbols,
                "last_hydration_reason": self._last_hydration_reason_by_symbol.get(
                    symbol
                ),
                "market_session_state": (
                    "open" if is_market_hours_cached() else "closed"
                ),
                "selected_symbol": symbol,
                "option_history_count": candle_count,
                "history_domain_used": (
                    context.get("history_domain_used")
                    if isinstance(context, dict)
                    else None
                ),
            }
            if context:
                payload.update(context)
            payload["diagnostic_eval_allowed"] = bool(
                payload.get("diagnostic_eval_allowed", True)
            )
            payload["trading_allowed"] = bool(payload.get("trading_allowed", allowed))
            payload["order_forwarding_allowed"] = bool(
                payload.get("order_forwarding_allowed", payload["trading_allowed"])
            )
            # CPU/log volume: routine eval decisions are DEBUG. INFO is reserved
            # for actionable transitions (signal forwarded / blocked entry path).
            _info_reasons = {
                "signal_forwarded",
                "evaluation_entered_first",
                "order_path_entered",
            }
            verbose_all = str(
                os.getenv("RUNNER_EVAL_LOG_INFO", "false") or "false"
            ).strip().lower() in {"1", "true", "yes", "on"}
            # Surface one selected-option pre-gate reason per minute in
            # routine archives, without enabling noisy all-symbol DEBUG logs.
            selected_gate_info = bool(
                not allowed
                and stage == "phase9"
                and symbol
                in {
                    getattr(self, "_active_selected_ce", None),
                    getattr(self, "_active_selected_pe", None),
                }
                and self._should_log_throttled(
                    f"selected_phase9_gate_info:{symbol}:{reason_str}", 60.0
                )
            )
            log_level = (
                logging.INFO
                if (
                    verbose_all
                    or reason_str in _info_reasons
                    or stage == "signal_forward"
                    or selected_gate_info
                )
                else logging.DEBUG
            )
            log_throttled_live(
                self._logger,
                log_level,
                "RUNNER_EVAL_DECISION",
                f"RUNNER_EVAL_DECISION:{symbol}:{reason}:{stage}",
                float(os.getenv("LOG_THROTTLE_RUNNER_EVAL_SECONDS", "15") or "15"),
                "RUNNER_EVAL_DECISION symbol=%s allowed=%s stage=%s reason=%s "
                "indicator_history_count=%s live_candle_version=%s "
                "last_eval_live_candle_version=%s quote_update_version=%s "
                "tick_age_ms=%s data_phase=%s",
                symbol,
                allowed,
                stage,
                reason,
                payload.get("indicator_history_count"),
                payload.get("live_candle_version"),
                payload.get("last_eval_live_candle_version"),
                payload.get("quote_update_version"),
                tick_age_ms,
                payload.get("data_phase"),
                extra=payload,
            )
            self._emit_live_trading_readiness_snapshot(
                symbol=symbol, strategy_signal_present=allowed, order_path_entered=False
            )
        except Exception as exc:  # noqa: BLE001
            # Observability must never raise; log and continue.
            try:
                self._logger.error(
                    "runner_eval_decision_emit_failed: %s",
                    exc,
                    extra={
                        "event": "runner_eval_decision_emit_error",
                        "symbol": symbol,
                    },
                )
            except Exception:  # pragma: no cover - defensive
                pass

    def _emit_live_trading_readiness_snapshot(
        self,
        *,
        symbol: str,
        strategy_signal_present: bool,
        order_path_entered: bool,
        order_manager_block_reason: str | None = None,
    ) -> None:
        try:
            universe_ready, universe_reason = self._emit_live_universe_bootstrap_status(
                symbol=symbol
            )
            ce_symbol = self._selected_option_symbol_for_side("CE", {}) or getattr(
                self, "_active_selected_ce", None
            )
            pe_symbol = self._selected_option_symbol_for_side("PE", {}) or getattr(
                self, "_active_selected_pe", None
            )
            ce_history = (
                len(self._indicator_engine.get_history(ce_symbol) or [])
                if ce_symbol
                else 0
            )
            pe_history = (
                len(self._indicator_engine.get_history(pe_symbol) or [])
                if pe_symbol
                else 0
            )

            def _mdm_count(sym):
                try:
                    return len(self._market_data.get_ohlc_bars(sym) or []) if sym else 0
                except Exception:
                    return 0

            def _runner_count(sym):
                try:
                    return int(self.runner_history_count(sym)) if sym else 0
                except Exception:
                    return 0

            ce_mdm_history = _mdm_count(ce_symbol)
            pe_mdm_history = _mdm_count(pe_symbol)
            ce_runner_history = _runner_count(ce_symbol)
            pe_runner_history = _runner_count(pe_symbol)
            required_execution_bars = int(
                os.getenv(
                    "READINESS_OPTION_EXEC_MIN_BARS",
                    os.getenv("OPTION_EXECUTION_MIN_BARS", str(_DEFAULT_OPT_MIN_BARS)),
                )
                or _DEFAULT_OPT_MIN_BARS
            )
            primary_blocker = str(
                universe_reason or self._runtime_readiness_reason or ""
            )
            if not bool(self._runtime_live_orders_armed) and not primary_blocker:
                primary_blocker = "startup_pipeline_incomplete"
            _last_tick_map = getattr(self._market_data, "_last_tick_time", {}) or {}
            ce_tick_age = (
                int(
                    max(
                        0.0,
                        (time.time() - float(_last_tick_map.get(ce_symbol, 0.0) or 0.0))
                        * 1000.0,
                    )
                )
                if ce_symbol and _last_tick_map.get(ce_symbol)
                else None
            )
            pe_tick_age = (
                int(
                    max(
                        0.0,
                        (time.time() - float(_last_tick_map.get(pe_symbol, 0.0) or 0.0))
                        * 1000.0,
                    )
                )
                if pe_symbol and _last_tick_map.get(pe_symbol)
                else None
            )
            payload = {
                "event": "LIVE_TRADING_READINESS_SNAPSHOT",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol": symbol,
                "underlying": "NIFTY",
                "data_phase": self._data_phase.get(symbol),
                "market_session_state": (
                    "open" if is_market_hours_cached() else "closed"
                ),
                "trading_allowed": bool(self._runtime_evaluation_ready),
                "diagnostic_allowed": True,
                "live_orders_armed": bool(self._runtime_live_orders_armed),
                "live_block_reason": primary_blocker,
                "primary_blocker": primary_blocker,
                "selected_ce": ce_symbol,
                "selected_pe": pe_symbol,
                "selected_ce_symbol": ce_symbol,
                "selected_pe_symbol": pe_symbol,
                "selected_ce_mdm_bars": ce_mdm_history,
                "selected_ce_runner_bars": ce_runner_history,
                "selected_ce_indicator_bars": ce_history,
                "selected_pe_mdm_bars": pe_mdm_history,
                "selected_pe_runner_bars": pe_runner_history,
                "selected_pe_indicator_bars": pe_history,
                "required_execution_bars": required_execution_bars,
                "broker_authenticated": not bool(
                    getattr(
                        getattr(self, "_market_data", None),
                        "broker_auth_invalid",
                        False,
                    )
                ),
                "reconciled": getattr(self, "_position_reconciliation_completed", None),
                "event_loop_lag_ms": round(
                    float(
                        getattr(self._market_data, "_event_loop_lag_seconds", 0.0)
                        or 0.0
                    )
                    * 1000.0,
                    3,
                ),
                "build_sha": _resolve_build_sha(),
                "ce_exec_ready": (
                    bool(self._runtime_execution_ready_by_symbol.get(ce_symbol, False))
                    if ce_symbol
                    else False
                ),
                "pe_exec_ready": (
                    bool(self._runtime_execution_ready_by_symbol.get(pe_symbol, False))
                    if pe_symbol
                    else False
                ),
                "ce_quote_ready": (
                    bool(self._is_option_symbol_tick_fresh(ce_symbol, max_age_s=60.0))
                    if ce_symbol
                    else False
                ),
                "pe_quote_ready": (
                    bool(self._is_option_symbol_tick_fresh(pe_symbol, max_age_s=60.0))
                    if pe_symbol
                    else False
                ),
                "ce_history_ready": ce_history > 0,
                "pe_history_ready": pe_history > 0,
                "ce_depth_tradable": (
                    bool(self._is_symbol_execution_ready(ce_symbol))
                    if ce_symbol
                    else False
                ),
                "pe_depth_tradable": (
                    bool(self._is_symbol_execution_ready(pe_symbol))
                    if pe_symbol
                    else False
                ),
                "ce_spread_ok": (
                    bool(self._is_symbol_execution_ready(ce_symbol))
                    if ce_symbol
                    else False
                ),
                "pe_spread_ok": (
                    bool(self._is_symbol_execution_ready(pe_symbol))
                    if pe_symbol
                    else False
                ),
                "ce_tick_age_ms": ce_tick_age,
                "pe_tick_age_ms": pe_tick_age,
                "ce_last_quote_ts": (
                    _last_tick_map.get(ce_symbol) if ce_symbol else None
                ),
                "pe_last_quote_ts": (
                    _last_tick_map.get(pe_symbol) if pe_symbol else None
                ),
                "ce_history_count": ce_history,
                "pe_history_count": pe_history,
                "selected_candidate_count": 0,
                "candidate_refresh_pending": False,
                "strategy_signal_present": bool(strategy_signal_present),
                "order_path_entered": bool(order_path_entered),
                "live_universe_ready": universe_ready,
                "order_manager_block_reason": order_manager_block_reason,
            }
            _snap_reason = primary_blocker
            _snap_state = (
                bool(self._runtime_evaluation_ready),
                bool(self._runtime_live_orders_armed),
                universe_ready,
                _snap_reason,
                bool(payload.get("ce_quote_ready")),
                bool(payload.get("pe_quote_ready")),
                bool(payload.get("ce_history_ready")),
                bool(payload.get("pe_history_ready")),
            )
            log_on_change(
                self._logger,
                key=f"LIVE_TRADING_READINESS_SNAPSHOT:{symbol}",
                state=_snap_state,
                message="LIVE_TRADING_READINESS_SNAPSHOT symbol=%s live_orders_armed=%s reason=%s"
                % (symbol, bool(self._runtime_live_orders_armed), _snap_reason),
                reminder_seconds=float(
                    os.getenv("RUNNER_READINESS_SNAP_REMINDER_SECONDS", "600") or "600"
                ),
                level=logging.INFO,
                extra=payload,
            )
        except Exception as exc:
            self._logger.warning(
                "LIVE_TRADING_READINESS_SNAPSHOT_FAILED symbol=%s error_type=%s error=%s",
                symbol,
                type(exc).__name__,
                str(exc),
                extra={
                    "event": "LIVE_TRADING_READINESS_SNAPSHOT_FAILED",
                    "symbol": symbol,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            return

    def _emit_live_universe_bootstrap_status(
        self, *, symbol: str
    ) -> tuple[bool, str | None]:
        selection = self._current_active_contract_selection()
        ce_symbol = (
            selection.selected_ce
            or self._selected_option_symbol_for_side("CE", {})
            or getattr(self, "_active_selected_ce", None)
        )
        pe_symbol = (
            selection.selected_pe
            or self._selected_option_symbol_for_side("PE", {})
            or getattr(self, "_active_selected_pe", None)
        )
        fut_symbol = next(
            (
                sym
                for sym in self._active_symbols
                if self._symbol_role_for_runner(sym) == "futures_context"
                and not self._is_context_symbol_suspended(sym)
            ),
            "",
        )
        mdm = getattr(self, "_market_data", None)
        token_by_symbol = (
            (getattr(mdm, "_token_by_symbol", None) or {}) if mdm is not None else {}
        )
        ce_token = token_by_symbol.get(ce_symbol) if ce_symbol else None
        pe_token = token_by_symbol.get(pe_symbol) if pe_symbol else None
        fut_token = token_by_symbol.get(fut_symbol) if fut_symbol else None
        active_subs = set(getattr(mdm, "_active_subscribed_symbols", set()) or set())
        desired_tokens = set(getattr(mdm, "_desired_tokens", set()) or set())
        subscribed_tokens = set(getattr(mdm, "_subscribed_tokens", set()) or set())
        ws = getattr(mdm, "_ws", None) if mdm is not None else None
        subscribed_tokens.update(set(getattr(ws, "_tokens", set()) or set()))
        confirmed_tokens = set(getattr(mdm, "_confirmed_subscriptions", set()) or set())
        ce_quote_payload = (
            self._get_cached_quote_for_live_entry(ce_symbol) if ce_symbol else {}
        )
        pe_quote_payload = (
            self._get_cached_quote_for_live_entry(pe_symbol) if pe_symbol else {}
        )
        max_boot_spread = float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5")

        def _selected_quote_tradable(
            sym: str | None, quote: Mapping[str, Any]
        ) -> tuple[bool, bool, float | None, float | None, float | None, str]:
            if (
                not sym
                or not quote
                or not self._is_option_symbol_tick_fresh(sym, max_age_s=60.0)
            ):
                return (
                    False,
                    (
                        bool(quote.get("depth_available") or quote.get("depth"))
                        if isinstance(quote, Mapping)
                        else False
                    ),
                    None,
                    None,
                    None,
                    "missing",
                )
            bid_v, ask_v, spread_v, source_v = resolve_quote_bid_ask_spread(dict(quote))
            ltp_v = (
                _extract_float(quote, "ltp", "last_price", "last_traded_price") or 0.0
            )
            depth_v = bool(quote.get("depth_available") or quote.get("depth"))
            ok_v = bool(
                ltp_v > 0
                and bid_v is not None
                and ask_v is not None
                and bid_v > 0
                and ask_v > bid_v
                and spread_v is not None
                and spread_v <= max_boot_spread
            )
            return ok_v, depth_v, bid_v, ask_v, spread_v, source_v

        ce_quote, ce_depth, ce_bid, ce_ask, ce_spread_pct, ce_quote_source = (
            _selected_quote_tradable(ce_symbol, ce_quote_payload)
        )
        pe_quote, pe_depth, pe_bid, pe_ask, pe_spread_pct, pe_quote_source = (
            _selected_quote_tradable(pe_symbol, pe_quote_payload)
        )
        fut_quote = (
            bool(
                fut_symbol
                and self._is_option_symbol_tick_fresh(fut_symbol, max_age_s=60.0)
            )
            if fut_symbol
            else False
        )

        def _sub_state(
            sym: str | None, token: Any, fresh_tick: bool
        ) -> tuple[bool, bool]:
            token_int = None
            try:
                token_int = int(token) if token is not None else None
            except (TypeError, ValueError):
                token_int = None

            def _int_set(values: set[Any]) -> set[int]:
                normalized: set[int] = set()
                for value in values:
                    try:
                        value_int = int(value)
                    except (TypeError, ValueError):
                        continue
                    if value_int > 0:
                        normalized.add(value_int)
                return normalized

            desired = bool(
                token_int is not None and token_int in _int_set(desired_tokens)
            )
            subscribed = bool(
                token_int is not None and token_int in _int_set(subscribed_tokens)
            )
            confirmed = bool(
                token_int is not None and token_int in _int_set(confirmed_tokens)
            )
            active_symbol = bool(sym and sym in active_subs)
            current_generation_fresh_tick = False
            if fresh_tick and sym and mdm is not None:
                sub_gen = (
                    getattr(mdm, "_symbol_subscription_generation", {}) or {}
                ).get(sym)
                tick_gen = (
                    getattr(mdm, "_symbol_first_tick_generation", {}) or {}
                ).get(sym)
                current_generation_fresh_tick = bool(
                    sub_gen is not None and tick_gen == sub_gen
                )
            subscription_ready = bool(
                active_symbol
                or subscribed
                or confirmed
                or current_generation_fresh_tick
            )
            selected_pair = (
                getattr(self, "_active_selected_ce", None),
                getattr(self, "_active_selected_pe", None),
            )
            tick_age_s = None
            time_since_last_tick = getattr(mdm, "time_since_last_tick", None)
            if sym and callable(time_since_last_tick):
                try:
                    age = time_since_last_tick(sym)
                    if age is not None:
                        tick_age_s = round(max(0.0, float(age)), 3)
                except (TypeError, ValueError, RuntimeError):
                    pass
            state_key = (
                sym,
                token_int,
                desired,
                subscribed or active_symbol or confirmed,
                fresh_tick,
                selected_pair,
                get_runtime_market_mode(),
            )
            self._last_selected_subscription_state_key = state_key
            log_on_change(
                self._logger,
                key=f"SELECTED_OPTION_SUBSCRIPTION_STATE:{sym}",
                state=state_key,
                message="SELECTED_OPTION_SUBSCRIPTION_STATE symbol=%s token=%s desired=%s subscribed=%s fresh_tick=%s tick_age_s=%s"
                % (
                    sym,
                    token_int,
                    desired,
                    subscription_ready,
                    current_generation_fresh_tick,
                    tick_age_s,
                ),
                reminder_seconds=float(
                    os.getenv("RUNNER_BOOTSTRAP_LOG_REMINDER_SECONDS", "600") or "600"
                ),
                level=logging.INFO,
                extra={
                    "event": "SELECTED_OPTION_SUBSCRIPTION_STATE",
                    "symbol": sym,
                    "token": token_int,
                    "desired": desired,
                    "subscribed": subscription_ready,
                    "subscription_requested": desired,
                    "fresh_tick": current_generation_fresh_tick,
                    "tick_age_s": tick_age_s,
                    "selected_ce": selected_pair[0],
                    "selected_pe": selected_pair[1],
                    "market_mode": get_runtime_market_mode(),
                },
            )
            return subscription_ready, desired

        ce_sub, ce_requested = _sub_state(ce_symbol, ce_token, ce_quote)
        pe_sub, pe_requested = _sub_state(pe_symbol, pe_token, pe_quote)
        try:
            fut_token_int = int(fut_token) if fut_token is not None else None
        except (TypeError, ValueError):
            fut_token_int = None
        fut_sub = bool(
            fut_symbol
            and (
                fut_symbol in active_subs
                or (fut_token_int is not None and fut_token_int in desired_tokens)
            )
        )
        if _env_bool("REQUIRE_FULL_DEPTH_FOR_EXECUTION", False):
            ce_depth = bool(
                ce_symbol and self._selected_option_has_real_depth(ce_symbol)
            )
            pe_depth = bool(
                pe_symbol and self._selected_option_has_real_depth(pe_symbol)
            )
        ce_hist = (
            len(self._indicator_engine.get_history(ce_symbol) or []) if ce_symbol else 0
        )
        pe_hist = (
            len(self._indicator_engine.get_history(pe_symbol) or []) if pe_symbol else 0
        )
        readiness_snapshot = self._option_side_readiness_snapshot(
            ce_symbol=ce_symbol, pe_symbol=pe_symbol
        )
        ce_ready_snapshot = readiness_snapshot["CE"]
        pe_ready_snapshot = readiness_snapshot["PE"]
        ce_sub = ce_ready_snapshot.subscribed
        pe_sub = pe_ready_snapshot.subscribed
        ce_requested = ce_ready_snapshot.subscription_requested
        pe_requested = pe_ready_snapshot.subscription_requested
        ce_quote = ce_ready_snapshot.quote_fresh
        pe_quote = pe_ready_snapshot.quote_fresh
        ce_depth = ce_ready_snapshot.depth_ready
        pe_depth = pe_ready_snapshot.depth_ready
        ce_hist = ce_ready_snapshot.history_count
        pe_hist = pe_ready_snapshot.history_count
        ce_required_bars = ce_ready_snapshot.required_bars
        pe_required_bars = pe_ready_snapshot.required_bars

        # ── Per-side readiness (CE and PE decoupled) ────────────────────────
        # A directional candidate must depend only on ITS OWN side. The old
        # pair-wide ladder blocked a fully-ready CE because PE was stale (and
        # vice versa). Context/global bootstrap requires at least ONE
        # executable side. Candidate quote safety is unchanged: each side's
        # own subscription/quote/depth/history requirements are identical to
        # before — only the cross-leg coupling is removed.
        _require_depth = _env_bool("REQUIRE_FULL_DEPTH_FOR_EXECUTION", False)

        def _side_blockers(
            sym_present: bool,
            sub: bool,
            quote: bool,
            depth: bool,
            hist: int,
            required_bars: int,
        ) -> tuple[str, ...]:
            if not sym_present:
                return ("symbol_missing",)
            blockers: list[str] = []
            if not sub:
                blockers.append("subscription_pending")
            if not quote:
                blockers.append("quote_missing")
            if _require_depth and not depth:
                blockers.append("depth_missing")
            if hist < required_bars:
                blockers.append("history_cold")
            return tuple(blockers)

        ce_blockers = ce_ready_snapshot.blockers
        pe_blockers = pe_ready_snapshot.blockers
        ce_executable = ce_ready_snapshot.executable
        pe_executable = pe_ready_snapshot.executable

        normalized_boot_symbol = normalize_symbol(str(symbol or ""))
        _norm_ce = normalize_symbol(str(ce_symbol or "")) if ce_symbol else None
        _norm_pe = normalize_symbol(str(pe_symbol or "")) if pe_symbol else None

        reason = None
        if _norm_ce and normalized_boot_symbol == _norm_ce:
            if not ce_executable:
                reason = "selected_ce_unready"
        elif _norm_pe and normalized_boot_symbol == _norm_pe:
            if not pe_executable:
                reason = "selected_pe_unready"
        else:
            if not (ce_executable or pe_executable):
                reason = "selected_options_unavailable"
        ready = reason is None
        log_on_change(
            self._logger,
            key="OPTION_SIDE_READINESS",
            state=(
                ce_symbol,
                pe_symbol,
                ce_executable,
                pe_executable,
                ce_blockers,
                pe_blockers,
            ),
            message=(
                "OPTION_SIDE_READINESS selected_ce=%s ce_executable=%s ce_blockers=%s "
                "selected_pe=%s pe_executable=%s pe_blockers=%s "
                "at_least_one_side_executable=%s both_sides_executable=%s"
            )
            % (
                ce_symbol,
                ce_executable,
                list(ce_blockers),
                pe_symbol,
                pe_executable,
                list(pe_blockers),
                ce_executable or pe_executable,
                ce_executable and pe_executable,
            ),
            reminder_seconds=600.0,
            level=logging.INFO,
            extra={
                "event": "OPTION_SIDE_READINESS",
                "selected_ce": ce_symbol,
                "selected_pe": pe_symbol,
                "ce_subscribed": ce_sub,
                "ce_quote_fresh": ce_quote,
                "ce_depth_ready": ce_depth,
                "ce_history_count": ce_hist,
                "ce_required_bars": ce_required_bars,
                "ce_executable": ce_executable,
                "ce_subscription_requested": ce_requested,
                "ce_blockers": list(ce_blockers),
                "pe_subscribed": pe_sub,
                "pe_quote_fresh": pe_quote,
                "pe_depth_ready": pe_depth,
                "pe_history_count": pe_hist,
                "pe_required_bars": pe_required_bars,
                "pe_executable": pe_executable,
                "pe_subscription_requested": pe_requested,
                "pe_blockers": list(pe_blockers),
                "at_least_one_side_executable": ce_executable or pe_executable,
                "both_sides_executable": ce_executable and pe_executable,
            },
        )
        try:
            symbol_role = self._symbol_role_for_runner(normalized_boot_symbol)
        except Exception:
            symbol_role = "unknown"
        _boot_state = (
            ready,
            reason,
            ce_symbol,
            pe_symbol,
            ce_sub,
            pe_sub,
            ce_quote,
            pe_quote,
            ce_depth,
            pe_depth,
            ce_hist,
            pe_hist,
        )
        log_on_change(
            self._logger,
            key=f"LIVE_UNIVERSE_BOOTSTRAP_STATUS:{symbol}",
            state=_boot_state,
            message="LIVE_UNIVERSE_BOOTSTRAP_STATUS symbol=%s ready=%s reason=%s"
            % (symbol, ready, reason),
            reminder_seconds=float(
                os.getenv("RUNNER_BOOTSTRAP_LOG_REMINDER_SECONDS", "600") or "600"
            ),
            level=logging.INFO,
            extra={
                "event": "LIVE_UNIVERSE_BOOTSTRAP_STATUS",
                "symbol": symbol,
                "evaluated_symbol": normalized_boot_symbol,
                "selected_ce": ce_symbol,
                "selected_pe": pe_symbol,
                "selected_pair": [ce_symbol, pe_symbol],
                "symbol_role": symbol_role,
                "active_future": fut_symbol or None,
                "ce_token": ce_token,
                "pe_token": pe_token,
                "fut_token": fut_token,
                "ce_subscribed": ce_sub,
                "pe_subscribed": pe_sub,
                "fut_subscribed": fut_sub,
                "ce_quote_fresh": ce_quote,
                "pe_quote_fresh": pe_quote,
                "fut_quote_fresh": fut_quote,
                "ce_depth_available": ce_depth,
                "pe_depth_available": pe_depth,
                "ce_bid": ce_bid,
                "ce_ask": ce_ask,
                "ce_spread_pct": ce_spread_pct,
                "ce_quote_source": ce_quote_source,
                "pe_bid": pe_bid,
                "pe_ask": pe_ask,
                "pe_spread_pct": pe_spread_pct,
                "pe_quote_source": pe_quote_source,
                "require_full_depth_for_execution": _env_bool(
                    "REQUIRE_FULL_DEPTH_FOR_EXECUTION", False
                ),
                "ce_history_count": ce_hist,
                "pe_history_count": pe_hist,
                "ready": ready,
                "reason": reason,
            },
        )
        return ready, reason

    def _option_side_readiness_snapshot(
        self, *, ce_symbol: str | None = None, pe_symbol: str | None = None
    ) -> dict[str, OptionSideReadiness]:
        selection = self._current_active_contract_selection()
        ce_symbol = (
            ce_symbol
            or selection.selected_ce
            or getattr(self, "_active_selected_ce", None)
        )
        pe_symbol = (
            pe_symbol
            or selection.selected_pe
            or getattr(self, "_active_selected_pe", None)
        )
        mdm = getattr(self, "_market_data", None)
        token_by_symbol = (
            (getattr(mdm, "_token_by_symbol", None) or {}) if mdm is not None else {}
        )
        active_subs = set(getattr(mdm, "_active_subscribed_symbols", set()) or set())
        desired_tokens = (
            {
                int(v)
                for v in (getattr(mdm, "_desired_tokens", set()) or set())
                if str(v).isdigit()
            }
            if mdm is not None
            else set()
        )
        subscribed_tokens = (
            {
                int(v)
                for v in (getattr(mdm, "_subscribed_tokens", set()) or set())
                if str(v).isdigit()
            }
            if mdm is not None
            else set()
        )
        ws = getattr(mdm, "_ws", None) if mdm is not None else None
        subscribed_tokens.update(
            {
                int(v)
                for v in (getattr(ws, "_tokens", set()) or set())
                if str(v).isdigit()
            }
        )
        confirmed_tokens = (
            {
                int(v)
                for v in (getattr(mdm, "_confirmed_subscriptions", set()) or set())
                if str(v).isdigit()
            }
            if mdm is not None
            else set()
        )
        require_depth = _env_bool("REQUIRE_FULL_DEPTH_FOR_EXECUTION", False)
        max_boot_spread = float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5")

        def build(side: Literal["CE", "PE"], sym: str | None) -> OptionSideReadiness:
            token_raw = token_by_symbol.get(sym) if sym else None
            try:
                token = int(token_raw) if token_raw is not None else None
            except (TypeError, ValueError):
                token = None
            quote = self._get_cached_quote_for_live_entry(sym) if sym else {}
            quote_fresh = False
            depth_ready = bool(
                isinstance(quote, Mapping)
                and (quote.get("depth_available") or quote.get("depth"))
            )
            if sym and quote and self._is_option_symbol_tick_fresh(sym, max_age_s=60.0):
                bid, ask, spread, _source = resolve_quote_bid_ask_spread(quote)
                ltp = (
                    _extract_float(quote, "ltp", "last_price", "last_traded_price")
                    or 0.0
                )
                quote_fresh = bool(
                    ltp > 0
                    and bid is not None
                    and ask is not None
                    and bid > 0
                    and ask > bid
                    and spread is not None
                    and spread <= max_boot_spread
                )
            if require_depth:
                depth_ready = bool(sym and self._selected_option_has_real_depth(sym))
            requested = bool(token is not None and token in desired_tokens)
            current_gen_fresh = False
            if quote_fresh and sym and mdm is not None:
                sub_gen = (
                    getattr(mdm, "_symbol_subscription_generation", {}) or {}
                ).get(sym)
                tick_gen = (
                    getattr(mdm, "_symbol_first_tick_generation", {}) or {}
                ).get(sym)
                current_gen_fresh = bool(sub_gen is not None and tick_gen == sub_gen)
            subscribed = bool(
                (sym and sym in active_subs)
                or (token is not None and token in subscribed_tokens)
                or (token is not None and token in confirmed_tokens)
                or current_gen_fresh
            )
            hist = len(self._indicator_engine.get_history(sym) or []) if sym else 0
            required = int(self._required_bars_for_symbol(sym)) if sym else 0
            blockers: list[str] = []
            if not sym:
                blockers.append("symbol_missing")
            if not subscribed:
                blockers.append("subscription_pending")
            if not quote_fresh:
                blockers.append("quote_missing")
            if require_depth and not depth_ready:
                blockers.append("depth_missing")
            history_ready = hist >= required
            if not history_ready:
                blockers.append("history_cold")
            return OptionSideReadiness(
                side,
                sym,
                token,
                subscribed,
                quote_fresh,
                depth_ready,
                hist,
                required,
                history_ready,
                bool(sym) and not blockers,
                tuple(blockers),
                requested,
            )

        return {"CE": build("CE", ce_symbol), "PE": build("PE", pe_symbol)}

    def _readiness_for_candidate_symbol(
        self,
        candidate_symbol: str | None,
        *,
        snapshot: Mapping[str, OptionSideReadiness] | None = None,
    ) -> OptionSideReadiness | None:
        if not candidate_symbol:
            return None
        norm = normalize_symbol(str(candidate_symbol))
        snap = snapshot or self._option_side_readiness_snapshot()
        for readiness in snap.values():
            if readiness.symbol and normalize_symbol(str(readiness.symbol)) == norm:
                return readiness
        return None

    def _candidate_contract_mismatch_details(
        self,
        candidate_symbol: str | None,
        *,
        snapshot: Mapping[str, OptionSideReadiness] | None = None,
        approved_replacement_symbol: str | None = None,
    ) -> dict[str, Any] | None:
        if not candidate_symbol or not is_nifty_option_symbol(str(candidate_symbol)):
            return None
        # An approved replacement is still subject to the current canonical
        # basket. Approval cannot waive contract membership or token identity.
        selection = self._current_active_contract_selection()
        candidate_norm = normalize_symbol(str(candidate_symbol))
        active_options = {
            normalize_symbol(str(symbol))
            for symbol in (
                *(getattr(selection, "option_symbols", ()) or ()),
                getattr(selection, "selected_ce", None),
                getattr(selection, "selected_pe", None),
            )
            if symbol
        }
        snap = snapshot or self._option_side_readiness_snapshot()
        selected = {"CE": snap["CE"], "PE": snap["PE"]}
        candidate_norms = self._symbol_match_keys(candidate_symbol)
        candidate_token = self._candidate_token_for_symbol(candidate_symbol)
        token_map = {
            normalize_symbol(str(symbol)): raw
            for symbol, raw in (getattr(selection, "token_by_symbol", None) or {}).items()
        }
        raw_expected_token = token_map.get(candidate_norm)
        if raw_expected_token is None and candidate_norm == normalize_symbol(
            str(getattr(selection, "selected_ce", None) or "")
        ):
            raw_expected_token = getattr(selection, "selected_ce_token", None)
        if raw_expected_token is None and candidate_norm == normalize_symbol(
            str(getattr(selection, "selected_pe", None) or "")
        ):
            raw_expected_token = getattr(selection, "selected_pe_token", None)
        try:
            expected_token = int(raw_expected_token)
        except (TypeError, ValueError):
            expected_token = 0
        # Option universe entries require a positive canonical token; a missing
        # or conflicting MDM token is not permission to execute a replacement.
        if active_options:
            if (
                candidate_norm not in active_options
                or expected_token <= 0
                or (
                    candidate_token is not None
                    and candidate_token != expected_token
                )
            ):
                return {
                    "candidate_symbol": candidate_symbol,
                    "reason": "active_basket_contract_identity_mismatch",
                    "basket_version": getattr(selection, "basket_version", None),
                    "candidate_token": candidate_token,
                    "basket_token": expected_token or None,
                    "selected_ce": getattr(selection, "selected_ce", None),
                    "selected_pe": getattr(selection, "selected_pe", None),
                }
            return None
        for readiness in selected.values():
            if readiness.symbol and candidate_norms & self._symbol_match_keys(
                readiness.symbol
            ):
                return None
            if (
                candidate_token is not None
                and readiness.token is not None
                and int(candidate_token) == int(readiness.token)
            ):
                return None
        return {
            "candidate_symbol": candidate_symbol,
            "selected_ce": selected["CE"].symbol,
            "selected_pe": selected["PE"].symbol,
            "candidate_token": candidate_token,
            "selected_ce_token": selected["CE"].token,
            "selected_pe_token": selected["PE"].token,
        }

    def _symbol_match_keys(self, symbol: str | None) -> set[str]:
        if not symbol:
            return set()
        raw = str(symbol).strip()
        stripped = raw.split(":", 1)[-1]
        keys = {raw.upper(), stripped.upper()}
        with suppress(Exception):
            keys.add(normalize_symbol(raw).upper())
        with suppress(Exception):
            keys.add(normalize_symbol(stripped).upper())
        return {key for key in keys if key}

    def _candidate_token_for_symbol(self, symbol: str | None) -> int | None:
        if not symbol:
            return None
        mdm = getattr(self, "_market_data", None)
        token_by_symbol = (
            (getattr(mdm, "_token_by_symbol", None) or {}) if mdm is not None else {}
        )
        for key in self._symbol_match_keys(symbol):
            raw = token_by_symbol.get(key)
            if raw is None:
                raw = token_by_symbol.get(key.split(":", 1)[-1])
            try:
                token = int(raw)
            except (TypeError, ValueError):
                continue
            if token > 0:
                return token
        return None

    def _emit_candidate_execution_readiness(
        self,
        readiness: OptionSideReadiness,
        *,
        live_orders_armed: bool,
        snapshot: Mapping[str, OptionSideReadiness] | None = None,
    ) -> None:
        opposite = "PE" if readiness.side == "CE" else "CE"
        snap = snapshot or self._option_side_readiness_snapshot()
        opposite_ready = bool(snap.get(opposite) and snap[opposite].executable)
        log_on_change(
            self._logger,
            key=f"CANDIDATE_EXECUTION_READINESS:{readiness.symbol}",
            state=(
                readiness.symbol,
                readiness.executable,
                readiness.blockers,
                bool(live_orders_armed),
            ),
            message="CANDIDATE_EXECUTION_READINESS candidate_symbol=%s candidate_ready=%s blockers=%s"
            % (readiness.symbol, readiness.executable, list(readiness.blockers)),
            reminder_seconds=60.0,
            level=logging.INFO,
            extra={
                "event": "CANDIDATE_EXECUTION_READINESS",
                "candidate_symbol": readiness.symbol,
                "candidate_side": readiness.side,
                "candidate_ready": readiness.executable,
                "candidate_blockers": list(readiness.blockers),
                "candidate_subscription_ready": readiness.subscribed,
                "candidate_quote_fresh": readiness.quote_fresh,
                "candidate_depth_ready": readiness.depth_ready,
                "candidate_history_count": readiness.history_count,
                "candidate_required_bars": readiness.required_bars,
                "opposite_side_ready": opposite_ready,
                "live_orders_armed": bool(live_orders_armed),
            },
        )

    def _selected_option_has_real_depth(self, symbol: str | None) -> bool:
        """Return true only when selected option has real bid/ask/depth proof."""
        if not symbol:
            return False
        mdm = getattr(self, "_market_data", None)
        candidates = [symbol, normalize_symbol(symbol)]
        runtime_key = self._runtime_ready_key(symbol)
        if runtime_key:
            candidates.append(runtime_key)
        seen: set[str] = set()
        candidates = [
            item for item in candidates if item and not (item in seen or seen.add(item))
        ]
        proof = getattr(mdm, "has_ws_tradable_quote", None)
        if callable(proof):
            try:
                proof_ok = bool(proof(candidates))
            except TypeError:
                proof_ok = any(bool(proof(item)) for item in candidates)
            except (
                Exception
            ) as exc:  # noqa: BLE001 - depth proof lookup is diagnostic; fall back to cached quote
                proof_ok = False
                log_throttled(
                    self._logger,
                    f"selected_option_depth_proof_failed:{symbol}",
                    "SELECTED_OPTION_DEPTH_PROOF_FAILED symbol=%s error_type=%s",
                    symbol,
                    type(exc).__name__,
                    interval_sec=60.0,
                    level=logging.WARNING,
                    extra={
                        "event": "SELECTED_OPTION_DEPTH_PROOF_FAILED",
                        "symbol": symbol,
                        "error_type": type(exc).__name__,
                    },
                )
            if proof_ok and any(
                self._quote_fresh_for_symbol(item, None) for item in candidates
            ):
                return True
        # _tick_has_quote_update verifies only bid/ask/depth presence; freshness is checked separately below.
        for item in candidates:
            quote = self.get_quote(item) if hasattr(self, "get_quote") else None
            if not isinstance(quote, Mapping):
                continue
            if not self._tick_has_quote_update(quote):
                continue
            bid = _extract_float(quote, "bid", "best_bid", "buy_price")
            ask = _extract_float(quote, "ask", "best_ask", "sell_price")
            if (
                bid is not None
                and ask is not None
                and bid > 0
                and ask > bid
                and self._quote_fresh_for_symbol(item, quote)
            ):
                return True
        return False

    def _quote_fresh_for_symbol(
        self, symbol: str, quote: Mapping[str, Any] | None = None
    ) -> bool:
        """Return whether an existing quote/tick for symbol is fresh enough for live gates."""
        limit = float(os.getenv("OPTION_TICK_FRESH_MAX_AGE_S", "60") or 60.0)
        if quote is not None:
            age_ms = resolve_tick_age_ms(quote)
            if age_ms is not None:
                return age_ms <= limit * 1000.0
            ts_raw = (
                quote.get("timestamp")
                or quote.get("received_at")
                or quote.get("exchange_timestamp")
            )
            if ts_raw is not None:
                try:
                    ts = pd.to_datetime(ts_raw, utc=True, errors="coerce")
                    if not pd.isna(ts):
                        return (pd.Timestamp.utcnow() - ts).total_seconds() <= limit
                except (TypeError, ValueError):
                    return False
        for source in (
            getattr(self, "_market_data", None),
            getattr(self, "_data_hub", None),
        ):
            fn = getattr(source, "time_since_last_tick", None)
            if callable(fn):
                try:
                    age = fn(symbol)
                except (TypeError, ValueError, RuntimeError):
                    continue
                if age is not None:
                    return float(age) <= limit
        return False

    def _quote_candidates_for_symbol(self, symbol: str) -> list[str]:
        candidates = [symbol, normalize_symbol(symbol)]
        runtime_key = self._runtime_ready_key(symbol)
        if runtime_key:
            candidates.append(runtime_key)
        seen: set[str] = set()
        return [
            item for item in candidates if item and not (item in seen or seen.add(item))
        ]

    def _lookup_context_quote(
        self, symbol: str
    ) -> tuple[Mapping[str, Any] | None, float | None]:
        for candidate in self._quote_candidates_for_symbol(symbol):
            for source in (
                self,
                getattr(self, "_market_data", None),
                getattr(self, "_data_hub", None),
            ):
                if source is None:
                    continue
                for method_name in (
                    "get_quote",
                    "get_symbol_snapshot",
                    "get_latest_tick",
                    "get_cached_quote",
                ):
                    method = getattr(source, method_name, None)
                    if not callable(method):
                        continue
                    try:
                        raw = method(candidate)
                    except TypeError:
                        if method_name != "get_quote":
                            continue
                        try:
                            raw = method(candidate, allow_pull=False)
                        except TypeError:
                            continue
                    if raw is None:
                        continue
                    quote = (
                        dict(raw)
                        if isinstance(raw, Mapping)
                        else {
                            "ltp": getattr(raw, "ltp", None)
                            or getattr(raw, "last_price", None)
                            or getattr(raw, "price", None),
                            "tick_age_s": getattr(raw, "tick_age_s", None),
                        }
                    )
                    price = _extract_float(quote, "ltp", "last_price", "price", "close")
                    if (
                        price is not None
                        and price > 0
                        and self._quote_fresh_for_symbol(candidate, quote)
                    ):
                        return quote, price
        return None, None

    def _underlying_context_from_strategy_manager(self) -> dict[str, Any]:
        """Read fresh manager snapshots through the canonical direction arbiter."""
        manager = getattr(self, "_strategy_manager", None)
        snapshots = (
            getattr(manager, "_latest_context_snapshots", {})
            if manager is not None
            else {}
        )
        if not isinstance(snapshots, Mapping):
            return {}
        now = time.time()
        max_age = 60.0
        live_age = getattr(manager, "_live_context_max_age_seconds", None)
        if callable(live_age):
            try:
                max_age = float(live_age())
            except (TypeError, ValueError):
                max_age = 60.0

        def _ctx_state(key: str) -> tuple[dict[str, Any], bool, str, float]:
            ctx = snapshots.get(key)
            if not isinstance(ctx, Mapping):
                return {}, False, "", max_age + 1.0
            payload = dict(ctx)
            try:
                ts = float(
                    payload.get("timestamp")
                    or payload.get("context_timestamp_epoch")
                    or 0.0
                )
            except (TypeError, ValueError):
                ts = 0.0
            raw_market_ms = _extract_float(payload, "last_tick_ts_ms")
            if raw_market_ms is not None and raw_market_ms > 10_000_000_000:
                ts = raw_market_ms / 1000.0
            age = now - ts if ts > 0 else max_age + 1.0
            bias = str(
                payload.get("direction_bias")
                or payload.get("underlying_direction_bias")
                or ""
            ).upper()
            return payload, _context_snapshot_fresh(payload, max_age_seconds=max_age, now_ts=now), bias, age

        spot_ctx, spot_fresh, spot_bias, spot_age = _ctx_state("spot_context")
        fut_ctx, fut_fresh, fut_bias, fut_age = _ctx_state("futures_context")
        active_future = getattr(self, "_active_futures_symbol", None)
        if active_future and fut_ctx and normalize_symbol(str(fut_ctx.get("symbol") or "")) != normalize_symbol(str(active_future)):
            fut_fresh = False
        output: dict[str, Any] = {}
        if spot_ctx or fut_ctx or os.getenv("EXECUTION_MODE", "SHADOW").strip().upper() == "LIVE":
            # Overwrite both roles together; a missing or stale role must not
            # leave previous indicator-context values available as live inputs.
            output.update(
                spot_context=spot_ctx if spot_fresh else {},
                futures_context=fut_ctx if fut_fresh else {},
                spot_fresh=spot_fresh,
                futures_fresh=fut_fresh,
                spot_ltp=spot_ctx.get("ltp") if spot_fresh else None,
                spot_vwap=spot_ctx.get("vwap") if spot_fresh else None,
                futures_ltp=fut_ctx.get("ltp") if fut_fresh else None,
                futures_vwap=fut_ctx.get("vwap") if fut_fresh and fut_ctx.get("vwap_source") == "active_future_quote_vwap" else None,
                futures_vwap_slope=fut_ctx.get("vwap_slope") if fut_fresh else None,
                futures_volume_ratio=fut_ctx.get("futures_volume_ratio") if fut_fresh else None,
            )
            # Clear any earlier option/runtime directional conclusion when the
            # current authoritative snapshots cannot resolve a direction.
            output.update(
                direction_bias=None,
                underlying_direction_bias=None,
                underlying_direction_confidence=None,
                direction_confidence=None,
                context_age_seconds=None,
                context_fresh=spot_fresh or fut_fresh,
            )
        def _observation(ctx, fresh, bias, age, source):
            if not fresh or bias not in {"CE", "PE"} or age > max_age:
                return None
            try:
                return UnderlyingDirectionObservation(
                    bias=bias,
                    confidence=ctx.get("underlying_direction_confidence") or 0.0,
                    age_seconds=age,
                    source=source,
                )
            except ValueError:
                return None

        resolution = arbitrate_underlying_direction(
            _observation(spot_ctx, spot_fresh, spot_bias, spot_age, "spot_context"),
            _observation(fut_ctx, fut_fresh, fut_bias, fut_age, "futures_context"),
            pending_reversal=bool(
                (spot_fresh and spot_ctx.get("direction_reversal_candidate"))
                or (fut_fresh and fut_ctx.get("direction_reversal_candidate"))
            ),
        )
        if not output:
            return output
        output["underlying_direction_state"] = resolution.state.value
        output["direction_resolution_reason"] = resolution.reason
        output["direction_transition"] = (
            resolution.state is UnderlyingDirectionState.TRANSITION
        )
        if resolution.conflict:
            output["direction_context_conflict"] = True
        observation = resolution.observation
        if observation is None:
            return output
        selected_ctx = fut_ctx if observation.source == "futures_context" else spot_ctx
        output["direction_bias"] = observation.bias
        output["underlying_direction_bias"] = observation.bias
        output["underlying_direction_confidence"] = observation.confidence
        output["direction_confidence"] = observation.confidence
        output["context_age_seconds"] = observation.age_seconds
        output["context_fresh"] = True
        output["direction_context_source"] = observation.source
        output["direction_context_reasons"] = selected_ctx.get(
            "direction_context_reasons"
        )
        return output

    def _refresh_underlying_context_snapshots(
        self, *, trace_id: str | None = None
    ) -> None:
        """Update StrategyManager context snapshots before selected option evaluation."""
        manager = getattr(self, "_strategy_manager", None)
        if manager is None or not hasattr(manager, "generate_signal"):
            return
        raw_symbols = ["NSE:NIFTY"]
        active_future_resolver = getattr(
            self, "_resolve_active_futures_symbol_for_metrics", None
        )
        if not callable(active_future_resolver):
            active_future_resolver = getattr(
                manager, "_resolve_active_futures_symbol_for_metrics", None
            )
        if callable(active_future_resolver):
            active_future = active_future_resolver()
        else:
            active_future = getattr(self, "_active_futures_symbol", None)
        if active_future:
            raw_symbols.append(str(active_future))
        raw_symbols.extend(
            str(sym) for sym in sorted(getattr(self, "_active_symbols", set()) or set())
        )
        context_symbols: list[str] = []
        seen: set[str] = set()
        for raw_symbol in raw_symbols:
            normalized = normalize_symbol(raw_symbol)
            if (
                not normalized
                or normalized in seen
                or not self._is_context_symbol(normalized)
            ):
                continue
            if self._is_context_symbol_suspended(normalized):
                continue
            seen.add(normalized)
            context_symbols.append(normalized)
        for ctx_symbol in context_symbols:
            _quote, price = self._lookup_context_quote(ctx_symbol)
            if price is None or price <= 0:
                continue
            try:
                manager.generate_signal(ctx_symbol, float(price), trace_id=trace_id)
            except TypeError:
                manager.generate_signal(ctx_symbol, float(price))
            except (
                Exception
            ) as exc:  # noqa: BLE001 - context refresh failure is logged, not hidden
                log_throttled(
                    self._logger,
                    f"context_snapshot_refresh_failed:{ctx_symbol}",
                    "CONTEXT_SNAPSHOT_REFRESH_FAILED symbol=%s error_type=%s error=%s",
                    ctx_symbol,
                    type(exc).__name__,
                    str(exc),
                    interval_sec=30.0,
                    level=logging.WARNING,
                    extra={
                        "event": "CONTEXT_SNAPSHOT_REFRESH_FAILED",
                        "symbol": ctx_symbol,
                        "error_type": type(exc).__name__,
                        "reason": "pre_option_context_refresh",
                    },
                )

    def _is_selected_option_symbol(self, symbol: str) -> bool:
        """Return whether symbol exactly matches the current selected CE/PE contract."""
        normalized = self._normalize_symbol(symbol)
        if not normalized:
            return False

        def _basket_selected(basket: Any) -> set[str]:
            if not basket:
                return set()
            if isinstance(basket, Mapping):
                values = (
                    basket.get("selected_ce"),
                    basket.get("selected_pe"),
                    basket.get("selected_ce_symbol"),
                    basket.get("selected_pe_symbol"),
                )
            else:
                values = (
                    getattr(basket, "selected_ce", None),
                    getattr(basket, "selected_pe", None),
                    getattr(basket, "selected_ce_symbol", None),
                    getattr(basket, "selected_pe_symbol", None),
                )
            return {self._normalize_symbol(str(value)) for value in values if value}

        selected = {
            self._normalize_symbol(str(raw))
            for raw in (
                getattr(self, "_active_selected_ce", None),
                getattr(self, "_active_selected_pe", None),
                getattr(self, "_selected_ce_symbol", None),
                getattr(self, "_selected_pe_symbol", None),
                getattr(self, "_pending_selected_ce", None),
                getattr(self, "_pending_selected_pe", None),
            )
            if raw
        }
        selected |= _basket_selected(getattr(self, "_active_contract_basket", None))
        data_hub = getattr(self, "_data_hub", None)
        selected |= _basket_selected(getattr(data_hub, "_active_contract_basket", None))
        mdm = getattr(data_hub, "_mdm", None) or getattr(self, "_market_data", None)
        selected |= _basket_selected(getattr(mdm, "_active_contract_basket", None))
        return bool(selected and normalized in selected)

    def _request_selected_option_history_prewarm(
        self,
        symbol: str,
        *,
        bars_before: int,
        required_bars: int,
        trace_id: str | None = None,
        selected: bool | None = None,
    ) -> None:
        now = time.monotonic()
        if selected is None:
            selected = self._is_selected_option_symbol(symbol)
        request_event = (
            "SELECTED_OPTION_HISTORY_PREWARM_REQUESTED"
            if selected
            else "OPTION_CONTEXT_HISTORY_PREWARM_REQUESTED"
        )
        result_event = (
            "SELECTED_OPTION_HISTORY_PREWARM_RESULT"
            if selected
            else "OPTION_CONTEXT_HISTORY_PREWARM_RESULT"
        )
        if not selected and bars_before >= required_bars:
            return
        data_hub = getattr(self, "_data_hub", None)
        mdm = getattr(data_hub, "_mdm", None)
        inflight = getattr(mdm, "_history_inflight", {}) if mdm is not None else {}
        inflight_entry = (
            inflight.get((symbol, "minute")) if isinstance(inflight, Mapping) else None
        )
        if (
            not selected
            and inflight_entry
            and int(inflight_entry[0] or 0) >= required_bars
        ):
            return
        if not selected and get_runtime_market_mode() != "OPEN":
            return
        last = float(self._selected_option_prewarm_last.get(symbol, 0.0) or 0.0)
        if (
            (now - last) < self._selected_option_prewarm_cooldown_s
            or symbol in self._selected_option_prewarm_inflight
        ):
            return
        self._selected_option_prewarm_last[symbol] = now
        self._selected_option_prewarm_inflight.add(symbol)
        self._logger.info(
            "%s symbol=%s bars_before=%s required_bars=%s",
            request_event,
            symbol,
            bars_before,
            required_bars,
            extra={
                "event": request_event,
                "symbol": symbol,
                "bars_before": bars_before,
                "required_bars": required_bars,
                "trace_id": trace_id,
            },
        )
        ensurer = getattr(self, "_runtime_history_ensurer", None)
        if not callable(ensurer):
            # Spec §3: no production fallback to DataHub/raw-row reseed. If the
            # canonical orchestrator was never injected, fail safe: clear the
            # inflight marker, emit a controlled diagnostic, leave cold.
            self._selected_option_prewarm_inflight.discard(symbol)
            self._logger.warning(
                "CANONICAL_HISTORY_ENSURER_MISSING symbol=%s role=%s required_bars=%s",
                symbol,
                "selected_option" if selected else "option_context",
                required_bars,
                extra={
                    "event": "CANONICAL_HISTORY_ENSURER_MISSING",
                    "symbol": symbol,
                    "role": "selected_option" if selected else "option_context",
                    "required_bars": required_bars,
                    "trace_id": trace_id,
                },
            )
            return
        policy = HistoryReadinessPolicy.from_env()
        max_bars = max(required_bars, policy.smc_min_bars)

        async def _do_prewarm_canonical() -> None:
            """Canonical path: delegate to the injected runtime orchestrator."""
            success = False
            bars_after = bars_before
            reason = (
                "selected_option_history_cold"
                if selected
                else "option_context_history_cold"
            )
            source = "canonical_runtime_history_ensurer"
            role = "selected_option" if selected else "option_context"
            try:
                result = ensurer(
                    symbol,
                    role=role,
                    phase="prewarm",
                    reason=reason,
                    required_bars=required_bars,
                    target_bars=max_bars,
                )
                if inspect.isawaitable(result):
                    result = await result
                bars_after = self._history_count_for_symbol(symbol)
                success = (
                    bool(
                        getattr(result, "minimum_ready", None)
                        if result is not None
                        else False
                    )
                    or bars_after >= required_bars
                )
                hydration = (
                    getattr(result, "hydration", None) if result is not None else None
                )
                fetched_rows = (
                    int(getattr(hydration, "fetched_rows", 0) or 0)
                    if hydration is not None
                    else 0
                )
                self._emit_history_hydration_trace(
                    symbol,
                    source=source,
                    fetched_bars=fetched_rows,
                    ingested_bars=bars_after,
                )
            except Exception as exc:  # noqa: BLE001 - orchestration boundary
                success = False
                source = "canonical_ensurer_exception"
                reason = type(exc).__name__
                bars_after = self._history_count_for_symbol(symbol)
            finally:
                self._selected_option_prewarm_inflight.discard(symbol)
                success = bool(success and bars_after >= required_bars)
                if (
                    not success
                    and bars_after < required_bars
                    and reason
                    in {
                        "scheduled",
                        "selected_option_history_cold",
                        "option_context_history_cold",
                    }
                ):
                    reason = "insufficient_bars"
                self._maybe_promote_pending_active_basket(
                    source="selected_option_history_prewarm"
                )
                self._logger.info(
                    "%s symbol=%s bars_before=%s bars_after=%s required_bars=%s success=%s",
                    result_event,
                    symbol,
                    bars_before,
                    bars_after,
                    required_bars,
                    success,
                    extra={
                        "event": result_event,
                        "symbol": symbol,
                        "bars_before": bars_before,
                        "bars_after": bars_after,
                        "required_bars": required_bars,
                        "success": success,
                        "reason": reason,
                        "source": source,
                        "trace_id": trace_id,
                    },
                )

        _prewarm_coro = _do_prewarm_canonical
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_prewarm_coro())
        except RuntimeError:
            threading.Thread(
                target=lambda: asyncio.run(_prewarm_coro()),
                name=f"selected-option-prewarm-{symbol}",
                daemon=True,
            ).start()
        except Exception as exc:
            self._selected_option_prewarm_inflight.discard(symbol)
            self._logger.info(
                "%s symbol=%s bars_before=%s bars_after=%s required_bars=%s success=%s",
                result_event,
                symbol,
                bars_before,
                bars_before,
                required_bars,
                False,
                extra={
                    "event": result_event,
                    "symbol": symbol,
                    "bars_before": bars_before,
                    "bars_after": bars_before,
                    "required_bars": required_bars,
                    "success": False,
                    "reason": type(exc).__name__,
                    "source": "prewarm_scheduler_exception",
                    "trace_id": trace_id,
                },
            )

    def set_runtime_history_ensurer(self, ensurer: Callable[..., Any] | None) -> None:
        """Args: canonical hydration callback (or None to clear). Returns: None.
        Injected by the app/runtime layer so prewarm routes through the single
        canonical orchestration path instead of a Runner-owned reseed lifecycle.
        Raises: none.
        """
        self._runtime_history_ensurer = ensurer

    def runner_history_count(self, symbol: str) -> int:
        """Args: symbol. Returns: Runner-owned symbol-history bar count (distinct
        from IndicatorEngine). Read-only; returns 0 on missing state. Raises: none.
        """
        try:
            normalized = self._normalize_symbol(symbol)
            return len(self._symbol_history.get(normalized, []) or [])
        except Exception:
            return 0

    def inspect_recent_canonical_history(
        self, symbol: str, *, last_n: int = 5
    ) -> dict[str, Any]:
        """Read-only completed-candle OHLCV parity across canonical/runner/indicator.

        A sufficient bar count is not evidence that the prices and volumes agree.
        Reuse the canonical MDM cache and existing timestamp normalization; never
        fetch broker history, mutate an OHLC value, or infer a missing candle.
        """
        count = max(1, min(10, int(last_n)))
        normalized = self._normalize_symbol(symbol)
        window = max(12, 2 * count)
        try:
            canonical_rows = self._get_mdm_bars(normalized, window) or []
            runner_rows = list((self._symbol_history.get(normalized) or [])[-window:])
            indicator_rows = list(
                self._indicator_engine.get_history(
                    normalized, count=window, field="bars"
                ) or []
            )
        except Exception as exc:
            return {
                "status": "unavailable",
                "reason": type(exc).__name__,
                "checked_bars": 0,
                "first_mismatch": None,
            }

        def fingerprint(rows: Sequence[Any]) -> dict[datetime, tuple[float, ...]]:
            observed: dict[datetime, tuple[float, ...]] = {}
            for row in rows:
                minute = self._history_row_timestamp(row)
                if minute is None:
                    continue
                values = [
                    row.get(field) if isinstance(row, Mapping)
                    else getattr(row, field, None)
                    for field in ("open", "high", "low", "close", "volume")
                ]
                try:
                    numeric = tuple(float(value) for value in values)
                except (TypeError, ValueError):
                    continue
                if all(math.isfinite(value) for value in numeric):
                    observed[minute] = numeric
            return observed

        canonical = fingerprint(canonical_rows)
        runner = fingerprint(runner_rows)
        indicator = fingerprint(indicator_rows)
        minutes = sorted(canonical)[-count:]
        if len(minutes) < count:
            return {
                "status": "unavailable",
                "reason": "insufficient_canonical_completed_bars",
                "checked_bars": len(minutes),
                "first_mismatch": None,
            }

        first_mismatch: dict[str, Any] | None = None
        mismatch_count = 0
        for projection_name, projection in (("runner", runner), ("indicator", indicator)):
            for minute in minutes:
                expected = canonical[minute]
                actual = projection.get(minute)
                if actual is None:
                    issue = {
                        "projection": projection_name,
                        "minute": minute.isoformat(),
                        "field": "missing_completed_candle",
                    }
                else:
                    issue = None
                    for field_name, canonical_value, observed_value in zip(
                        ("open", "high", "low", "close", "volume"), expected, actual
                    ):
                        if not math.isclose(
                            canonical_value, observed_value,
                            rel_tol=0.0, abs_tol=0.000001
                        ):
                            issue = {
                                "projection": projection_name,
                                "minute": minute.isoformat(),
                                "field": field_name,
                                "canonical": canonical_value,
                                "observed": observed_value,
                            }
                            break
                if issue is not None:
                    mismatch_count += 1
                    if first_mismatch is None:
                        first_mismatch = issue
        return {
            "status": "match" if mismatch_count == 0 else "mismatch",
            "checked_bars": len(minutes),
            "mismatch_count": mismatch_count,
            "first_mismatch": first_mismatch,
            "canonical_last_minute": minutes[-1].isoformat(),
        }

    def history_tail_timestamps(
        self, symbol: str, *, limit: int = 12
    ) -> dict[str, list[Any]]:
        """Sample existing runner/indicator bar identities; never alter history."""
        count = max(1, min(16, int(limit)))
        normalized = self._normalize_symbol(symbol)
        try:
            with self._lock:
                rows = list((self._symbol_history.get(normalized) or [])[-count:])
            runner_times = [
                bar.get("timestamp") if isinstance(bar, Mapping)
                else getattr(bar, "timestamp", None)
                for bar in rows
            ]
        except Exception:
            runner_times = []
        try:
            engine = self._indicator_engine
            rows = engine.get_history(normalized, count=count, field="bars") or []
            indicator_times = [
                row.get("timestamp") if isinstance(row, Mapping)
                else getattr(row, "timestamp", None)
                for row in rows[-count:]
            ]
        except Exception:
            indicator_times = []
        return {"runner": runner_times, "indicator": indicator_times}

    def indicator_history_count(self, symbol: str) -> int:
        """Args: symbol. Returns: IndicatorEngine history bar count. Read-only;
        returns 0 on missing state. Raises: none.
        """
        try:
            normalized = self._normalize_symbol(symbol)
            count_fn = getattr(self._indicator_engine, "history_count", None)
            if callable(count_fn):
                return int(count_fn(normalized))
            return len(self._indicator_engine.get_history(normalized) or [])
        except Exception:
            return 0

    def _history_count_for_symbol(self, symbol: str) -> int:
        try:
            count_fn = getattr(self._indicator_engine, "history_count", None)
            if callable(count_fn):
                return int(count_fn(symbol))
            return len(self._indicator_engine.get_history(symbol) or [])
        except Exception:
            return 0

    def _same_bar_eval_reason(
        self,
        *,
        symbol: str,
        price: float,
        tick: Mapping[str, Any],
        candle_count: int,
        now_ts: float,
        volume_delta: int = 0,
    ) -> str | None:
        """Return reason for intentional same-bar strategy evaluation, else None."""
        bid = float(tick.get("bid") or 0.0)
        ask = float(tick.get("ask") or 0.0)
        tick_ts = float(tick.get("timestamp_epoch") or tick.get("ts") or 0.0)
        if not _env_bool("RUNNER_ENABLE_INTRABAR_STRATEGY_EVAL", True):
            self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
                "intrabar_eval_env_disabled"
            )
            return None
        # A selected option can have a current-generation WS quote and warm
        # history before its first *locally completed* live candle. Keep the
        # candle provenance unchanged, but do not starve same-bar evaluation.
        if self._data_phase.get(symbol) != "LIVE" and not (
            self._is_selected_option_symbol(symbol)
            and self._is_option_symbol_tick_fresh(symbol)
        ):
            self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
                "intrabar_eval_non_live_phase"
            )
            return None
        required = self._required_bars_for_symbol(symbol)
        if candle_count < required:
            self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
                "intrabar_eval_insufficient_bars"
            )
            self._last_same_bar_eval_block_detail_by_symbol[symbol] = {
                "candle_count": candle_count,
                "required": required,
            }
            return None
        normalized = normalize_symbol(symbol)
        selected_ce = normalize_symbol(
            str(getattr(self, "_active_selected_ce", "") or "")
        )
        selected_pe = normalize_symbol(
            str(getattr(self, "_active_selected_pe", "") or "")
        )
        selected_set = {s for s in (selected_ce, selected_pe) if s}
        is_selected_option = normalized in selected_set
        is_context = normalized in {
            "NSE:NIFTY",
            "NIFTY",
            "NFO:NIFTY26MAYFUT",
        } or normalized.endswith("FUT")
        near_selected = False
        try:
            symbol_strike = self._extract_strike_from_symbol(normalized)
            same_side_selected = (
                selected_ce
                if normalized.endswith("CE")
                else selected_pe if normalized.endswith("PE") else ""
            )
            selected_strike = (
                self._extract_strike_from_symbol(same_side_selected)
                if same_side_selected
                else None
            )
            if symbol_strike is not None and selected_strike is not None:
                near_selected_threshold = float(
                    os.getenv("RUNNER_INTRABAR_NEAR_SELECTED_POINTS", "100") or "100"
                )
                near_selected = (
                    abs(float(symbol_strike) - float(selected_strike))
                    <= near_selected_threshold
                )
        except Exception:
            near_selected = False
        if not is_selected_option and not near_selected and not is_context:
            interval = float(
                os.getenv("RUNNER_INTRABAR_EVAL_NON_SELECTED_SECONDS", "60") or "60"
            )
        else:
            interval = float(
                os.getenv("RUNNER_INTRABAR_EVAL_SELECTED_SECONDS", "10") or "10"
            )
        if is_selected_option and self._direction_context_retry_due(normalized)["direction_context_retry_due"]:
            return "same_bar_context_generation_eval"
        last_eval_ts = float(self._last_same_bar_eval_ts_by_symbol.get(symbol, 0.0))
        if now_ts - last_eval_ts >= interval:
            self._last_same_bar_eval_block_reason_by_symbol.pop(symbol, None)
            self._last_same_bar_eval_block_detail_by_symbol.pop(symbol, None)
            return "same_bar_periodic_eval"
        if not is_selected_option and not near_selected and not is_context:
            self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
                "intrabar_eval_non_selected_waiting"
            )
            return None
        if is_selected_option or near_selected:
            last_price = float(self._last_eval_price_by_symbol.get(symbol, 0.0) or 0.0)
            detail: dict[str, Any] = {}
            if last_price > 0 and price > 0:
                move_pct = abs(price - last_price) / last_price * 100.0
                min_move_pct = float(
                    os.getenv("RUNNER_INTRABAR_EVAL_MIN_PRICE_MOVE_PCT", "0.12")
                    or "0.12"
                )
                detail["price_move_pct"] = round(move_pct, 4)
                if move_pct >= min_move_pct:
                    self._last_same_bar_eval_block_reason_by_symbol.pop(symbol, None)
                    self._last_same_bar_eval_block_detail_by_symbol.pop(symbol, None)
                    return "same_bar_price_move_eval"
            last_quote = self._last_same_bar_eval_block_detail_by_symbol.get(symbol, {})
            spread_now = (ask - bid) if ask > bid > 0 else 0.0
            last_spread = float(last_quote.get("spread_now") or 0.0)
            spread_delta = abs(spread_now - last_spread)
            spread_trigger = spread_delta >= float(
                os.getenv("RUNNER_INTRABAR_SPREAD_DELTA_MIN", "0.25") or "0.25"
            )
            ts_changed = tick_ts > float(last_quote.get("tick_ts") or 0.0)
            # The caller already resolved the trusted per-tick interval volume.
            volume_trigger = volume_delta >= float(
                os.getenv("RUNNER_INTRABAR_VOLUME_DELTA_MIN", "100") or "100"
            )
            detail.update(
                {
                    "volume_delta": round(volume_delta, 2),
                    "spread_now": round(spread_now, 4),
                    "spread_delta": round(spread_delta, 4),
                    "bid_ask_fresh": bool(ts_changed),
                    "tick_ts": tick_ts,
                }
            )
            if spread_trigger or ts_changed or volume_trigger:
                self._last_same_bar_eval_block_reason_by_symbol.pop(symbol, None)
                self._last_same_bar_eval_block_detail_by_symbol.pop(symbol, None)
                return "same_bar_market_update_eval"
            self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
                "intrabar_eval_conditions_not_met"
            )
            self._last_same_bar_eval_block_detail_by_symbol[symbol] = detail
            return None
        self._last_same_bar_eval_block_reason_by_symbol[symbol] = (
            "intrabar_eval_interval_not_elapsed"
        )
        return None

    def _is_tradable_symbol(self, symbol: str) -> bool:
        """Return True when symbol is a tradable NIFTY option. Args: symbol. Returns: bool. Raises: none."""
        value = str(symbol or "").upper()
        return value.startswith("NFO:NIFTY") and (
            value.endswith("CE") or value.endswith("PE")
        )

    def _is_tradable_option_symbol(self, symbol: str) -> bool:
        """Compatibility alias for option-tradability checks."""
        return self._is_tradable_symbol(symbol)

    @staticmethod
    def _tick_has_quote_update(tick: Mapping[str, Any]) -> bool:
        """Return True when tick carries depth or valid top-of-book quote."""

        def _safe_float(value: Any) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        depth_payload = tick.get("depth")
        bid_value = _safe_float(
            tick.get("bid")
            or tick.get("best_bid")
            or tick.get("best_bid_price")
            or tick.get("buy_price")
        )
        ask_value = _safe_float(
            tick.get("ask")
            or tick.get("best_ask")
            or tick.get("best_ask_price")
            or tick.get("sell_price")
        )
        has_top_of_book = bid_value > 0.0 and ask_value > 0.0
        return bool(depth_payload) or has_top_of_book

    def get_quote(self, symbol: str) -> dict[str, Any] | None:
        """Return freshest cached quote available from DataHub/MDM."""
        normalized = normalize_symbol(symbol)
        for source in (self._data_hub, self._market_data):
            if source is None:
                continue
            for name in ("get_quote", "get_symbol_snapshot", "get_latest_tick"):
                fn = getattr(source, name, None)
                if not callable(fn):
                    continue
                try:
                    if name == "get_quote":
                        try:
                            raw = fn(normalized, allow_pull=False)
                        except TypeError:
                            raw = fn(normalized)
                    else:
                        raw = fn(normalized)
                except Exception:
                    continue
                if raw is None:
                    continue
                if isinstance(raw, Mapping):
                    payload = dict(raw)
                else:
                    payload = {
                        "ltp": getattr(raw, "ltp", None)
                        or getattr(raw, "last_price", None)
                        or getattr(raw, "price", None),
                        "bid": getattr(raw, "bid", None)
                        or getattr(raw, "best_bid", None),
                        "ask": getattr(raw, "ask", None)
                        or getattr(raw, "best_ask", None),
                        "tick_age_s": getattr(raw, "tick_age_s", None),
                        "ts_ns": getattr(raw, "ts_ns", None),
                    }
                ltp = _extract_float(payload, "ltp", "last_price", "price", "close")
                if ltp is not None and ltp > 0:
                    return payload
        return None

    def _runtime_quote_age_seconds(
        self,
        symbol: str,
        quote: Mapping[str, Any],
        tick: Mapping[str, Any],
    ) -> float | None:
        """Resolve strategy quote age from the live WebSocket authority first."""
        normalized = normalize_symbol(symbol)
        live_mode = False
        try:
            live_mode = bool(self._resolve_execution_mode_snapshot().is_live_mode)
        except Exception:
            live_mode = False

        if live_mode:
            mdm = getattr(self, "_market_data", None)
            live_ws_age = getattr(mdm, "time_since_last_live_ws_tick", None)
            if callable(live_ws_age):
                try:
                    age = live_ws_age(normalized)
                except (TypeError, ValueError, RuntimeError):
                    return None
                if age is None:
                    return None
                try:
                    return max(0.0, float(age))
                except (TypeError, ValueError):
                    return None

        for payload in (quote, tick):
            age = resolve_tick_age_seconds(payload)
            if age is not None:
                return age

        for source in (
            getattr(self, "_market_data", None),
            getattr(self, "_data_hub", None),
        ):
            time_since_tick = getattr(source, "time_since_last_tick", None)
            if not callable(time_since_tick):
                continue
            try:
                age = time_since_tick(normalized)
            except (TypeError, ValueError, RuntimeError):
                continue
            if age is not None:
                try:
                    return max(0.0, float(age))
                except (TypeError, ValueError):
                    continue
        return None

    def _current_eval_bar_key(
        self, symbol: str, tick: Mapping[str, Any] | None = None
    ) -> Any:
        """Return the current evaluation bar identity for same-bar throttling."""
        symbol_norm = normalize_symbol(symbol)
        version = int(
            (getattr(self, "_candle_versions", {}) or {}).get(symbol_norm, 0) or 0
        )
        if version > 0:
            return ("version", version)
        if tick:
            for key in (
                "bar_key",
                "candle_key",
                "bar_ts",
                "candle_ts",
                "timestamp",
                "ts",
            ):
                value = tick.get(key)
                if value not in (None, ""):
                    return (key, str(value))
        last_bar = (getattr(self, "_last_bar_ts", {}) or {}).get(symbol_norm)
        if last_bar is not None:
            return (
                "last_bar_ts",
                (
                    last_bar.isoformat()
                    if hasattr(last_bar, "isoformat")
                    else str(last_bar)
                ),
            )
        return ("symbol", symbol_norm)

    def _quote_update_version_for_eval(self, symbol: str) -> int | None:
        """Return quote update version for pregate diagnostics when available."""
        symbol_norm = normalize_symbol(symbol)
        try:
            value = (getattr(self, "_quote_update_versions", {}) or {}).get(symbol_norm)
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
        for source in (
            getattr(self, "_data_hub", None),
            getattr(self, "_market_data", None),
        ):
            fn = getattr(source, "quote_update_version", None)
            if not callable(fn):
                continue
            try:
                value = fn(symbol_norm)
            except Exception:
                continue
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                continue
        return None

    def _should_skip_symbol_eval(
        self,
        symbol: str,
        tick: Mapping[str, Any] | None = None,
        *,
        bar_key: Any | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Apply only the same-bar periodic evaluation throttle."""
        cfg = getattr(self, "_config", StrategyRunnerConfig())
        symbol_norm = normalize_symbol(symbol)
        now_mono = time.monotonic()
        current_bar_key = (
            bar_key
            if bar_key is not None
            else self._current_eval_bar_key(symbol_norm, tick)
        )
        last_bar_key = (getattr(self, "_last_eval_bar_key_by_symbol", {}) or {}).get(
            symbol_norm
        )
        last_eval_at = float(
            (getattr(self, "_last_periodic_eval_at_by_symbol", {}) or {}).get(
                symbol_norm, 0.0
            )
            or 0.0
        )
        interval = max(
            float(getattr(cfg, "same_bar_periodic_eval_seconds", 5.0) or 5.0), 3.0
        )
        env_min_ms = parse_float_env(os.getenv("RUNNER_EVAL_MIN_INTERVAL_MS"), 0.0)
        if env_min_ms > 0:
            interval = max(interval, env_min_ms / 1000.0)
        elapsed = (now_mono - last_eval_at) if last_eval_at > 0 else None
        details: dict[str, Any] = {
            "bar_key": current_bar_key,
            "same_bar_elapsed_s": round(elapsed, 3) if elapsed is not None else None,
            "same_bar_interval_s": interval,
            "pregate_reason": "ok",
            "eval_throttle_elapsed_s": (
                round(elapsed, 3) if elapsed is not None else None
            ),
            "quote_update_version": self._quote_update_version_for_eval(symbol_norm),
            "data_phase": (getattr(self, "_data_phase", {}) or {}).get(symbol_norm),
        }
        direction_retry = self._direction_context_retry_due(symbol_norm)
        details.update(direction_retry)
        if (
            last_bar_key == current_bar_key
            and last_eval_at > 0
            and elapsed is not None
            and elapsed < interval
            and not direction_retry["direction_context_retry_due"]
        ):
            details["pregate_reason"] = "same_bar_periodic_eval_throttled"
            self._bump_cpu_metric("skipped_by_eval_throttle")
            return True, "same_bar_periodic_eval_throttled", details
        if (
            last_bar_key == current_bar_key
            and last_eval_at > 0
            and elapsed is not None
            and elapsed < interval
            and direction_retry["direction_context_retry_due"]
        ):
            self._logger.info(
                "RUNNER_CONTEXT_GENERATION_REEVALUATION symbol=%s "
                "previous_reason=%s previous_generation=%s current_generation=%s",
                symbol_norm,
                direction_retry.get("previous_context_block_reason"),
                direction_retry.get("last_eval_direction_context_generation"),
                direction_retry.get("direction_context_generation"),
                extra={
                    "event": "RUNNER_CONTEXT_GENERATION_REEVALUATION",
                    "symbol": symbol_norm,
                    **direction_retry,
                },
            )
        # CPU shortcut: during the midday pause with no open positions there is
        # nothing a full strategy evaluation could lead to (entries blocked),
        # so skip it entirely. Exit management and data health are untouched.
        if self._midday_idle_skip_active():
            details["pregate_reason"] = "midday_pause_idle_skip"
            self._bump_cpu_metric("skipped_by_midday_pause")
            return True, "midday_pause_idle_skip", details
        # CPU cap: only evaluate the selected pair plus the nearest strikes up
        # to MAX_LIVE_OPTION_SYMBOLS. Far context strikes still stream data
        # (OI/IV context) but do not pay full strategy-evaluation cost.
        whitelist = getattr(self, "_eval_option_whitelist", None)
        if (
            whitelist
            and symbol_norm.endswith(("CE", "PE"))
            and symbol_norm not in whitelist
        ):
            details["pregate_reason"] = "eval_capped_far_strike"
            self._bump_cpu_metric("skipped_by_option_cap")
            return True, "eval_capped_far_strike", details
        self._bump_cpu_metric("evaluated_symbols")
        return False, "ok", details

    def _current_direction_context_generation(
        self,
    ) -> tuple[tuple[str, int, str], ...]:
        """Return the completed-bar and accepted-regime generations."""
        versions = getattr(self, "_candle_versions", {}) or {}
        last_bars = getattr(self, "_last_bar_ts", {}) or {}
        generation: list[tuple[str, int, str]] = []
        for context_symbol in sorted(getattr(self, "_active_symbols", set()) or set()):
            if self._symbol_role_for_runner(context_symbol) not in {
                "spot_context",
                "futures_context",
            }:
                continue
            raw_bar = last_bars.get(context_symbol)
            bar_identity = (
                raw_bar.isoformat()
                if hasattr(raw_bar, "isoformat")
                else str(raw_bar or "")
            )
            generation.append(
                (
                    context_symbol,
                    int(versions.get(context_symbol, 0) or 0),
                    bar_identity,
                )
            )
        regime_manager = getattr(
            getattr(self, "_strategy_manager", None), "_regime_manager", None
        )
        confirmed_generation = getattr(
            regime_manager, "get_confirmed_directional_generation", None
        )
        if callable(confirmed_generation):
            confirmed = confirmed_generation()
            if confirmed is not None:
                generation.append(confirmed)
        return tuple(generation)

    def _direction_context_retry_due(self, symbol: str) -> dict[str, Any]:
        """Allow one prompt retry after a recoverable underlying-context rejection."""
        symbol_norm = normalize_symbol(symbol)
        current_generation = self._current_direction_context_generation()
        last_generation = (
            getattr(self, "_last_eval_direction_generation_by_symbol", {}) or {}
        ).get(symbol_norm, ())
        details = {
            "direction_context_generation": current_generation,
            "last_eval_direction_context_generation": last_generation,
            "direction_context_retry_due": False,
        }
        if (
            self._symbol_role_for_runner(symbol_norm) != "tradable_option"
            or current_generation == last_generation
        ):
            return details
        decision_getter = getattr(
            getattr(self, "_strategy_manager", None),
            "get_last_no_signal_decision",
            None,
        )
        if not callable(decision_getter):
            return details
        decision = decision_getter(symbol_norm)
        if decision is None:
            return details
        reason = str(
            getattr(decision, "final_block_reason", None)
            or getattr(decision, "reason", "")
            or ""
        )
        previous_reason = getattr(decision, "reason", None)
        regime_gate = getattr(decision, "blocked_at", None) == "regime_gate"
        confirmed_now = (
            current_generation[-1]
            if current_generation and current_generation[-1][0] == "regime_confirmation"
            else None
        )
        new_confirmation = confirmed_now is not None and confirmed_now not in last_generation
        current_bars = tuple(x for x in current_generation if x[0] != "regime_confirmation")
        previous_bars = tuple(x for x in last_generation if x[0] != "regime_confirmation")
        bars_changed = current_bars != previous_bars
        # Losing a previously confirmed marker is not new evidence to retry on.
        pairing_recovered = bool(
            regime_gate
            and previous_reason == "regime_volume_alignment_pending"
            and (bars_changed or new_confirmation)
        )
        # This schedules a full re-evaluation, never trades the quiet regime.
        confirmed_regime_retry = bool(
            regime_gate
            and previous_reason in {
                "regime_transition_unconfirmed",
                "regime_unknown",
                "regime_low_activity",
            }
            and new_confirmation
            and self._is_selected_option_symbol(symbol_norm)
        )
        if not (pairing_recovered or confirmed_regime_retry):
            if not bars_changed or reason not in {
                "underlying_direction_conflict",
                "underlying_direction_unresolved",
                "direction_context_missing_live",
                "direction_context_conflict_live",
                "direction_context_unresolved_live",
                "direction_context_not_ready",
            }:
                return details
        try:
            decision_created_ts = float(getattr(decision, "created_ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            return details
        last_eval_wall_ts = float(
            (getattr(self, "_last_strategy_eval_wall_ts_by_symbol", {}) or {}).get(
                symbol_norm, 0.0
            )
            or 0.0
        )
        if decision_created_ts < last_eval_wall_ts:
            return details
        details["direction_context_retry_due"] = True
        details["previous_context_block_reason"] = (
            previous_reason if pairing_recovered or confirmed_regime_retry else reason
        )
        return details

    def _compute_eval_option_whitelist(
        self,
        option_symbols: set[str] | None,
        atm_strike: int | None,
        selected_ce: str | None,
        selected_pe: str | None,
    ) -> set[str]:
        """Args: basket options, atm, selected pair. Returns: symbols allowed full
        strategy evaluation, capped at MAX_LIVE_OPTION_SYMBOLS (default 8) and
        ranked by strike distance from ATM. Selected CE/PE always included.
        Raises: none.
        """
        cap = parse_int_env(os.getenv("MAX_LIVE_OPTION_SYMBOLS"), 8)
        symbols = {normalize_symbol(str(s)) for s in (option_symbols or set()) if s}
        for sel in (selected_ce, selected_pe):
            if sel:
                symbols.add(normalize_symbol(str(sel)))
        if cap <= 0 or len(symbols) <= cap:
            return symbols
        selected = {normalize_symbol(str(s)) for s in (selected_ce, selected_pe) if s}

        def _distance(sym: str) -> float:
            strike = self._extract_strike_from_symbol(sym)
            if strike is None or atm_strike is None:
                return float("inf")
            return abs(float(strike) - float(atm_strike))

        ranked = sorted(symbols - selected, key=_distance)
        whitelist = set(selected)
        for sym in ranked:
            if len(whitelist) >= cap:
                break
            whitelist.add(sym)
        return whitelist

    def _dynamic_add_blocked_market_closed(self) -> bool:
        """Args: none. Returns: True when market is closed, no positions are
        open, and DIAGNOSTIC_FULL_UNIVERSE is not set — i.e. there is no
        reason to grow the option universe. Raises: none.
        """
        if str(
            os.getenv("DIAGNOSTIC_FULL_UNIVERSE", "false") or "false"
        ).strip().lower() in {"1", "true", "yes", "on"}:
            return False
        try:
            if get_market_state() == MarketState.OPEN:
                return False
        except Exception:
            return False
        try:
            manager = getattr(self, "_position_manager", None)
            if manager is not None and manager.get_open_positions():
                return False
        except Exception:
            return False
        return True

    def _midday_idle_skip_active(self) -> bool:
        """Args: none. Returns: True when midday pause is on and no positions are open. Raises: none."""
        try:
            blocked, _ = midday_pause_block()
        except Exception:
            return False
        if not blocked:
            return False
        try:
            manager = getattr(self, "_position_manager", None)
            if manager is not None and manager.get_open_positions():
                return False
        except Exception:
            return False
        return True

    def _bump_cpu_metric(self, key: str) -> None:
        """Args: metric key. Returns: None; emits CPU_OPTIMIZATION_SUMMARY every 60s. Raises: none."""
        metrics = getattr(self, "_cpu_opt_metrics", None)
        if metrics is None:
            metrics = {}
            self._cpu_opt_metrics = metrics
        metrics[key] = int(metrics.get(key, 0)) + 1
        if self._should_log_throttled("cpu_optimization_summary", 60.0):
            whitelist = getattr(self, "_eval_option_whitelist", None) or set()
            if whitelist:
                option_count = len(whitelist)
                count_source = "eval_option_whitelist"
            else:
                active = getattr(self, "_active_symbols", None) or set()
                option_count = sum(
                    1
                    for symbol in active
                    if normalize_symbol(str(symbol or "")).upper().startswith("NFO:NIFTY")
                    and normalize_symbol(str(symbol or "")).upper().endswith(("CE", "PE"))
                )
                count_source = "dynamic_active_symbols"
            self._logger.info(
                "CPU_OPTIMIZATION_SUMMARY evaluated_symbols_count=%s skipped_by_midday_pause=%s skipped_by_eval_throttle=%s skipped_by_option_cap=%s active_option_symbols_count=%s",
                metrics.get("evaluated_symbols", 0),
                metrics.get("skipped_by_midday_pause", 0),
                metrics.get("skipped_by_eval_throttle", 0),
                metrics.get("skipped_by_option_cap", 0),
                option_count,
                extra={
                    "event": "CPU_OPTIMIZATION_SUMMARY",
                    **{k: int(v) for k, v in metrics.items()},
                    "active_option_symbols_count": option_count,
                    "active_option_count_source": count_source,
                },
            )
            metrics.clear()

    def _mark_symbol_eval_allowed(
        self,
        symbol: str,
        *,
        bar_key: Any | None = None,
        tick: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a permitted strategy evaluation for future same-bar throttling."""
        symbol_norm = normalize_symbol(symbol)
        if not hasattr(self, "_last_periodic_eval_at_by_symbol"):
            self._last_periodic_eval_at_by_symbol = {}
        if not hasattr(self, "_last_eval_bar_key_by_symbol"):
            self._last_eval_bar_key_by_symbol = {}
        if not hasattr(self, "_last_eval_direction_generation_by_symbol"):
            self._last_eval_direction_generation_by_symbol = {}
        if not hasattr(self, "_last_strategy_eval_wall_ts_by_symbol"):
            self._last_strategy_eval_wall_ts_by_symbol = {}
        self._last_periodic_eval_at_by_symbol[symbol_norm] = time.monotonic()
        self._last_strategy_eval_wall_ts_by_symbol[symbol_norm] = time.time()
        self._last_eval_direction_generation_by_symbol[symbol_norm] = (
            self._current_direction_context_generation()
        )
        self._last_eval_bar_key_by_symbol[symbol_norm] = (
            bar_key
            if bar_key is not None
            else self._current_eval_bar_key(symbol_norm, tick)
        )

    def _log_eval_pregate_skip(
        self, symbol: str, reason: str, details: Mapping[str, Any]
    ) -> None:
        """Emit throttled structured same-bar pregate skip diagnostics."""
        if not hasattr(self, "_last_pregate_log_at_by_symbol_reason"):
            self._last_pregate_log_at_by_symbol_reason = {}
        key = (normalize_symbol(symbol), reason)
        now_mono = time.monotonic()
        interval = float(
            os.getenv("RUNNER_EVAL_PREGATE_SKIP_LOG_SECONDS", "30") or "30"
        )
        last = float(self._last_pregate_log_at_by_symbol_reason.get(key, 0.0) or 0.0)
        if last and now_mono - last < interval:
            return
        self._last_pregate_log_at_by_symbol_reason[key] = now_mono
        payload = {
            "event": "RUNNER_EVAL_PREGATE_SKIPPED",
            "symbol": normalize_symbol(symbol),
            "reason": reason,
            **dict(details),
        }
        logger = self._logger.debug if reason == "same_bar_periodic_eval_throttled" else self._logger.info
        logger(
            "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=%s bar_key=%s same_bar_elapsed_s=%s same_bar_interval_s=%s quote_update_version=%s",
            payload["symbol"],
            reason,
            payload.get("bar_key"),
            payload.get("same_bar_elapsed_s"),
            payload.get("same_bar_interval_s"),
            payload.get("quote_update_version"),
            extra=payload,
        )

    def _get_cached_quote_for_live_entry(self, symbol: str) -> dict[str, Any]:
        symbol_norm = normalize_symbol(symbol)
        hub = getattr(self, "_data_hub", None)
        get_quote = getattr(hub, "get_quote", None)
        if callable(get_quote):
            try:
                quote = get_quote(symbol_norm, allow_pull=False)
                if quote:
                    return dict(quote)
            except TypeError:
                pass
            except Exception:
                return {}
        tick = getattr(self, "_last_tick", {}).get(symbol_norm) or getattr(
            self, "_last_tick", {}
        ).get(symbol)
        if isinstance(tick, dict):
            return dict(tick)
        mdm = getattr(self, "_market_data", None)
        for method_name in ("get_cached_quote", "get_latest_tick", "get_last_tick"):
            fn = getattr(mdm, method_name, None)
            if callable(fn):
                try:
                    quote = fn(symbol_norm)
                    if quote:
                        return dict(quote)
                except Exception:
                    return {}
        return {}

    def _is_option_symbol_tick_fresh(
        self, symbol: str, *, max_age_s: float | None = None
    ) -> bool:
        """Freshness guard for selected option soft-pass and live execution readiness."""
        if not self._is_tradable_symbol(symbol):
            return False
        limit = float(
            max_age_s or os.getenv("OPTION_TICK_FRESH_MAX_AGE_S", "60") or 60.0
        )
        quote = self._get_cached_quote_for_live_entry(symbol)
        if isinstance(quote, Mapping):
            age_ms = resolve_tick_age_ms(quote)
            if age_ms is not None:
                return age_ms <= limit * 1000.0
        for source in (self._market_data, self._data_hub):
            if source is None:
                continue
            fn = getattr(source, "time_since_last_tick", None)
            if callable(fn):
                try:
                    age = fn(symbol)
                except Exception:
                    continue
                if age is not None:
                    return float(age) <= limit
        return False

    def _is_context_symbol(self, symbol: str) -> bool:
        """Return True when symbol is a context-only spot/futures instrument. Args: symbol. Returns: bool. Raises: none."""
        value = str(symbol or "").upper()
        return value == "NSE:NIFTY" or (
            value.startswith("NFO:NIFTY") and value.endswith("FUT")
        )

    def _is_context_symbol_suspended(self, symbol: str) -> bool:
        until = self._suspended_context_symbol_until.get(symbol)
        if until is None:
            return False
        if time.monotonic() >= until:
            self._suspended_context_symbol_until.pop(symbol, None)
            self._suspended_context_symbols.discard(symbol)
            self._logger.info(
                "CONTEXT_FUTURES_SYMBOL_SUSPENSION_EXPIRED symbol=%s",
                symbol,
                extra={
                    "event": "CONTEXT_FUTURES_SYMBOL_SUSPENSION_EXPIRED",
                    "symbol": symbol,
                },
            )
            return False
        return True

    def _contract_side_from_symbol(self, symbol: str) -> str | None:
        upper = str(symbol or "").upper()
        if upper.endswith("CE"):
            return "CE"
        if upper.endswith("PE"):
            return "PE"
        return None

    def _order_manager_kill_switch_status_for_entry(
        self,
    ) -> tuple[bool, dict[str, Any]]:
        om = getattr(self, "_order_manager", None)
        if om is None:
            return False, {}
        try:
            checker = getattr(om, "is_kill_switch_active", None)
            active = bool(checker()) if callable(checker) else False
            status_fn = getattr(om, "get_kill_switch_status", None)
            status = dict(status_fn() or {}) if callable(status_fn) else {}
            status["active"] = active
            return active, status
        except Exception as exc:
            return True, {
                "active": True,
                "kill_reason": "kill_switch_status_check_failed",
                "last_exception_type": type(exc).__name__,
                "last_exception_message": str(exc),
            }

    def _resolve_order_manager_health_for_entry(
        self,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Resolve broker/order-manager health for live entry without blocking on unknown health APIs."""
        om = getattr(self, "_order_manager", None)
        details: dict[str, Any] = {
            "order_manager_present": om is not None,
            "order_manager_live_mode": None,
            "order_manager_live_mode_unknown": False,
            "order_manager_kill_switch_active": False,
            "broker_health_available": False,
            "broker_health_effect": None,
            "broker_health_block_reason": None,
            "broker_ready": False,
            "broker_ready_assumed": False,
            "last_broker_error": None,
            "last_order_error": None,
        }
        if om is None:
            details["broker_health_block_reason"] = "order_manager_missing"
            return False, "order_manager_missing", details

        live_mode: bool | None = None
        live_fn = getattr(om, "is_live_mode", None)
        live_mode_check_failed = False
        if callable(live_fn):
            try:
                live_mode = bool(live_fn())
            except Exception as exc:
                live_mode_check_failed = True
                details["order_manager_live_mode_unknown"] = True
                details["order_manager_live_mode_error_type"] = type(exc).__name__
                details["order_manager_live_mode_error"] = str(exc)
        elif isinstance(live_fn, bool):
            live_mode = bool(live_fn)
        else:
            details["order_manager_live_mode_unknown"] = True
        details["order_manager_live_mode"] = live_mode
        if (
            live_mode_check_failed
            and str(os.getenv("EXECUTION_MODE", "")).strip().upper() == "LIVE"
        ):
            details["broker_health_block_reason"] = "order_manager_not_live"
            return False, "order_manager_not_live", details
        if live_mode is False:
            details["broker_health_block_reason"] = "order_manager_not_live"
            return False, "order_manager_not_live", details

        ks_active, ks_status = self._order_manager_kill_switch_status_for_entry()
        details["order_manager_kill_switch_active"] = bool(ks_active)
        details["kill_switch_status"] = ks_status
        if ks_active:
            details["broker_health_block_reason"] = "order_manager_kill_switch_active"
            return False, "order_manager_kill_switch_active", details

        health_fn = getattr(om, "get_broker_health_snapshot", None)
        health_source = "get_broker_health_snapshot"
        if not callable(health_fn):
            health_fn = getattr(om, "get_health", None)
            health_source = "get_health"
        if not callable(health_fn):
            health_attr = getattr(om, "health", None)
            if callable(health_attr):
                health_fn = health_attr
                health_source = "health"
            elif isinstance(health_attr, Mapping):

                def _mapping_health() -> Mapping[str, Any]:
                    return health_attr

                health_fn = _mapping_health
                health_source = "health"
        if not callable(health_fn):
            details["broker_health_block_reason"] = "broker_health_unavailable"
            return False, "broker_health_unknown", details

        try:
            raw_health = health_fn()
        except Exception as exc:
            details["broker_health_source"] = health_source
            details["broker_health_error_type"] = type(exc).__name__
            details["broker_health_error"] = str(exc)
            details["broker_health_block_reason"] = "broker_health_check_failed"
            return False, "broker_health_unknown", details
        if not isinstance(raw_health, Mapping):
            details["broker_health_source"] = health_source
            details["broker_health_block_reason"] = "broker_health_invalid"
            return False, "broker_health_unknown", details

        health = dict(raw_health)
        details["broker_health_source"] = health_source
        details["broker_health_available"] = True
        effect = health.get("trading_allowed_effect") or health.get("effect")
        details["broker_health_effect"] = effect
        details["broker_health_ready"] = health.get("ready")
        details["broker_order_api_ready"] = health.get(
            "order_api_ready", health.get("order_api_available")
        )
        details["broker_connected"] = health.get("broker_connected")
        details["last_broker_error"] = health.get("last_broker_error") or health.get(
            "last_margin_error"
        )
        details["last_order_error"] = health.get("last_order_error") or health.get(
            "last_order_api_error"
        )
        details["last_order_error_type"] = health.get(
            "last_order_error_type"
        ) or health.get("last_order_api_error_type")
        if effect == "live_orders_blocked":
            block_class = health.get("block_class") or "broker_health_unknown"
            details["broker_health_block_reason"] = (
                "trading_allowed_effect_live_orders_blocked"
            )
            details["broker_health_block_class"] = block_class
            details["balance_stale"] = health.get("balance_stale")
            details["last_margin_success_age_s"] = health.get(
                "last_margin_success_age_s"
            )
            details["margin_api_available"] = health.get("margin_api_available")
            details["order_api_available"] = health.get("order_api_available")
            details["available_balance"] = health.get("available_balance")
            self._logger.warning(
                "BROKER_HEALTH_LIVE_ORDERS_BLOCKED class=%s broker_connected=%s margin_api_available=%s "
                "order_api_available=%s balance_stale=%s margin_age_s=%s last_broker_error=%s last_order_error=%s",
                block_class,
                details.get("broker_connected"),
                health.get("margin_api_available"),
                health.get("order_api_available"),
                health.get("balance_stale"),
                health.get("last_margin_success_age_s"),
                details.get("last_broker_error"),
                details.get("last_order_error"),
                extra={
                    "event": "BROKER_HEALTH_LIVE_ORDERS_BLOCKED",
                    "block_class": block_class,
                    "health": health,
                },
            )
            return False, "broker_health_live_orders_blocked", details
        for key, reason in (
            ("ready", "broker_ready_false"),
            ("order_api_ready", "order_api_ready_false"),
            ("order_api_available", "order_api_available_false"),
            ("broker_connected", "broker_connected_false"),
        ):
            if key in health and health.get(key) is False:
                details["broker_health_block_reason"] = reason
                return False, "broker_health_live_orders_blocked", details
        affirmative_health = any(
            health.get(key) is True
            for key in (
                "ready",
                "order_api_ready",
                "order_api_available",
                "broker_connected",
            )
        )
        if not affirmative_health:
            details["broker_health_block_reason"] = "broker_health_not_affirmative"
            return False, "broker_health_unknown", details
        details["broker_ready"] = True
        details["broker_ready_assumed"] = False
        return True, "broker_health_ready", details

    def _strategy_decision_is_current(
        self,
        decision: Any,
        *,
        symbol: str,
        trace_id: str | None,
        max_age_s: float = 3.0,
    ) -> bool:
        if decision is None:
            return False
        if str(getattr(decision, "symbol", "")).upper() != str(symbol).upper():
            return False
        decision_trace = getattr(decision, "trace_id", None)
        if trace_id and decision_trace and str(decision_trace) != str(trace_id):
            return False
        created_ts = getattr(decision, "created_ts", None)
        if created_ts is not None:
            try:
                if time.time() - float(created_ts) > max_age_s:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _update_symbol_execution_phase(
        self, symbol: str, new_phase: str, reason: str
    ) -> None:
        old_phase = self._symbol_execution_phase.get(symbol)
        if old_phase == new_phase:
            return
        self._symbol_execution_phase[symbol] = new_phase
        self._logger.info(
            "SYMBOL_EXECUTION_PHASE_UPDATE symbol=%s old_phase=%s new_phase=%s reason=%s",
            symbol,
            old_phase,
            new_phase,
            reason,
            extra={
                "event": "SYMBOL_EXECUTION_PHASE_UPDATE",
                "symbol": symbol,
                "old_phase": old_phase,
                "new_phase": new_phase,
                "reason": reason,
                "data_phase_global": self._data_phase.get(symbol),
                "live_orders_armed": bool(self._runtime_live_orders_armed),
            },
        )

    def _live_entry_candidate_eligibility(
        self,
        symbol: str,
        *,
        direction_bias: str | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Return executable-candidate eligibility for selected or near-ATM active-basket options."""
        symbol_norm = normalize_symbol(symbol)
        selected_ce = normalize_symbol(
            str(getattr(self, "_active_selected_ce", "") or "")
        )
        selected_pe = normalize_symbol(
            str(getattr(self, "_active_selected_pe", "") or "")
        )
        selected_set = {item for item in (selected_ce, selected_pe) if item}
        is_selected_option = symbol_norm in selected_set
        active_option_symbols = {
            normalize_symbol(str(item))
            for item in (getattr(self, "_active_option_symbols", set()) or set())
            if item
        }
        all_symbols = {
            normalize_symbol(str(item))
            for item in (getattr(self, "_active_basket_all_symbols", set()) or set())
            if item
        }
        token_symbols = set(getattr(self, "_active_basket_token_by_symbol", {}) or {})
        in_active_basket = (
            symbol_norm in active_option_symbols
            or symbol_norm in all_symbols
            or symbol_norm in token_symbols
        )
        candidate_strike = self._extract_strike_from_symbol(symbol_norm)
        active_atm = getattr(self, "_active_atm_strike", None)
        try:
            atm_strike = (
                int(float(active_atm)) if active_atm not in (None, "") else None
            )
        except (TypeError, ValueError):
            atm_strike = None
        max_allowed_distance = safe_positive_float_env(
            "LIVE_ENTRY_MAX_NEAR_ATM_DISTANCE",
            safe_positive_float_env(
                "STRATEGY_NEAR_ATM_THRESHOLD_POINTS", 100.0, minimum=0.0
            ),
            minimum=0.0,
        )
        strike_distance = None
        if candidate_strike is not None and atm_strike is not None:
            strike_distance = abs(float(candidate_strike) - float(atm_strike))
        near_atm = (
            strike_distance is not None and strike_distance <= max_allowed_distance
        )
        contract_side = self._contract_side_from_symbol(symbol_norm)
        bias = str(direction_bias or "").upper()
        details: dict[str, Any] = {
            "candidate_symbol": symbol_norm,
            "candidate_strike": candidate_strike,
            "atm_strike": atm_strike,
            "active_atm_strike": atm_strike,
            "strike_distance": strike_distance,
            "distance_from_atm": strike_distance,
            "max_allowed_distance": max_allowed_distance,
            "allowed_distance": max_allowed_distance,
            "in_active_basket": in_active_basket,
            "is_selected_option": is_selected_option,
            "selected_option": is_selected_option,
            "selected_ce": selected_ce,
            "selected_pe": selected_pe,
            "eligibility_source": None,
            "near_atm": near_atm,
            "contract_side": contract_side,
            "direction_bias": bias,
            "strike_step": 50,
        }
        if (
            bias in {"CE", "PE"}
            and contract_side in {"CE", "PE"}
            and bias != contract_side
        ):
            return False, "context_direction_conflict", details
        if is_selected_option:
            details["eligibility_source"] = "selected_option"
            return True, "candidate_selected_option", details
        if _env_flag("LIVE_ENTRY_SELECTED_ONLY", False):
            details["eligibility_source"] = "selected_only_policy"
            return False, "non_executable_candidate", details
        if not in_active_basket:
            details["eligibility_source"] = "active_basket_missing"
            return False, "candidate_not_in_active_basket", details
        if candidate_strike is None or atm_strike is None:
            details["eligibility_source"] = "distance_unknown"
            return False, "candidate_distance_unknown", details
        if near_atm:
            details["eligibility_source"] = "active_basket_near_atm"
            return True, "candidate_active_basket_near_atm", details
        details["eligibility_source"] = "outside_near_atm_window"
        return False, "candidate_not_selected_or_near_atm", details

    def _symbol_live_entry_ready(
        self, symbol: str, *, signal: Signal | None = None, trace_id: str | None = None
    ) -> tuple[bool, str, dict[str, Any]]:
        def _resolve_live_entry_atm_reference(context: Mapping[str, Any]) -> int | None:
            active = getattr(self, "_active_atm_strike", None)
            if active:
                try:
                    return int(active)
                except (TypeError, ValueError):
                    pass
            for key in (
                "atm_strike",
                "active_atm_strike",
                "spot_price",
                "underlying_ltp",
                "futures_ltp",
                "last_price",
            ):
                value = context.get(key)
                try:
                    px = float(value)
                except (TypeError, ValueError):
                    continue
                if px > 0:
                    return int(round(px / 50.0) * 50)
            return None

        def _refresh_selected_candidates_for_symbol(
            symbol_norm: str,
            *,
            atm_reference: int | None,
        ) -> bool:
            side = self._contract_side_from_symbol(symbol_norm)
            if side not in {"CE", "PE"}:
                return False
            if atm_reference is None or int(atm_reference) <= 0:
                return False
            snapshots, pending, _source = self._build_candidate_snapshots_sync_safe(
                symbol=symbol_norm,
                underlying="NIFTY",
                direction_bias=cast(Literal["CE", "PE"], side),
                atm_strike=int(atm_reference),
                existing_snapshots=[],
                window_each_side=2,
            )
            if pending or not snapshots:
                return False
            selected_ce = next(
                (
                    normalize_symbol(str(s.get("symbol") or ""))
                    for s in snapshots
                    if str(s.get("symbol") or "").upper().endswith("CE")
                ),
                None,
            )
            selected_pe = next(
                (
                    normalize_symbol(str(s.get("symbol") or ""))
                    for s in snapshots
                    if str(s.get("symbol") or "").upper().endswith("PE")
                ),
                None,
            )
            option_symbols = [
                normalize_symbol(str(s.get("symbol") or ""))
                for s in snapshots
                if s.get("symbol")
            ]
            token_updates: dict[str, int] = {}
            for snap in snapshots:
                snap_symbol = normalize_symbol(str(snap.get("symbol") or ""))
                raw_token = snap.get("instrument_token") or snap.get("token")
                if not snap_symbol or raw_token in (None, ""):
                    continue
                try:
                    token_updates[snap_symbol] = int(raw_token)
                except (TypeError, ValueError):
                    continue
            self.set_active_option_context(
                selected_ce=selected_ce,
                selected_pe=selected_pe,
                atm_strike=int(atm_reference),
                option_symbols=option_symbols,
            )
            if token_updates:
                existing_tokens = (
                    getattr(self, "_active_basket_token_by_symbol", {}) or {}
                )
                if isinstance(existing_tokens, Mapping):
                    merged_tokens = {
                        normalize_symbol(str(k)): int(v)
                        for k, v in dict(existing_tokens).items()
                        if k and v not in (None, "")
                    }
                    merged_tokens.update(token_updates)
                    self._active_basket_token_by_symbol = merged_tokens
            return bool(option_symbols)

        symbol_norm = normalize_symbol(symbol)
        runtime_indicators = getattr(self, "_runtime_indicators", {}) or {}
        ctx = (
            runtime_indicators.get(symbol, {})
            or runtime_indicators.get(symbol_norm, {})
            or {}
        )
        mode_snapshot = self._resolve_execution_mode_snapshot()
        ks_active, ks_status = self._order_manager_kill_switch_status_for_entry()
        quote = self._get_cached_quote_for_live_entry(symbol_norm)
        bid: float | None = None
        ask: float | None = None
        spread_pct: float | None = None
        bid_ask_source: str | None = None
        tradable_quote = False
        depth_available = False
        if quote:
            bid, ask, spread_pct, bid_ask_source = _resolve_quote_bid_ask_spread(quote)
            tradable_quote = bool(
                bid is not None and ask is not None and bid > 0 and ask > bid
            ) or bool(quote.get("tradable_quote"))
            depth_available = bool(quote.get("depth_available") or quote.get("depth"))
        risk_kill_switch = self._risk_kill_switch_triggered()
        broker_health_allowed = True
        broker_health_reason = "broker_health_not_checked"
        broker_health_details: dict[str, Any] = {
            "order_manager_present": getattr(self, "_order_manager", None) is not None,
            "order_manager_live_mode": mode_snapshot.order_manager_live,
            "order_manager_live_mode_unknown": mode_snapshot.order_manager_live is None,
            "order_manager_kill_switch_active": False,
            "broker_health_available": False,
            "broker_health_effect": None,
            "broker_ready": True,
            "broker_ready_assumed": True,
            "last_broker_error": None,
            "last_order_error": None,
            "broker_health_block_reason": None,
        }
        selected_ce_norm = normalize_symbol(str(self._active_selected_ce or ""))
        selected_pe_norm = normalize_symbol(str(self._active_selected_pe or ""))
        is_selected_symbol = symbol_norm in {selected_ce_norm, selected_pe_norm}
        candidate_bid_ask_ready = bool(tradable_quote)
        signal_metadata = (
            dict(getattr(signal, "metadata", {}) or {}) if signal is not None else {}
        )
        details: dict[str, Any] = {
            "symbol": symbol,
            "trace_id": trace_id,
            "execution_mode": mode_snapshot.execution_mode,
            "live_orders_armed": bool(self._runtime_live_orders_armed),
            "enable_live_trading": bool(mode_snapshot.env_live_enabled),
            "paper_mode": bool(mode_snapshot.paper_enabled),
            "shadow_mode": bool(mode_snapshot.shadow_mode_enabled),
            "broker_ready": bool(
                broker_health_details.get("broker_ready", True) and not ks_active
            ),
            "broker_health_available": bool(
                broker_health_details.get("broker_health_available", False)
            ),
            "broker_ready_assumed": bool(
                broker_health_details.get("broker_ready_assumed", True)
            ),
            "risk_ready": bool(not risk_kill_switch),
            "data_hard_ready": bool(self._runtime_data_hard_ready),
            "kill_switch": bool(ks_active or risk_kill_switch),
            "kill_switch_active": ks_active,
            "kill_switch_status": ks_status,
            "daily_loss_lock": bool(risk_kill_switch),
            "selected_symbol": symbol_norm if is_selected_symbol else None,
            "is_selected_symbol": is_selected_symbol,
            "candidate_bid_ask_ready": candidate_bid_ask_ready,
            "selected_option_bid_ask_ready": bool(
                is_selected_symbol and tradable_quote
            ),
            "combined_signal_present": signal is not None,
            "approval_path": signal_metadata.get("approval_path"),
            "final_ready": False,
            "runtime_readiness_reason": self._runtime_readiness_reason,
            "runtime_data_hard_ready": bool(self._runtime_data_hard_ready),
            "runtime_evaluation_ready": bool(self._runtime_evaluation_ready),
            "order_manager_live": mode_snapshot.order_manager_live,
            "order_manager_present": broker_health_details.get("order_manager_present"),
            "order_manager_live_mode": broker_health_details.get(
                "order_manager_live_mode"
            ),
            "order_manager_live_mode_unknown": broker_health_details.get(
                "order_manager_live_mode_unknown"
            ),
            "order_manager_kill_switch_active": broker_health_details.get(
                "order_manager_kill_switch_active"
            ),
            "is_live_mode": mode_snapshot.is_live_mode,
            "broker_health_effect": broker_health_details.get("broker_health_effect"),
            "broker_health_block_reason": broker_health_details.get(
                "broker_health_block_reason"
            ),
            "last_broker_error": broker_health_details.get("last_broker_error"),
            "last_order_error": broker_health_details.get("last_order_error"),
            "candidate_quote_ready": bool(tradable_quote),
            "candidate_history_ready": False,
            "candidate_token_valid": False,
            "candidate_orderable": False,
            "candidate_lot_size": 0,
            "tradable_quote": tradable_quote,
            "depth_available": depth_available,
            "spread_pct": spread_pct,
            "bid": bid,
            "ask": ask,
            "bid_ask_source": bid_ask_source,
        }

        def _finish(final_ready: bool, reason: str) -> tuple[bool, str, dict[str, Any]]:
            details["final_ready"] = bool(final_ready)
            self._logger.info(
                "SYMBOL_LIVE_ENTRY_READY_CHECK symbol=%s final_ready=%s reason=%s trace_id=%s",
                symbol,
                bool(final_ready),
                reason,
                trace_id,
                extra={
                    "event": "SYMBOL_LIVE_ENTRY_READY_CHECK",
                    "symbol": symbol,
                    "final_ready": bool(final_ready),
                    "reason": reason,
                    "trace_id": trace_id,
                    **details,
                },
            )
            return final_ready, reason, details

        if not bool(self._runtime_live_orders_armed):
            hard_runtime_reason = str(self._runtime_readiness_reason or "")
            runtime_hard_blockers = (
                "market_closed",
                "broker_not_ready",
                "runner_not_running",
                "eval_not_ready",
                "not_live_mode",
            )
            if (not mode_snapshot.is_live_mode) or any(
                item in hard_runtime_reason for item in runtime_hard_blockers
            ):
                return _finish(False, "execution_not_armed")
            details["global_live_orders_armed"] = False
            details["candidate_specific_readiness_override"] = True
        if not self._is_tradable_symbol(symbol):
            return _finish(False, "non_tradable_symbol")
        if ks_active:
            return _finish(False, "order_manager_kill_switch_active")
        contract_side = self._contract_side_from_symbol(symbol)
        direction_bias = str(
            ctx.get("underlying_direction_bias") or ctx.get("direction_bias") or ""
        ).upper()
        details["contract_side"] = contract_side
        details["direction_bias"] = direction_bias
        details["underlying_direction_bias"] = ctx.get("underlying_direction_bias")
        if (
            direction_bias in {"CE", "PE"}
            and contract_side in {"CE", "PE"}
            and direction_bias != contract_side
        ):
            # A stale directional bias must not hard-block an entry when the
            # OrderFlow signal already cleared its own (microstructure-aware) gate.
            # OrderFlow sets trigger_conditions_met=True only after confirming the
            # candidate side via live tick + depth, so trust that here.
            meta = (getattr(signal, "metadata", {}) or {}) if signal is not None else {}
            orderflow_confirmed = bool(
                meta.get("trigger_conditions_met")
                or meta.get("bias_invalidated_by_microstructure")
            )
            frozen_bias = str(
                meta.get("frozen_direction_bias")
                or meta.get("frozen_underlying_direction_bias")
                or ""
            ).upper()
            signal_age_s = _extract_float(
                meta, "signal_age_seconds", "frozen_context_age_seconds"
            )
            max_signal_age_s = safe_positive_float_env(
                "SIGNAL_MAX_EXECUTION_AGE_SECONDS", 5.0, minimum=0.1
            )
            frozen_context_fresh = bool(
                frozen_bias == contract_side
                and (signal_age_s is None or 0 <= signal_age_s <= max_signal_age_s)
            )
            if frozen_context_fresh:
                details["frozen_direction_bias"] = frozen_bias
                details["context_direction_conflict_overridden"] = True
                self._logger.warning(
                    "FROZEN_DIRECTION_CONTEXT_USED current_bias=%s frozen_bias=%s symbol=%s",
                    direction_bias,
                    frozen_bias,
                    symbol_norm,
                    extra={
                        "event": "FROZEN_DIRECTION_CONTEXT_USED",
                        "symbol": symbol_norm,
                        "current_bias": direction_bias,
                        "frozen_bias": frozen_bias,
                    },
                )
                direction_bias = frozen_bias
            elif orderflow_confirmed and not frozen_bias and (
                str(meta.get("option_side") or meta.get("direction_bias") or "").upper()
                == contract_side
                and (signal_age_s is None or 0 <= signal_age_s <= max_signal_age_s)
            ):
                direction_bias = contract_side
                details["context_direction_conflict_overridden"] = True
            else:
                return _finish(False, "context_direction_conflict")
        required_bars = max(
            self._required_bars_for_symbol(symbol),
            safe_positive_int_env("OPTION_EXECUTION_MIN_BARS", 5, minimum=1),
        )
        history_count = len(self._indicator_engine.get_history(symbol) or [])
        details["history_count"] = history_count
        details["required_bars"] = required_bars
        details["candidate_history_ready"] = history_count >= required_bars
        if history_count < required_bars:
            return _finish(False, "insufficient_indicator_bar_count")
        quote_fresh = self._is_option_symbol_tick_fresh(symbol, max_age_s=60.0)
        details["quote_fresh"] = quote_fresh
        if not quote_fresh:
            return _finish(False, "option_tick_stale")
        max_context_age = safe_positive_float_env(
            "MAX_CONTEXT_AGE_SECONDS", 5.0, minimum=0.1
        )
        ctx_age = _extract_float(ctx, "context_age_seconds")
        details["context_age_seconds"] = ctx_age
        if ctx_age is not None and ctx_age > max_context_age:
            return _finish(False, "context_stale")
        eligible, eligibility_reason, eligibility_details = (
            self._live_entry_candidate_eligibility(
                symbol_norm,
                direction_bias=direction_bias,
            )
        )
        details.update(eligibility_details)
        if not eligible and eligibility_reason in {
            "candidate_not_selected_or_near_atm",
            "candidate_distance_unknown",
            "candidate_not_in_active_basket",
        }:
            metadata = (
                (getattr(signal, "metadata", {}) or {}) if signal is not None else {}
            )
            trigger_evidence = bool(
                metadata.get("trigger_conditions_met")
                or metadata.get("trigger_eligible")
            )
            if (
                trigger_evidence
                and quote_fresh
                and (ctx_age is None or ctx_age <= max_context_age)
            ):
                atm_reference = _resolve_live_entry_atm_reference(ctx)
                refreshed = _refresh_selected_candidates_for_symbol(
                    symbol_norm,
                    atm_reference=atm_reference,
                )
                details["candidate_refresh_attempted"] = True
                details["candidate_refresh_succeeded"] = refreshed
                if refreshed:
                    eligible, eligibility_reason, eligibility_details = (
                        self._live_entry_candidate_eligibility(
                            symbol_norm,
                            direction_bias=direction_bias,
                        )
                    )
                    details.update(eligibility_details)
        if not eligible:
            if eligibility_reason == "candidate_not_selected_or_near_atm":
                self._logger.info(
                    "LIVE_ENTRY_CANDIDATE_REJECTED reason=%s candidate_strike=%s atm_strike=%s strike_distance=%s max_allowed_distance=%s in_active_basket=%s is_selected_option=%s",
                    eligibility_reason,
                    details.get("candidate_strike"),
                    details.get("atm_strike"),
                    details.get("strike_distance"),
                    details.get("max_allowed_distance"),
                    details.get("in_active_basket"),
                    details.get("is_selected_option"),
                    extra={
                        "event": "LIVE_ENTRY_CANDIDATE_REJECTED",
                        "reason": eligibility_reason,
                        **details,
                    },
                )
            else:
                self._logger.info(
                    "CANDIDATE_GATE_CHECK symbol=%s final_ready=%s block_reason=%s",
                    symbol,
                    False,
                    eligibility_reason,
                    extra={
                        "event": "CANDIDATE_GATE_CHECK",
                        "final_ready": False,
                        "block_reason": eligibility_reason,
                        **details,
                    },
                )
            return _finish(False, eligibility_reason)

        token_map_raw = getattr(self, "_active_basket_token_by_symbol", {}) or {}
        token_map = (
            {normalize_symbol(str(k)): v for k, v in dict(token_map_raw).items()}
            if isinstance(token_map_raw, Mapping)
            else {}
        )
        candidate_token = token_map.get(symbol_norm) or token_map.get(
            symbol_norm.split(":", 1)[-1]
        )
        try:
            candidate_token_valid = int(candidate_token or 0) > 0
        except (TypeError, ValueError):
            candidate_token_valid = False
        candidate_lot_size = 0
        om_for_lot = getattr(self, "_order_manager", None)
        lot_fn = getattr(om_for_lot, "resolve_lot_size", None)
        if callable(lot_fn):
            for lot_key in (symbol, symbol_norm, symbol_norm.split(":", 1)[-1]):
                try:
                    candidate_lot_size = int(lot_fn(lot_key) or 0)
                except Exception:
                    candidate_lot_size = 0
                if candidate_lot_size > 0:
                    break
        if candidate_lot_size <= 0:
            try:
                candidate_lot_size = int(signal_metadata.get("lot_size") or 0)
            except (TypeError, ValueError):
                candidate_lot_size = 0
        candidate_orderable = bool(candidate_token_valid and candidate_lot_size > 0)
        details["candidate_token"] = candidate_token
        details["candidate_token_valid"] = candidate_token_valid
        details["candidate_lot_size"] = candidate_lot_size
        details["candidate_orderable"] = candidate_orderable
        if not candidate_token_valid:
            return _finish(False, "option_token_missing")
        if not candidate_orderable:
            return _finish(False, "lot_size_unresolved")
        live_tick_check = None
        mdm = getattr(self, "_market_data", None)
        classifier = getattr(mdm, "classify_live_tick_readiness", None)
        if callable(classifier):
            max_live_tick_age_s = resolve_max_quote_age_seconds(
                "HYDRATION_LIVE_TICK_MAX_AGE_SECONDS",
                "HYDRATION_LIVE_TICK_MAX_AGE_MS",
                default_seconds=float(QUOTE_STALE_THRESHOLD_MS) / 1000.0,
            )
            live_tick_check = classifier(
                symbol_norm,
                candidate_token,
                max_age_s=max_live_tick_age_s,
            )
            details["max_live_tick_age_s"] = max_live_tick_age_s
            details["live_tick_generation_ready"] = bool(live_tick_check.get("ready"))
            details["live_tick_generation_reason"] = live_tick_check.get("reason")
            details["expected_generation"] = live_tick_check["expected_generation"]
            details["tick_generation"] = live_tick_check["tick_generation"]
            details["current_generation_tick_received"] = live_tick_check[
                "current_generation_tick_received"
            ]
            details["tick_age_s"] = live_tick_check["tick_age_s"]
            details["fresh"] = live_tick_check["fresh"]
            details["tracked"] = live_tick_check["tracked"]
            details["subscription_requested"] = live_tick_check[
                "subscription_requested"
            ]
            details["subscription_confirmed"] = live_tick_check[
                "subscription_confirmed"
            ]
            if not bool(live_tick_check.get("ready")):
                return _finish(False, str(live_tick_check.get("reason")))
        if not quote:
            details["tradable_quote"] = False
            details["depth_available"] = False
            details["spread_pct"] = None
            details["bid"] = None
            details["ask"] = None
            details["bid_ask_source"] = "missing"
            details["selected_option_bid_ask_ready"] = False
            return _finish(False, "quote_missing")
        # Use the canonical helper to resolve bid/ask/spread from ALL possible field
        # layouts (top-level bid/ask, best_bid/best_ask, depth.buy[0]/sell[0]).
        # This mirrors how OrderFlow resolves spread_pct in order_flow.py line 64.
        # Without this, quotes that carry depth but NOT a pre-computed "spread_pct"
        # key triggered "spread_unknown" even when a valid spread was derivable.
        details["tradable_quote"] = tradable_quote
        details["depth_available"] = depth_available
        details["spread_pct"] = spread_pct
        details["bid"] = bid
        details["ask"] = ask
        details["bid_ask_source"] = bid_ask_source
        details["candidate_bid_ask_ready"] = bool(tradable_quote)
        details["selected_option_bid_ask_ready"] = bool(
            is_selected_symbol and tradable_quote
        )
        if not tradable_quote:
            return _finish(False, "quote_not_tradable")
        if _env_bool("REQUIRE_FULL_DEPTH_FOR_EXECUTION", False) and not depth_available:
            return _finish(False, "quote_depth_unavailable")
        max_spread_pct = safe_positive_float_env(
            "LIVE_MAX_SPREAD_PCT", 0.75, minimum=0.01
        )
        require_spread = _env_bool("LIVE_REQUIRE_SPREAD_PCT", True)
        if require_spread and spread_pct is None:
            # bid/ask were resolved but spread couldn't be derived — report precise reason
            if bid is None or ask is None:
                return _finish(False, "bid_ask_missing")
            if bid <= 0 or ask <= 0:
                return _finish(False, "invalid_bid_ask")
            return _finish(False, "spread_unknown")
        if spread_pct is not None and spread_pct > max_spread_pct:
            return _finish(False, "spread_too_wide")
        broker_health_allowed, broker_health_reason, broker_health_details = (
            self._resolve_order_manager_health_for_entry()
        )
        details.update(broker_health_details)
        details["broker_ready"] = bool(broker_health_details.get("broker_ready", False))
        details["broker_ready_assumed"] = bool(
            broker_health_details.get("broker_ready_assumed", False)
        )
        if not broker_health_allowed:
            return _finish(False, broker_health_reason)
        details["broker_health_reason"] = broker_health_reason
        details["final_ready"] = True
        self._logger.info(
            "CANDIDATE_GATE_CHECK symbol=%s final_ready=%s block_reason=%s",
            symbol,
            True,
            "ok",
            extra={
                "event": "CANDIDATE_GATE_CHECK",
                "final_ready": True,
                "block_reason": "ok",
                **details,
            },
        )
        return _finish(True, "symbol_live_ready")

    def _classify_no_trade_decision(
        self,
        *,
        symbol: str,
        signal: Any | None,
        indicators_ctx: Mapping[str, Any],
        option_count: int,
        option_required: int,
        broker_attempted: bool = False,
        trace_id: str | None = None,
    ) -> tuple[str, str]:
        if broker_attempted:
            return "broker_placement_failed", "broker_attempted_failed"
        if option_count < option_required:
            return "data_history_cold", "insufficient_indicator_bar_count"
        if signal is None:
            latest_decision_getter = getattr(
                self._strategy_manager, "get_last_no_signal_decision", None
            )
            if callable(latest_decision_getter):
                decision = latest_decision_getter(symbol)
                if self._strategy_decision_is_current(
                    decision, symbol=symbol, trace_id=trace_id
                ):
                    return str(
                        getattr(decision, "category", "strategy_no_trigger")
                    ), str(getattr(decision, "reason", "strategy_no_trigger"))
        conflict = bool(
            indicators_ctx.get("direction_conflict")
            or indicators_ctx.get("underlying_direction_conflict")
        )
        if conflict:
            self._logger.info(
                "UNDERLYING_DIRECTION_CONFLICT symbol=%s resolved_bias=%s candidate_side=%s spot_direction_bias=%s futures_direction_bias=%s confidence=%s conflict_source=%s",
                symbol,
                indicators_ctx.get("underlying_direction_bias")
                or indicators_ctx.get("direction_bias"),
                self._contract_side_from_symbol(symbol),
                indicators_ctx.get("spot_direction_bias"),
                indicators_ctx.get("futures_direction_bias"),
                indicators_ctx.get("underlying_direction_confidence"),
                (
                    "underlying_direction_conflict"
                    if indicators_ctx.get("underlying_direction_conflict")
                    else "direction_conflict"
                ),
                extra={"event": "UNDERLYING_DIRECTION_CONFLICT", "symbol": symbol},
            )
            return "context_direction_conflict", "underlying_direction_conflict"
        direction_bias = indicators_ctx.get(
            "underlying_direction_bias"
        ) or indicators_ctx.get("direction_bias")
        if not direction_bias:
            reason_detail, direction_reason_flags = (
                self._direction_context_missing_reason(indicators_ctx)
            )
            self._logger.info(
                "CONTEXT_DIRECTION_UNAVAILABLE symbol=%s reason_detail=%s diagnostics=%s",
                symbol,
                reason_detail,
                direction_reason_flags,
                extra={
                    "event": "CONTEXT_DIRECTION_UNAVAILABLE",
                    "symbol": symbol,
                    **direction_reason_flags,
                },
            )
            return "context_direction_unavailable", "direction_context_not_ready"
        if signal is None:
            return "strategy_no_trigger", "evaluation_no_signal"
        if not self._runtime_live_orders_armed:
            return "execution_readiness_false", str(
                self._runtime_readiness_reason or "runtime_live_orders_not_armed"
            )
        return "strategy_no_trigger", "no_order_condition"

    def _direction_context_missing_reason(
        self, indicators_ctx: Mapping[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Return precise diagnostics for missing direction context without changing decisions."""

        def _safe_int(value: Any, default: int = 0) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        spot_context = indicators_ctx.get("spot_context")
        futures_context = indicators_ctx.get("futures_context")
        spot_context = spot_context if isinstance(spot_context, Mapping) else {}
        futures_context = (
            futures_context if isinstance(futures_context, Mapping) else {}
        )
        spot_snapshot = indicators_ctx.get("spot_snapshot") or spot_context
        futures_snapshot = indicators_ctx.get("futures_snapshot") or futures_context
        spot_bars_raw = indicators_ctx.get("spot_bars")
        if spot_bars_raw is None:
            spot_bars_raw = spot_context.get("history_bars")
        if spot_bars_raw is None:
            spot_bars_raw = indicators_ctx.get("context_bar_count")
        if spot_bars_raw is None:
            spot_bars_raw = indicators_ctx.get("underlying_context_bar_count")
        futures_bars_raw = indicators_ctx.get("futures_bars")
        if futures_bars_raw is None:
            futures_bars_raw = futures_context.get("history_bars")
        if futures_bars_raw is None:
            futures_bars_raw = indicators_ctx.get("futures_context_bar_count")
        # Absent diagnostic counts are unknown, not evidence of zero bars.
        spot_bars = _safe_int(spot_bars_raw) if spot_bars_raw is not None else None
        futures_bars = (
            _safe_int(futures_bars_raw) if futures_bars_raw is not None else None
        )
        spot_price = (
            indicators_ctx.get("spot_ltp")
            or indicators_ctx.get("spot_price")
            or indicators_ctx.get("range_spot_ltp")
            or spot_context.get("ltp")
        )
        futures_price = (
            indicators_ctx.get("futures_ltp")
            or indicators_ctx.get("futures_price")
            or futures_context.get("ltp")
        )
        spot_fresh = indicators_ctx.get("spot_fresh")
        if not isinstance(spot_fresh, bool):
            spot_fresh = bool(spot_snapshot or spot_price) and not bool(
                indicators_ctx.get("spot_stale")
                or indicators_ctx.get("stale_context")
                or indicators_ctx.get("context_stale")
            )
        fut_fresh = indicators_ctx.get("futures_fresh")
        if not isinstance(fut_fresh, bool):
            fut_fresh = bool(futures_snapshot or futures_price) and not bool(
                indicators_ctx.get("futures_stale") or indicators_ctx.get("fut_stale")
            )
        # An option's own vwap/slope/volume is not NIFTY spot/futures
        # evidence. Report only named underlying fields or their snapshots.
        spot_vwap = indicators_ctx.get("spot_vwap")
        if spot_vwap is None:
            spot_vwap = spot_context.get("vwap")
        futures_vwap = indicators_ctx.get("futures_vwap")
        if futures_vwap is None:
            futures_vwap = futures_context.get("vwap")
        futures_vwap_slope = indicators_ctx.get("futures_vwap_slope")
        if futures_vwap_slope is None:
            futures_vwap_slope = futures_context.get("vwap_slope")
        futures_volume_ratio = indicators_ctx.get("futures_volume_ratio")
        if futures_volume_ratio is None:
            futures_volume_ratio = futures_context.get("futures_volume_ratio")
        regime_available = bool(
            indicators_ctx.get("regime_snapshot")
            or indicators_ctx.get("regime")
            or indicators_ctx.get("market_regime")
            or spot_context.get("regime")
            or futures_context.get("regime")
        )
        required_bars = _safe_int(getattr(self, "_context_required_bars", 0))

        if not bool(spot_snapshot or spot_price):
            reason = "missing_spot_snapshot"
        elif not bool(futures_snapshot or futures_price):
            reason = "missing_futures_snapshot"
        elif (
            not spot_fresh
            or not fut_fresh
            or bool(
                indicators_ctx.get("stale_context")
                or indicators_ctx.get("context_stale")
            )
        ):
            reason = "stale_context"
        elif bool(indicators_ctx.get("insufficient_context_bars")) or (
            required_bars > 0 and spot_bars is not None and spot_bars < required_bars
        ):
            reason = "insufficient_context_bars"
        elif indicators_ctx.get("direction_resolution_reason") not in (
            None,
            "",
            "unavailable",
        ):
            reason = str(indicators_ctx["direction_resolution_reason"])
        elif spot_vwap is None and futures_vwap is None:
            reason = "missing_vwap"
        elif futures_vwap_slope is None:
            reason = "missing_futures_slope"
        elif futures_volume_ratio is None:
            reason = "missing_volume_ratio"
        elif not regime_available:
            reason = "missing_regime_snapshot"
        else:
            reason = "underlying_direction_unresolved"
        return reason, {
            "reason_detail": reason,
            "spot_direction_reasons": spot_context.get("direction_context_reasons"),
            "futures_direction_reasons": futures_context.get("direction_context_reasons"),
            "spot_fresh": spot_fresh,
            "fut_fresh": fut_fresh,
            "spot_bars": spot_bars,
            "futures_bars": futures_bars,
            "spot_vwap": spot_vwap,
            "futures_vwap": futures_vwap,
            "futures_vwap_slope": futures_vwap_slope,
            "futures_volume_ratio": futures_volume_ratio,
            "regime_available": regime_available,
        }

    def _emit_no_trade_decision(
        self,
        *,
        symbol: str,
        trace_id: str | None,
        category: str,
        reason: str,
        broker_attempted: bool = False,
        indicators_ctx: Mapping[str, Any] | None = None,
        option_history_count: int | None = None,
        option_history_required: int | None = None,
    ) -> None:
        if self._is_context_symbol(symbol):
            self._logger.info(
                "RUNNER_CONTEXT_EVAL_STATUS symbol=%s category=%s reason=%s",
                symbol,
                category,
                reason,
                extra={
                    "event": "RUNNER_CONTEXT_EVAL_STATUS",
                    "symbol": symbol,
                    "trace_id": trace_id,
                    "category": category,
                    "reason": reason,
                },
            )
            return
        try:
            ctx = dict(indicators_ctx or {})
            # Logs on every loop; throttle when the symbol+category+reason is
            # unchanged (logs immediately when the reason changes, so diagnostic
            # signal is kept while steady-state repeats are suppressed).
            _ntd_interval = float(
                os.getenv("RUNNER_NO_TRADE_LOG_INTERVAL_SECONDS", "60") or "60"
            )
            if self._should_log_throttled(
                f"no_trade:{symbol}:{category}:{reason}", _ntd_interval
            ):
                self._logger.info(
                    "RUNNER_NO_TRADE_DECISION symbol=%s category=%s reason=%s",
                    symbol,
                    category,
                    reason,
                    extra={
                        "event": "RUNNER_NO_TRADE_DECISION",
                        "symbol": symbol,
                        "trace_id": trace_id,
                        "broker_attempted": bool(broker_attempted),
                        "category": category,
                        "reason": reason,
                        "data_phase": self._data_phase.get(symbol),
                        "option_history_count": int(option_history_count or 0),
                        "option_history_required": int(option_history_required or 0),
                        "context_fresh": bool(
                            ctx.get("spot_fresh") or ctx.get("futures_fresh")
                        ),
                        "context_direction_valid": bool(
                            (
                                ctx.get("direction_bias")
                                or ctx.get("underlying_direction_bias")
                            )
                        ),
                        "direction_bias": ctx.get("underlying_direction_bias")
                        or ctx.get("direction_bias"),
                        "strategy_vote_count": 0,
                        "no_vote_reason_counts": {},
                        "execution_readiness_allowed": bool(
                            self._runtime_live_orders_armed
                        ),
                        "execution_readiness_reason": self._runtime_readiness_reason,
                        "broker_health_effect": None,
                        "margin_status": None,
                        "kill_switch_active": self._safe_kill_switch_active_for_diagnostics(),
                        "git_sha": self._build_info.get("git_sha"),
                        "git_branch": self._build_info.get("git_branch"),
                        "deployment_id": self._build_info.get("deployment_id"),
                    },
                )
        except Exception:
            return

    def _safe_kill_switch_active_for_diagnostics(self) -> bool:
        try:
            checker = getattr(self._order_manager, "is_kill_switch_active", None)
            if callable(checker):
                return bool(checker())
        except Exception:
            return False
        return False

    def _symbol_role_for_runner(self, symbol: str) -> str:
        """Return runner role label for a symbol. Args: symbol. Returns: role. Raises: none."""
        s = normalize_symbol(str(symbol or "")).upper()
        if s in {"NSE:NIFTY", "NIFTY", "NSE:NIFTY50", "NIFTY50"}:
            return "spot_context"
        if s.startswith("NFO:NIFTY") and s.endswith("FUT"):
            return "futures_context"
        if s.startswith("NFO:NIFTY") and (s.endswith("CE") or s.endswith("PE")):
            return "tradable_option"
        return "unknown"

    def _selected_atm_binding_eligible(self, symbol: str) -> bool:
        """Return True only when the selected ATM contract passes binding checks."""
        selected = normalize_symbol(str(symbol or ""))
        if not selected:
            return False
        try:
            policy = resolve_entry_policy()
            if self._history_count_for_symbol(selected) < self._required_bars_for_symbol(
                selected
            ):
                return False
            last_bar = (getattr(self, "_last_bar_ts", {}) or {}).get(selected)
            if not isinstance(last_bar, datetime) or last_bar.tzinfo is None:
                return False
            bar_age_s = (datetime.now(timezone.utc) - last_bar).total_seconds()
            if not 0.0 <= bar_age_s <= 120.0:
                return False
            quote_reader = getattr(self, "_get_cached_quote_for_live_entry", None)
            if not callable(quote_reader):
                return False
            quote = quote_reader(selected)
            if not isinstance(quote, Mapping):
                return False
            max_age_ms = float(app_settings.ORDER_MAX_QUOTE_AGE_MS)
            max_spread_pct = min(
                float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5"),
                policy.execution_max_spread_pct,
            )
            quote_proof = evaluate_execution_quote(
                selected,
                quote,
                live_mode=True,
                max_tick_age_ms=max_age_ms,
                max_spread_pct=max_spread_pct,
                require_depth=False,
                min_real_ticks_last_60s=0,
            )
            if not quote_proof.allowed:
                return False
            ltp = float(quote.get("ltp") or quote.get("last_price") or 0.0)
            if not math.isfinite(ltp) or ltp <= 0:
                return False
            if not (policy.execution_min_premium <= ltp <= policy.max_premium):
                return False
            snapshot = getattr(self, "_runtime_capacity_snapshot", None)
            if snapshot is not None:
                _observed_mono, _pair, _tokens, capacity_decisions = snapshot
                selected_capacity = (capacity_decisions or {}).get(selected, {})
                if selected_capacity:
                    if selected_capacity.get("determinate") is not True:
                        return False
                    if selected_capacity.get("affordable") is False:
                        return False
                    if selected_capacity.get("cash_affordable") is False:
                        return False
                    if selected_capacity.get("plan_risk_affordable") is False:
                        return False
            return True
        except Exception:
            return False

    def _independent_premium_fallback_eligible(self, symbol: str) -> bool:
        """Admit a same-side near-ATM alternative on its own contract proof.

        Default LIVE evaluates alternatives only after the selected ATM
        contract fails a binding eligibility check. Broader ranking while ATM
        remains eligible is opt-in and default OFF. ATM quote quality cannot
        contaminate an independently valid alternative once fallback is open.
        """
        policy = resolve_entry_policy()
        if (
            not policy.is_live
            or _env_flag("LIVE_ENTRY_SELECTED_ONLY", False)
            or not _env_flag("INDEPENDENT_ITM_PREMIUM_FALLBACK_ENABLED", True)
        ):
            return False
        candidate = normalize_symbol(str(symbol or ""))
        side = self._contract_side_from_symbol(candidate)
        selected = normalize_symbol(
            str(
                getattr(
                    self,
                    "_active_selected_ce" if side == "CE" else "_active_selected_pe",
                    "",
                )
                or ""
            )
        )
        if side not in {"CE", "PE"} or not selected or candidate == selected:
            return False
        active = getattr(self, "_active_option_symbols", set()) or set()
        tokens = getattr(self, "_active_basket_token_by_symbol", {}) or {}
        whitelist = getattr(self, "_eval_option_whitelist", None)
        if (
            candidate not in active
            or not tokens.get(candidate)
            or not tokens.get(selected)
            or (whitelist and candidate not in whitelist)
        ):
            return False
        original_strike = self._extract_strike_from_symbol(selected)
        candidate_strike = self._extract_strike_from_symbol(candidate)
        if original_strike is None or candidate_strike is None:
            return False
        strike_offset = (candidate_strike - original_strike) * (1 if side == "CE" else -1)
        cash_fallback = strike_offset > 0
        if not cash_fallback and strike_offset != -50:
            return False
        # Reuse the existing same-side, expiry, strike and basket restrictions.
        # The premium-jump test is only for transplanting a different contract's
        # signal; this alternative must instead earn its own strategy vote.
        blocker, _ = self._candidate_replacement_contract_guard(
            original_symbol=selected,
            selected_symbol=candidate,
            original_trade_price=0.0,
            candidate_trade_price=0.0,
        )
        if blocker is not None:
            return False
        if (
            self._selected_atm_binding_eligible(selected)
            and not _env_flag("LIVE_NEAR_ATM_UNIVERSE_RANKING_ENABLED", False)
        ):
            return False
        capacity_decisions = {}
        if cash_fallback:
            # The app already checks near-ATM identity, delivery and cash
            # capacity. Missing, expired, rotated or indeterminate proof must
            # not expand the evaluation universe. ATM cash state is not a
            # veto: the candidate must still prove its own affordability.
            snapshot = getattr(self, "_runtime_capacity_snapshot", None)
            if snapshot is None:
                return False
            observed_mono, pair, observed_tokens, capacity_decisions = snapshot
            ttl = float(os.getenv("RUNNER_EXECUTION_READY_TTL_SECONDS", "60") or "60")
            if not 0.0 <= time.monotonic() - observed_mono <= ttl:
                return False
            if pair[0 if side == "CE" else 1] != selected:
                return False
            if any(observed_tokens.get(sym) != tokens.get(sym) for sym in (selected, candidate)):
                return False
            candidate_capacity = capacity_decisions.get(candidate, {})
            if not (
                candidate_capacity.get("determinate") is True
                and candidate_capacity.get("affordable") is True
                and self._live_entry_candidate_eligibility(candidate)[0]
            ):
                return False
            # Keep at most the nearest known ready OTM leg for each side,
            # even when the configured strike window permits several strikes.
            for other, decision in capacity_decisions.items():
                if (
                    other == candidate
                    or other not in active
                    or not tokens.get(other)
                    or observed_tokens.get(other) != tokens.get(other)
                    or (whitelist and other not in whitelist)
                    or self._contract_side_from_symbol(other) != side
                    or decision.get("determinate") is not True
                    or decision.get("affordable") is not True
                ):
                    continue
                other_strike = self._extract_strike_from_symbol(other)
                if other_strike is None:
                    continue
                other_offset = (other_strike - original_strike) * (1 if side == "CE" else -1)
                # A nearer leg can veto only when it passes every current
                # quote, bar, cash, contract and readiness check itself.
                # The strictly smaller offset bounds this recursive check.
                if (
                    0 < other_offset < strike_offset
                    and self._independent_premium_fallback_eligible(other)
                ):
                    return False
        if self._history_count_for_symbol(candidate) < self._required_bars_for_symbol(
            candidate
        ):
            return False
        last_bar = (getattr(self, "_last_bar_ts", {}) or {}).get(candidate)
        if not isinstance(last_bar, datetime) or last_bar.tzinfo is None:
            return False
        bar_age_s = (datetime.now(timezone.utc) - last_bar).total_seconds()
        if not 0.0 <= bar_age_s <= 120.0:
            return False
        floor = policy.execution_min_premium
        ceiling = policy.max_premium
        max_age_ms = float(app_settings.ORDER_MAX_QUOTE_AGE_MS)
        max_spread_pct = float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5")
        # The alternative must satisfy the binding execution spread cap on
        # its own quote. Selected ATM quote quality is not consulted here.
        candidate_spread_pct = min(max_spread_pct, policy.execution_max_spread_pct)
        quote = self._get_cached_quote_for_live_entry(candidate)
        if not isinstance(quote, Mapping):
            return False
        # Reuse the execution quote authority: Zerodha FULL depth may have
        # top-of-book prices without top-level bid/ask fields. Invalid time,
        # crossed quotes, non-tradability and excessive spread fail closed.
        quote_proof = evaluate_execution_quote(
            candidate,
            quote,
            live_mode=True,
            max_tick_age_ms=max_age_ms,
            max_spread_pct=candidate_spread_pct,
            require_depth=False,
            min_real_ticks_last_60s=0,
        )
        if not quote_proof.allowed:
            return False
        try:
            ltp = float(quote.get("ltp") or quote.get("last_price") or 0.0)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(ltp) or ltp <= 0:
            return False
        if not (floor <= ltp <= ceiling):
            return False
        if cash_fallback:
            # Reprice the existing cash proof at the current executable ask
            # using the same margin estimator, without polling the broker.
            capacity = capacity_decisions.get(candidate, {})
            try:
                lot_size = int(capacity["lot_size"])
                cash_limit = float(capacity["executable_capacity"])
                margin_factor = float(capacity["margin_factor"])
            except (KeyError, TypeError, ValueError, OverflowError):
                return False
            ask = quote_proof.ask
            if (
                ask is None
                or lot_size <= 0
                or not math.isfinite(cash_limit)
                or cash_limit <= 0
                or not math.isfinite(margin_factor)
                or margin_factor <= 0
            ):
                return False
            required = estimate_fallback_cash_required(
                symbol=candidate,
                side="BUY",
                price=ask,
                quantity=lot_size,
                margin_factor=margin_factor,
            )
            if required > cash_limit:
                return False
        return True

    def _roles_for_symbol(self, symbol: str) -> set[str]:
        normalized = normalize_symbol(str(symbol or ""))
        role = self._symbol_role_for_runner(normalized)
        roles: set[str] = set()
        if role:
            roles.add(role)
        if role == "tradable_option":
            roles.add("option_context")
        if self._is_selected_option_symbol(normalized):
            roles.add("selected_option")
            roles.add("trigger_candidate")
        elif role == "tradable_option" and self._independent_premium_fallback_eligible(
            normalized
        ):
            roles.add("trigger_candidate")
        try:
            pm = getattr(self, "_position_manager", None)
            has_position = getattr(pm, "has_open_position", None)
            if callable(has_position) and bool(has_position(normalized)):
                roles.add("open_position")
        except Exception:
            pass
        if normalized in getattr(self, "_trigger_candidate_symbols", set()):
            if role == "spot_context":
                roles.add("underlying")
            elif role == "futures_context":
                roles.add("futures_trigger_candidate")
            else:
                roles.add("trigger_candidate")
        return roles

    def _entry_evaluation_route(self, symbol: str) -> EntryEvaluationRoute:
        roles = self._roles_for_symbol(symbol)
        if "open_position" in roles:
            return EntryEvaluationRoute.POSITION_MANAGEMENT
        if roles & {"selected_option", "trigger_candidate"}:
            return EntryEvaluationRoute.OPTION_CANDIDATE
        if "futures_trigger_candidate" in roles:
            return EntryEvaluationRoute.UNDERLYING
        if "underlying" in roles:
            return EntryEvaluationRoute.UNDERLYING
        if roles & {"spot_context", "futures_context"}:
            return EntryEvaluationRoute.CONTEXT_ONLY
        return EntryEvaluationRoute.CONTEXT_ONLY

    def _symbol_may_trigger_entry(self, symbol: str) -> bool:
        """Compatibility predicate for older tests/callers; prefer _entry_evaluation_route."""
        return self._entry_evaluation_route(symbol) in {
            EntryEvaluationRoute.UNDERLYING,
            EntryEvaluationRoute.OPTION_CANDIDATE,
        }

    def _runner_delivery_ready_for_symbol(self, symbol: str) -> bool:
        normalized = normalize_symbol(str(symbol or ""))
        symbol_accepted = normalized in getattr(self, "_active_symbols", set())
        if getattr(self, "_data_hub", None) is not None:
            attached = self.has_datahub_subscription(normalized)
        else:
            callback = getattr(self, "_callbacks", {}).get(normalized) or getattr(
                self, "_callbacks", {}
            ).get(symbol)
            attached = bool(
                callback is not None
                and (
                    getattr(self, "_legacy_tick_subscription_mode", False)
                    or getattr(self, "_data_hub", None) is not None
                )
            )
        # Unit tests and synchronous harnesses may set this explicit contract flag.
        if bool(getattr(self, "_mdm_callback_registered", False)):
            attached = True
        return bool(attached and symbol_accepted)

    def _live_symbol_activation(self, symbol: str) -> LiveSymbolActivation:
        normalized = normalize_symbol(str(symbol or ""))
        token = None
        mdm = getattr(self, "_market_data", None)
        if mdm is not None:
            current_live_token = getattr(mdm, "current_live_token", None)
            if callable(current_live_token):
                try:
                    token = current_live_token(normalized)
                except Exception:
                    token = None
        history_ready = self._history_count_for_symbol(
            normalized
        ) >= self._required_bars_for_symbol(normalized)
        mdm_tracked = False
        subscription_requested = subscription_confirmed = current_tick = fresh = False
        reason = None
        if mdm is not None and token is not None:
            classifier = getattr(mdm, "classify_live_tick_readiness", None)
            if callable(classifier):
                try:
                    readiness = classifier(normalized, token, max_age_s=60.0)
                    mdm_tracked = bool(readiness["tracked"])
                    subscription_requested = bool(readiness["subscription_requested"])
                    subscription_confirmed = bool(readiness["subscription_confirmed"])
                    current_tick = bool(readiness["current_generation_tick_received"])
                    fresh = bool(readiness["fresh"])
                    reason = readiness.get("reason")
                except Exception as exc:
                    reason = type(exc).__name__
        runner_delivery_ready = self._runner_delivery_ready_for_symbol(normalized)
        blockers: list[str] = []
        if not history_ready:
            blockers.append("history_not_ready")
        if not mdm_tracked:
            blockers.append("mdm_not_tracked")
        if not subscription_requested:
            blockers.append("subscription_not_requested")
        if not subscription_confirmed:
            blockers.append("subscription_not_confirmed")
        if not current_tick:
            blockers.append(str(reason or "current_generation_tick_pending"))
        if current_tick and not fresh:
            blockers.append(str(reason or "tick_stale"))
        if not runner_delivery_ready:
            blockers.append("runner_delivery_not_ready")
        executable = not blockers
        return LiveSymbolActivation(
            normalized,
            token,
            history_ready,
            mdm_tracked,
            subscription_requested,
            subscription_confirmed,
            current_tick,
            runner_delivery_ready,
            executable,
            tuple(dict.fromkeys(blockers)),
        )

    def _required_bars_for_symbol(self, symbol: str) -> int:
        """Return readiness bars by role. Args: symbol. Returns: int. Raises: none."""
        return (
            self._context_required_bars
            if self._is_context_symbol(symbol)
            else self._option_required_bars
        )


    def _strategy_evaluation_allowed(
        self, symbol: str, trace_id: str | None = None
    ) -> bool:
        """Args: symbol + trace_id. Returns: bool gate verdict. Raises: none."""
        try:
            if self._is_context_symbol(symbol):
                # The routine INFO sample belongs to tick ingress.
                self._logger.debug(
                    "RUNNER_GLOBAL_READINESS_DECISION symbol=%s allowed=%s reason=%s",
                    symbol,
                    True,
                    "context_symbol_snapshot_update",
                    extra={
                        "event": "RUNNER_GLOBAL_READINESS_DECISION",
                        "symbol": symbol,
                        "stage": "phase9",
                        "allowed": True,
                        "reason": "context_symbol_snapshot_update",
                        "trade_candidate": False,
                    },
                )
                return True
            if symbol not in self._active_symbols:
                self._emit_no_trade_decision(
                    symbol=symbol,
                    trace_id=trace_id,
                    category="execution_readiness_false",
                    reason="symbol_not_active",
                )
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="symbol_not_active",
                    allowed=False,
                    trace_id=trace_id,
                )
                return False
            required_bars = self._required_bars_for_symbol(symbol)
            if self._is_tradable_symbol(symbol):
                option_execution_min_bars = safe_positive_int_env(
                    "OPTION_EXECUTION_MIN_BARS", 5, minimum=1
                )
                required_bars = max(required_bars, option_execution_min_bars)
                # Context (spot/futures) sync must run independently of the option's
                # own bar count — option eval depends on warm context. The call is
                # self-guarding and no longer emits duplicate_noop traces when warm.
                self._sync_context_history_if_cold(
                    source="pre_option_eval_context_sync"
                )
                _indicator_count_pre = len(
                    self._indicator_engine.get_history(symbol) or []
                )
                if _indicator_count_pre < required_bars:
                    # Only sync option history when we still need bars; avoids
                    # duplicate_noop trace spam during normal warm operation.
                    self._sync_history_from_mdm_cache(
                        symbol,
                        required_bars=required_bars,
                        source="pre_option_eval_option_sync",
                    )
            history_count = len(self._indicator_engine.get_history(symbol) or [])
            restored_from_cache = symbol in self._restored_from_cache_symbols
            if restored_from_cache and history_count >= required_bars:
                return True
            if not self._indicator_engine.has_min_bars(symbol, required_bars):
                soft_pass = False
                if history_count < required_bars:
                    if self._is_context_symbol(symbol):
                        role = self._symbol_role_for_runner(symbol)
                        self._logger.info(
                            "CONTEXT_EVAL_ALLOWED_WITH_PARTIAL_BARS symbol=%s role=%s indicator_history_count=%s required=%s",
                            symbol,
                            role,
                            history_count,
                            required_bars,
                            extra={
                                "event": "CONTEXT_EVAL_ALLOWED_WITH_PARTIAL_BARS",
                                "symbol": symbol,
                                "role": role,
                                "indicator_history_count": history_count,
                                "required_bars": required_bars,
                            },
                        )
                        return True
                    elif self._is_tradable_symbol(symbol):
                        if self._should_log_throttled(f"opt_cold:{symbol}", 120.0):
                            self._logger.warning(
                                "OPTION_HISTORY_COLD symbol=%s bars=%d required=%d",
                                symbol,
                                history_count,
                                required_bars,
                            )
                        # The prewarm is a historical-data backfill, not a live-tick
                        # consumer, so a fresh tick is not required for it to work.
                        # For the SELECTED tradable option, requiring tick freshness
                        # here creates a chicken-and-egg stall in thin/just-opened
                        # markets: no fresh tick -> no prewarm -> history stays cold.
                        # Always attempt prewarm for selected options (its own
                        # cooldown/inflight guards prevent spam); keep the freshness
                        # gate for non-selected context symbols to limit scope.
                        is_selected_opt = self._is_selected_option_symbol(symbol)
                        if is_selected_opt or self._is_option_symbol_tick_fresh(
                            symbol, max_age_s=60.0
                        ):
                            self._request_selected_option_history_prewarm(
                                symbol,
                                bars_before=int(history_count),
                                required_bars=int(required_bars),
                                trace_id=trace_id,
                                selected=is_selected_opt,
                            )
                        spot_bars = len(
                            self._indicator_engine.get_history("NSE:NIFTY") or []
                        )
                        fut_symbol = next(
                            (
                                sym
                                for sym in self._active_symbols
                                if self._is_context_symbol(sym)
                                and sym != "NSE:NIFTY"
                                and not self._is_context_symbol_suspended(sym)
                            ),
                            "",
                        )
                        fut_bars = (
                            len(self._indicator_engine.get_history(fut_symbol) or [])
                            if fut_symbol
                            else 0
                        )
                        if (
                            spot_bars < self._context_required_bars
                            or fut_bars < self._context_required_bars
                        ) and self._should_log_throttled(
                            f"opt_ctx_cold:{symbol}", 120.0
                        ):
                            self._logger.warning(
                                "OPTION_EVAL_BLOCKED_CONTEXT_COLD option=%s spot_bars=%d futures_bars=%d required=%d",
                                symbol,
                                spot_bars,
                                fut_bars,
                                self._context_required_bars,
                            )
                    strict_for_all = _env_bool(
                        "OPTION_STRICT_HISTORY_FOR_ALL_STRATEGIES", False
                    )
                    tick_is_fresh = self._is_option_symbol_tick_fresh(symbol)
                    selected_symbols = {
                        normalize_symbol(sym)
                        for sym in (self._active_selected_ce, self._active_selected_pe)
                        if sym
                    }
                    is_selected_option = normalize_symbol(symbol) in selected_symbols
                    option_eval_min_live_bars = safe_positive_int_env(
                        "OPTION_EVAL_MIN_LIVE_BARS", 1, minimum=1
                    )
                    spot_symbol = "NSE:NIFTY"
                    fut_symbol = next(
                        (
                            sym
                            for sym in self._active_symbols
                            if self._symbol_role_for_runner(sym) == "futures_context"
                            and not self._is_context_symbol_suspended(sym)
                        ),
                        "",
                    )
                    if not fut_symbol and self._should_log_throttled(
                        "fut_unresolved", 120.0
                    ):
                        self._logger.warning(
                            "CONTEXT_FUTURES_UNRESOLVED symbol=%s", symbol
                        )
                    if not fut_symbol and hasattr(
                        self._market_data, "maybe_rotate_nifty_futures_context"
                    ):
                        rotate_result = getattr(
                            self._market_data,
                            "maybe_rotate_nifty_futures_context_result",
                            None,
                        )
                        rotated = (
                            rotate_result(
                                None,
                                reason="context_futures_missing",
                                trace_id=trace_id,
                                selected_option_symbols=[
                                    self._active_selected_ce,
                                    self._active_selected_pe,
                                ],
                            )
                            if callable(rotate_result)
                            else self._market_data.maybe_rotate_nifty_futures_context(
                                None,
                                reason="context_futures_missing",
                                trace_id=trace_id,
                            )
                        )
                        if getattr(rotated, "symbol", rotated):
                            fut_symbol = str(getattr(rotated, "symbol", rotated))
                            self._active_symbols.add(fut_symbol)
                    if fut_symbol and hasattr(
                        self._market_data, "maybe_rotate_nifty_futures_context"
                    ):
                        old_fut_symbol = fut_symbol
                        rotate_result = getattr(
                            self._market_data,
                            "maybe_rotate_nifty_futures_context_result",
                            None,
                        )
                        rotated = (
                            rotate_result(
                                fut_symbol,
                                reason="context_futures_unresolved",
                                trace_id=trace_id,
                                selected_option_symbols=[
                                    self._active_selected_ce,
                                    self._active_selected_pe,
                                ],
                            )
                            if callable(rotate_result)
                            else self._market_data.maybe_rotate_nifty_futures_context(
                                fut_symbol,
                                reason="context_futures_unresolved",
                                trace_id=trace_id,
                            )
                        )
                        if bool(getattr(rotated, "unresolved", False)):
                            stale_symbol = old_fut_symbol
                            if stale_symbol:
                                self._active_symbols.discard(stale_symbol)
                                self._suspended_context_symbols.add(stale_symbol)
                                cooldown_seconds = (
                                    self._futures_context_suspension_seconds
                                )
                                self._suspended_context_symbol_until[stale_symbol] = (
                                    time.monotonic() + cooldown_seconds
                                )
                                self._logger.warning(
                                    "CONTEXT_FUTURES_SYMBOL_SUSPENDED symbol=%s reason=%s trace_id=%s cooldown_seconds=%s",
                                    stale_symbol,
                                    "active_future_resolution_failed",
                                    trace_id,
                                    cooldown_seconds,
                                    extra={
                                        "event": "CONTEXT_FUTURES_SYMBOL_SUSPENDED",
                                        "symbol": stale_symbol,
                                        "reason": "active_future_resolution_failed",
                                        "trace_id": trace_id,
                                        "cooldown_seconds": cooldown_seconds,
                                    },
                                )
                            self._logger.warning(
                                "CONTEXT_FUTURES_UNRESOLVED_ACTIVE_RESOLUTION_FAILED old_symbol=%s reason=%s",
                                stale_symbol,
                                "context_futures_unresolved",
                                extra={
                                    "event": "CONTEXT_FUTURES_UNRESOLVED_ACTIVE_RESOLUTION_FAILED",
                                    "old_symbol": fut_symbol,
                                    "trace_id": trace_id,
                                },
                            )
                            fut_symbol = ""
                        rotated_symbol = getattr(rotated, "symbol", rotated)
                        if rotated_symbol and rotated_symbol != fut_symbol:
                            self._active_symbols.discard(fut_symbol)
                            self._active_symbols.add(str(rotated_symbol))
                            fut_symbol = str(rotated_symbol)
                            self._logger.info(
                                "RUNNER_FUTURES_CONTEXT_ROTATED old_symbol=%s new_symbol=%s",
                                old_fut_symbol,
                                fut_symbol,
                                extra={
                                    "event": "RUNNER_FUTURES_CONTEXT_ROTATED",
                                    "old_symbol": old_fut_symbol,
                                    "new_symbol": fut_symbol,
                                    "trace_id": trace_id,
                                    "reason": "context_futures_unresolved",
                                    "stage": "phase9",
                                },
                            )
                    spot_bars = len(
                        self._indicator_engine.get_history(spot_symbol) or []
                    )
                    fut_bars = (
                        len(self._indicator_engine.get_history(fut_symbol) or [])
                        if fut_symbol
                        else 0
                    )
                    opt_bars = history_count
                    self._logger.info(
                        "CONTEXT_HISTORY_STATUS domain=spot symbol=%s bars=%d required=%d quality=%s",
                        spot_symbol,
                        spot_bars,
                        self._context_required_bars,
                        "warm" if spot_bars >= self._context_required_bars else "cold",
                    )
                    self._logger.info(
                        "CONTEXT_HISTORY_STATUS domain=futures symbol=%s bars=%d required=%d quality=%s",
                        fut_symbol or "missing",
                        fut_bars,
                        self._context_required_bars,
                        (
                            "missing"
                            if not fut_symbol
                            else (
                                "warm"
                                if fut_bars >= self._context_required_bars
                                else "cold"
                            )
                        ),
                    )
                    self._logger.info(
                        "CONTEXT_HISTORY_STATUS domain=options symbol=%s bars=%d required=%d quality=%s",
                        symbol,
                        opt_bars,
                        required_bars,
                        "warm" if opt_bars >= required_bars else "cold",
                    )
                    context_ready = (
                        spot_bars >= self._context_required_bars
                        and fut_bars >= self._context_required_bars
                    )
                    require_warm_context_live = _env_bool(
                        "LIVE_REQUIRE_WARM_UNDERLYING_CONTEXT", False
                    )
                    soft_pass = (
                        self._is_tradable_symbol(symbol)
                        and not strict_for_all
                        and is_selected_option
                        and history_count >= option_eval_min_live_bars
                        and tick_is_fresh
                        and (context_ready or not require_warm_context_live)
                    )
                    if soft_pass and not context_ready:
                        self._logger.warning(
                            "LIVE_CONTEXT_COLD_CONTINUE domain=futures penalty=quality_threshold_plus_1"
                        )
                        runtime_indicators = getattr(self, "_runtime_indicators", None)
                        if runtime_indicators is None:
                            self._runtime_indicators = {}
                            runtime_indicators = self._runtime_indicators
                        runtime_indicators.setdefault(symbol, {})
                        runtime_indicators[symbol][
                            "underlying_context_quality"
                        ] = "cold"
                        runtime_indicators[symbol]["futures_context_quality"] = (
                            "cold" if fut_symbol else "missing"
                        )
                        runtime_indicators[symbol][
                            "context_confidence_multiplier"
                        ] = 0.75
                        runtime_indicators[symbol]["context_cold_reasons"] = [
                            (
                                "spot_context_cold"
                                if spot_bars < self._context_required_bars
                                else ""
                            ),
                            (
                                "futures_context_cold"
                                if fut_bars < self._context_required_bars
                                else ""
                            ),
                        ]
                    if soft_pass:
                        self._logger.info(
                            "EVALUATION_ALLOWED_COLD_HISTORY_SOFT_PASS symbol=%s bars=%d required=%d",
                            symbol,
                            history_count,
                            required_bars,
                            extra={
                                "event": "EVALUATION_ALLOWED_COLD_HISTORY_SOFT_PASS",
                                "symbol": symbol,
                                "bars": history_count,
                                "required": required_bars,
                            },
                        )
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9",
                            reason="cold_history_soft_pass",
                            allowed=True,
                            trace_id=trace_id,
                        )
                        return True
                    if self._should_log_throttled(
                        f"eval_block_cold_history:{symbol}", 120.0
                    ):
                        self._logger.warning(
                            "EVALUATION_BLOCKED_COLD_HISTORY symbol=%s bars=%d required=%d",
                            symbol,
                            history_count,
                            required_bars,
                            extra={
                                "event": "EVALUATION_BLOCKED_COLD_HISTORY",
                                "symbol": symbol,
                                "bars": history_count,
                                "required": required_bars,
                            },
                        )
                    category = (
                        "data_history_cold"
                        if history_count < required_bars
                        else "data_history_integrity_failed"
                    )
                    reason = (
                        "insufficient_indicator_bar_count"
                        if history_count < required_bars
                        else "indicator_history_integrity_failed"
                    )
                    self._emit_no_trade_decision(
                        symbol=symbol,
                        trace_id=trace_id,
                        category=category,
                        reason=reason,
                        option_history_count=history_count,
                        option_history_required=required_bars,
                    )
                reason = (
                    "insufficient_indicator_bar_count"
                    if history_count < required_bars
                    else "indicator_history_integrity_failed"
                )
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason=reason,
                    allowed=False,
                    trace_id=trace_id,
                )
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._strategy_evaluation_allowed: %s",
                exc,
                exc_info=exc,
            )
            self._emit_runner_eval_decision(
                symbol=symbol,
                stage="phase9",
                reason="strategy_eval_gate_exception",
                allowed=False,
                trace_id=trace_id,
            )
            return False

    def _mark_symbol_unready(
        self,
        symbol: str,
        reason: str,
        *,
        low_confidence: bool = False,
    ) -> None:
        """Mark symbol as unready for the current cycle.

        Args: symbol, reason, low_confidence. Returns: None. Raises: None.
        """
        self._logger.debug(
            "Entered StrategyRunner._mark_symbol_unready",
            extra={"event": "symbol_unready_mark_enter", "symbol": symbol},
        )
        try:
            self._set_symbol_hydration_state(symbol, SymbolState.HYDRATING)
            state_transition = False
            with self._lock:
                state = self._symbol_state.get(symbol)
                if state is not None:
                    previous_reason = state.strategy_data.get("unready_reason")
                    state.strategy_data["unready_reason"] = reason
                    state.strategy_data["unready_at"] = datetime.now(
                        timezone.utc
                    ).isoformat()
                    state_transition = previous_reason != reason
                    if low_confidence:
                        state.strategy_data["low_confidence"] = True
            if state_transition:
                self._logger.info(
                    "symbol_unready_transition",
                    extra={
                        "event": "symbol_unready_transition",
                        "symbol": symbol,
                        "reason": reason,
                        "low_confidence": low_confidence,
                    },
                )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._mark_symbol_unready: %s",
                exc,
                extra={"event": "symbol_marked_unready_error", "symbol": symbol},
                exc_info=exc,
            )

    def _validate_symbol_for_cycle(self, symbol: str) -> bool:
        """Validate symbol against active dynamic universe without aborting loop.

        Args: symbol. Returns: bool. Raises: None.
        """
        self._logger.debug(
            "Entered StrategyRunner._validate_symbol_for_cycle",
            extra={"event": "symbol_validate_cycle_enter", "symbol": symbol},
        )
        try:
            with self._lock:
                symbols = sorted(self._active_symbols)
                active_set = set(symbols)
                quarantined = symbol in self._quarantined_symbols

            if quarantined:
                self._logger.warning(
                    "Skipping quarantined symbol",
                    extra={
                        "event": "symbol_quarantined_skip",
                        "symbol": symbol,
                    },
                )
                return False

            if self._max_symbol_count > 0 and len(symbols) > self._max_symbol_count:
                self._warn_symbol_gate(
                    "universe_violation",
                    symbol,
                    "Session universe exceeds max cap",
                    reason="max_symbol_count_exceeded",
                    actual_count=len(symbols),
                    max_count=self._max_symbol_count,
                )
                self._mark_symbol_unready(symbol, "universe_violation")
                return False
            if self._frozen_universe and symbol not in self._frozen_universe:
                self._logger.debug(
                    "Symbol ignored (not in frozen universe)",
                    extra={"event": "symbol_ignored_frozen_universe", "symbol": symbol},
                )
                return False
            if symbol not in active_set:
                self._logger.debug(
                    "Symbol outside active universe",
                    extra={
                        "event": "symbol_outside_active_universe",
                        "symbol": symbol,
                    },
                )
                self._mark_symbol_unready(symbol, "universe_violation")
                return False
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._validate_symbol_for_cycle: %s",
                exc,
                extra={"event": "symbol_validate_cycle_error", "symbol": symbol},
                exc_info=exc,
            )
            self._mark_symbol_unready(symbol, "universe_validation_error")
            return False



    def validate_market_depth(self) -> bool:
        """
        Validates that the WebSocket is actively streaming data for our requested universe.
        """
        mdm = self._market_data
        if not mdm:
            log_throttled(
                self._logger,
                "market_depth_mdm_missing",
                "market_depth_mdm_missing",
                interval_sec=self._cooldown_log_throttle_seconds,
                level=logging.WARNING,
                extra={"event": "market_depth_mdm_missing"},
            )
            return False

        token_map = getattr(mdm, "_symbol_by_token", {})
        current_token_count = len(token_map)
        tracked_symbols = getattr(self, "_active_symbols", {})
        expected_count = len(tracked_symbols)
        if expected_count == 0:
            log_throttled(
                self._logger,
                "market_depth_no_active_symbols",
                "market_depth_no_active_symbols",
                interval_sec=self._cooldown_log_throttle_seconds,
                level=logging.WARNING,
                extra={"event": "market_depth_no_active_symbols"},
            )
            return False
        minimum_required = max(2, int(expected_count * 0.8))
        if current_token_count < minimum_required:
            log_throttled(
                self._logger,
                "market_depth_insufficient",
                "market_depth_insufficient",
                interval_sec=self._cooldown_log_throttle_seconds,
                level=logging.WARNING,
                extra={
                    "event": "market_depth_insufficient",
                    "active_tokens": current_token_count,
                    "required_tokens": minimum_required,
                    "expected_symbols": expected_count,
                },
            )
            return False

        return True

    def _refresh_risk_halt_state(self, symbol: str) -> bool:
        """Mirror the authoritative circuit-breaker state into the runner."""
        if self._risk_manager is None:
            return self._risk_halt_active
        try:
            tripped, reason = self._risk_manager.is_circuit_breaker_tripped()
        except Exception as exc:
            self._logger.debug(
                "Failure in global breaker check: %s",
                exc,
                extra={"event": "risk_halt_check_error", "symbol": symbol},
            )
            return self._risk_halt_active

        was_halted = self._risk_halt_active
        self._risk_halt_active = bool(tripped)
        if self._risk_halt_active and not self._risk_halt_logged:
            self._risk_halt_logged = True
            self._logger.error(
                "Condition met: global risk halt latched",
                extra={
                    "event": "risk_halt_latched",
                    "symbol": symbol,
                    "reason": reason,
                },
            )
        elif was_halted and not self._risk_halt_active:
            self._risk_halt_logged = False
            self._logger.info(
                "RISK_HALT_CLEARED symbol=%s",
                symbol,
                extra={"event": "RISK_HALT_CLEARED", "symbol": symbol},
            )
        return self._risk_halt_active

    def _on_tick(self, symbol: str, tick: Mapping[str, Any]) -> None:
        """Handle incoming tick. Args: symbol, tick. Returns: None. Raises: Exception."""
        candidate_generated = False
        trace_id = str(tick.get("trace_id") or f"{symbol}-{time_module.monotonic_ns()}")
        try:
            _context_symbol = self._normalize_symbol(symbol)
            if self._history_role_for_symbol(_context_symbol) in {
                "spot_context",
                "futures_context",
            }:
                _probe_state = getattr(self, "_context_history_probe_at", None)
                if not isinstance(_probe_state, dict):
                    _probe_state = {}
                    self._context_history_probe_at = _probe_state
                _probe_now = time.monotonic()
                _last_probe = float(_probe_state.get(_context_symbol, 0.0) or 0.0)
                if _probe_now - _last_probe >= _CONTEXT_HISTORY_PROBE_INTERVAL_SECONDS:
                    _probe_state[_context_symbol] = _probe_now
                    self._sync_context_history_if_cold(source="context_tick_bar_sync")
        except Exception:
            pass
        self._logger.debug(
            "Entered StrategyRunner._on_tick",
            extra={"event": "tick_enter", "symbol": symbol},
        )
        phase = "entry"
        try:
            is_live_mode = str(
                os.getenv("EXECUTION_MODE", "SHADOW")
            ).strip().upper() == "LIVE" or str(
                os.getenv("ENABLE_LIVE", "false")
            ).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            # =================================================================
            # PHASE -1: BRACKET MANAGER TICK FORWARDING (MUST be before ANY return)
            # =================================================================
            # Extracted verbatim into _handle_position_tick_protection so the
            # POSITION_MANAGEMENT route can run protection-only, synchronously,
            # without dragging the whole heavy entry-evaluation body with it.
            # `_protection_already_handled` is set by _on_tick_safe when it has
            # already run protection for this exact tick, so one tick never
            # produces two protective lifecycle updates.
            if not bool(tick.get("_protection_already_handled")):
                self._handle_position_tick_protection(symbol, tick)

            # =================================================================
            # PHASE 0: EARLY EXIT CHECKS (Fast path for non-trading scenarios)
            # =================================================================

            # 1. Orphan Guard — adopt but DO NOT return (tick must still flow to bracket manager)
            # ✅ FIX (6 Feb 2026): Removed early `return` that blocked SL/TP execution for orphans
            # ✅ FIX (9 Mar 2026): Use get_position() not get_active_contract() — ActiveContract
            #    has NO 'strategy' field so strat always resolved to "unknown", triggering
            #    adoption on EVERY tick causing the orphan-adoption storm in logs.
            if self._position_manager:
                open_pos = self._position_manager.get_position(symbol)
                if open_pos is not None:
                    strat = getattr(open_pos, "strategy", "") or "unknown"
                    # Only adopt if the symbol is genuinely unmanaged. get_position()
                    # returns a broker-derived position whose `strategy` is always
                    # "unknown", so the strat check alone re-fires adoption every
                    # tick (orphan-adoption storm: 232 ORPHAN ATTACHED in 2 min).
                    # Gate on the bracket manager's authoritative managed-state so a
                    # position already wrapped in a protective bracket is skipped.
                    already_managed = bool(
                        self._bracket_manager
                        and self._bracket_manager.is_symbol_managed(symbol)
                    )
                    if not already_managed and (
                        "manual" in strat.lower() or "unknown" in strat.lower()
                    ):
                        log_throttled(
                            self._logger,
                            f"orphan_guard_{symbol}",
                            f"🛡️ ORPHAN GUARD: {symbol} is unmanaged. Adopting (tick continues)...",
                            interval_sec=60.0,
                            level=logging.DEBUG,
                        )
                        if hasattr(self, "_adopt_orphan_positions"):
                            self._adopt_orphan_positions()
                        # ✅ DO NOT return — tick must continue flowing for bracket SL/TP monitoring

            # =================================================================
            # PHASE 1: EXTRACT DATA FIRST (Must happen before any logging)
            # =================================================================

            now = datetime.now(timezone.utc)

            # Helper: Extract timestamp for freshness check
            def _extract_timestamp(t, fallback):
                ts = t.get("timestamp") or t.get("exchange_timestamp")
                if isinstance(ts, (int, float)):
                    if ts > 10_000_000_000:  # Detect milliseconds
                        ts = ts / 1000.0
                    try:
                        return datetime.fromtimestamp(ts, tz=timezone.utc)
                    except (ValueError, OSError, OverflowError):
                        return fallback
                if isinstance(ts, datetime):
                    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
                return fallback

            # Helper: Safely extract float
            def _extract_float(d, *keys):
                """Return first positive float for keys. Args: d, keys. Returns: float. Raises: None."""
                for k in keys:
                    if d.get(k) is not None:
                        try:
                            value = float(d[k])
                        except (ValueError, TypeError) as exc:
                            self._logger.debug(
                                "Failure in _extract_float: %s",
                                exc,
                                extra={"event": "tick_extract_float_error", "key": k},
                            )
                            continue
                        if value > 0:
                            return value
                return 0.0

            # Helper: Safely extract int
            def _extract_int(d, *keys):
                for k in keys:
                    if d.get(k) is not None:
                        try:
                            return int(float(d[k]))
                        except (ValueError, TypeError):
                            continue
                return 0

            # Extract all data FIRST
            timestamp = _extract_timestamp(tick, now)
            tick_age = (now - timestamp).total_seconds()
            price = _extract_float(tick, "ltp", "last_price", "close", "price")
            has_explicit_delta = "volume_delta" in tick
            has_explicit_volume = "volume" in tick
            raw_volume_delta = (
                _extract_int(tick, "volume_delta")
                if has_explicit_delta
                else (_extract_int(tick, "volume") if has_explicit_volume else 0)
            )
            raw_volume_cumulative = _extract_int(
                tick, "volume_cumulative", "volume_traded", "volume_traded_today"
            )
            source = tick.get("source", "unknown")
            if source == "poll":
                self._mark_live(symbol)
            is_seed = bool(tick.get("seed"))
            normalized_symbol = symbol
            history_ready = bool(self._history_ready_by_symbol.get(symbol, False))
            spot_age: float | None = None
            current_regime = getattr(self, "_current_regime", None)
            capital_ok = bool(self._risk_manager.available_balance > 0.0)
            self._logger.debug(
                "EVAL_GATE_STATUS",
                extra={
                    "symbol": normalized_symbol,
                    "history_ready": history_ready,
                    "spot_age": spot_age,
                    "regime": str(current_regime),
                    "capital_ok": capital_ok,
                },
            )

            if is_seed and price <= 0:
                log_throttled(
                    self._logger,
                    f"seed_tick_price_zero_{symbol}",
                    f"Condition met: seed_tick_price_missing for {symbol}",
                    interval_sec=120.0,
                    level=logging.INFO,
                )
                return

            volume = 0
            volume_delta_untrusted = bool(tick.get("volume_delta_untrusted"))
            if volume_delta_untrusted:
                volume = 0
            elif has_explicit_delta:
                volume = max(int(raw_volume_delta), 0)
            elif has_explicit_volume:
                if (
                    raw_volume_cumulative > 0
                    and raw_volume_delta == raw_volume_cumulative
                ):
                    volume = 0
                    log_throttled(
                        self._logger,
                        f"runner_rejected_cumulative_volume:{symbol}",
                        "RUNNER_REJECTED_CUMULATIVE_VOLUME symbol=%s volume=%s cumulative=%s",
                        symbol,
                        raw_volume_delta,
                        raw_volume_cumulative,
                        interval_sec=60.0,
                        level=logging.WARNING,
                        extra={
                            "event": "RUNNER_REJECTED_CUMULATIVE_VOLUME",
                            "symbol": symbol,
                            "volume": raw_volume_delta,
                            "cumulative": raw_volume_cumulative,
                        },
                    )
                else:
                    volume = max(int(raw_volume_delta), 0)
            else:
                first_tick_seen = symbol not in self._last_cumulative_volume
                if raw_volume_cumulative > 0:
                    last_cum = self._last_cumulative_volume.get(symbol, -1)
                    if last_cum < 0:
                        volume = 0
                    elif raw_volume_cumulative >= last_cum:
                        volume = raw_volume_cumulative - last_cum
                    else:
                        volume = 0
                    self._last_cumulative_volume[symbol] = raw_volume_cumulative
                elif first_tick_seen:
                    volume = 0
                    self._last_cumulative_volume[symbol] = raw_volume_cumulative
                    log_throttled(
                        self._logger,
                        f"tick_volume_seeded_{symbol}",
                        "Condition met: tick_volume_baseline_only_first_tick",
                        interval_sec=60.0,
                        level=logging.INFO,
                    )
            # MDM has already checked cumulative ordering, resets and trust.
            # Do not impose a second arbitrary option-delta cap: dropping a
            # trusted burst makes the runner's completed minute disagree with
            # the canonical MDM minute. Untrusted deltas remain zero above.

            price_source = "ltp"
            price_from_cache = False

            if price <= 0:
                best_bid = _extract_float(
                    tick, "best_bid", "bid", "best_bid_price", "buy_price"
                )
                best_ask = _extract_float(
                    tick, "best_ask", "ask", "best_ask_price", "sell_price"
                )
                if best_bid > 0 and best_ask > 0:
                    price = (best_bid + best_ask) / 2.0
                    price_source = "book_mid"
                elif best_bid > 0:
                    price = best_bid
                    price_source = "book_bid"
                elif best_ask > 0:
                    price = best_ask
                    price_source = "book_ask"

                if price > 0:
                    log_throttled(
                        self._logger,
                        f"price_from_book_{symbol}",
                        f"Condition met: tick_price_from_book ({price_source})",
                        interval_sec=60.0,
                        level=logging.INFO,
                    )
                else:
                    last_price = self._last_valid_price.get(symbol)
                    last_ts = self._last_valid_price_ts.get(symbol)
                    if last_price and last_ts:
                        max_age = 30.0 if source in ("rest", "polling") else 5.0
                        cache_age = (now - last_ts).total_seconds()
                        if cache_age <= max_age:
                            price = last_price
                            price_source = "cache"
                            price_from_cache = True
                            log_throttled(
                                self._logger,
                                f"price_from_cache_{symbol}",
                                (
                                    "Condition met: tick_price_cache_used "
                                    f"age={cache_age:.1f}s"
                                ),
                                interval_sec=60.0,
                                level=logging.INFO,
                            )
                        else:
                            log_throttled(
                                self._logger,
                                f"price_cache_stale_{symbol}",
                                (
                                    "Condition met: tick_price_cache_stale "
                                    f"age={cache_age:.1f}s"
                                ),
                                interval_sec=60.0,
                                level=logging.WARNING,
                            )

            if price > 0 and not price_from_cache:
                self._last_valid_price[symbol] = price
                self._last_valid_price_ts[symbol] = now

            # Price validity check
            if price <= 0:
                log_throttled(
                    self._logger,
                    f"invalid_price_{symbol}",
                    f"⚠️ Invalid price ({price}) for {symbol}, skipping",
                    interval_sec=60.0,
                    level=logging.WARNING,
                )
                return
            has_quote_update = self._tick_has_quote_update(tick)
            if has_quote_update:
                self._quote_update_versions[symbol] = (
                    int(self._quote_update_versions.get(symbol, 0)) + 1
                )

            # Bracket tick forwarding already happened at function entry.
            # Keep a single forward per tick so protective handlers do not churn
            # duplicate state transitions during stressed periods.

            # Mirror the authoritative breaker on every tick so an operator reset
            # can resume strategy evaluation while protective paths keep running.
            if self._refresh_risk_halt_state(symbol):
                if hasattr(self._position_manager, "update_position_price"):
                    try:
                        self._position_manager.update_position_price(symbol, price)
                    except Exception:
                        LOGGER.exception(
                            "[CRITICAL] unhandled exception", exc_info=True
                        )
                        raise
                return

            skip_strategy = False
            if not self._is_market_open(now):
                log_throttled(
                    self._logger,
                    "market_closed_global",
                    "Condition met: market_closed_diagnostic_only",
                    interval_sec=300.0,
                    level=logging.INFO,
                    extra={
                        "event": "RUNNER_MARKET_HOURS_DIAGNOSTIC",
                        "symbol": symbol,
                        "trace_id": trace_id,
                        "reason": "market_closed_no_runner_block",
                    },
                )

            # 🚨 RELAXED LATENCY GUARD: Polling APIs have natural latency.
            # We allow ticks up to 5 seconds old to ensure strategies evaluate.
            tick_latency_ms = tick_age * 1000.0
            if tick_latency_ms > 5000.0:
                skip_strategy = True

            # Stale tick threshold is centrally derived per-symbol and
            # market-session aware (utils.market_hours.stale_threshold_for_symbol).
            market_open_now = is_market_open_now()
            stale_threshold = stale_threshold_for_symbol(symbol, market_open_now)

            if tick_age > stale_threshold:
                if not market_open_now:
                    log_throttled(
                        self._logger,
                        f"stale_tick_offmarket:{symbol}",
                        f"OFFMARKET_STALE_TICK symbol={symbol} age_s={tick_age:.1f} "
                        f"threshold={stale_threshold:.1f}",
                        interval_sec=900.0,
                        level=logging.DEBUG,
                        extra={
                            "event": "OFFMARKET_STALE_TICK",
                            "symbol": symbol,
                            "age_s": tick_age,
                            "threshold_s": stale_threshold,
                        },
                    )
                else:
                    log_throttled(
                        self._logger,
                        f"stale_tick_{symbol}",
                        (
                            f"⏰ STALE TICK: {symbol} ({tick_age:.1f}s old, "
                            f"threshold={stale_threshold}s)"
                        ),
                        interval_sec=60.0,
                        level=logging.WARNING,
                    )
                skip_strategy = True

            # Volume validity check (relaxed warnings for REST mode)
            if volume < 0:
                log_throttled(
                    self._logger,
                    f"invalid_vol_{symbol}",
                    f"⚠️ Invalid volume ({volume}) for {symbol}, skipping",
                    interval_sec=60.0,
                    level=logging.WARNING,
                )
                return

            # =================================================================
            # PHASE 3: DIAGNOSTIC LOGGING
            # =================================================================

            phase = "phase3_diagnostics"
            # Log first tick at INFO, routine ticks at DEBUG.
            if symbol not in self._first_tick_logged_symbols:
                self._first_tick_logged_symbols.add(symbol)
                self._logger.info(
                    "RUNNER_TICK_ACCEPTED symbol=%s trace_id=%s tick_price=%.2f tick_age_s=%.3f volume=%s",
                    symbol,
                    trace_id,
                    price,
                    tick_age,
                    volume,
                    extra={
                        "event": "RUNNER_TICK_ACCEPTED",
                        "symbol": symbol,
                        "trace_id": trace_id,
                        "tick_price": price,
                        "tick_age_s": tick_age,
                        "volume": volume,
                        "first_tick": True,
                    },
                )
            elif self._should_log_throttled(
                f"runner_tick_accepted:{symbol}",
                self._tick_log_throttle_seconds,
            ):
                self._logger.debug(
                    "RUNNER_TICK_ACCEPTED symbol=%s trace_id=%s tick_price=%.2f tick_age_s=%.3f volume=%s",
                    symbol,
                    trace_id,
                    price,
                    tick_age,
                    volume,
                )

            # Grace period warmup logging
            startup_time = getattr(self, "_startup_timestamp", None)
            if startup_time is None:
                self._startup_timestamp = time.time()
                startup_time = self._startup_timestamp

            time_since_startup = time.time() - startup_time
            in_warmup = time_since_startup < 15  # Fast 15s warmup

            if in_warmup:
                log_throttled(
                    self._logger,
                    "warmup_period",
                    f"RUNNER_BOOT_GRACE: {15 - time_since_startup:.0f}s remaining before live evaluation allowed",
                    interval_sec=5.0,
                    level=logging.INFO,
                )
            elif is_live_mode and not bool(self._runtime_live_orders_armed):
                log_throttled(
                    self._logger,
                    "runner_post_grace_blocked",
                    "RUNNER_POST_GRACE_STILL_BLOCKED",
                    interval_sec=60.0,
                    level=logging.INFO,
                    extra={
                        "event": "RUNNER_POST_GRACE_STILL_BLOCKED",
                        "data_hard_ready": bool(self._runtime_data_hard_ready),
                        "evaluation_ready": bool(self._runtime_evaluation_ready),
                        "live_orders_armed": bool(self._runtime_live_orders_armed),
                        "reason": self._runtime_readiness_reason,
                    },
                )

            phase = "phase4_bar_build"
            # =================================================================
            # PHASE 4: BAR BUILDING (Always process, even during warmup)
            # =================================================================

            try:
                if is_live_mode:
                    # Entry evaluation coalesces ticks. Never manufacture
                    # production volume from only the sampled latest quote.
                    completed_bar = self._ingest_live_canonical_completed_bars(symbol)
                else:
                    builder = self._bar_builders.setdefault(
                        symbol, OneMinuteBarBuilder()
                    )
                    completed_bar = _update_runner_live_candle(
                        builder, symbol, float(price), volume, timestamp
                    )
                    if completed_bar is not None:
                        self._ingest_bar(symbol, completed_bar)
                if completed_bar is not None:
                    runner_history_count = len(
                        self._indicator_engine.get_history(symbol) or []
                    )
                    should_info_live_bar = (
                        symbol not in self._first_live_bar_logged_symbols
                    )
                    if should_info_live_bar:
                        self._first_live_bar_logged_symbols.add(symbol)
                    should_info_live_bar = (
                        should_info_live_bar
                        or self._should_log_throttled(
                            f"runner_live_bar_ingested:{symbol}",
                            self._bar_log_throttle_seconds,
                        )
                    )
                    if should_info_live_bar:
                        self._logger.debug(
                            "RUNNER_LIVE_BAR_INGESTED symbol=%s timestamp=%s open=%.4f high=%.4f low=%.4f close=%.4f volume=%s runner_history_count=%d candle_version=%d",
                            symbol,
                            completed_bar.timestamp.isoformat(),
                            completed_bar.open,
                            completed_bar.high,
                            completed_bar.low,
                            completed_bar.close,
                            completed_bar.volume,
                            runner_history_count,
                            int(self._candle_versions.get(symbol, 0)),
                            extra={
                                "event": "RUNNER_LIVE_BAR_INGESTED",
                                "symbol": symbol,
                                "timestamp": completed_bar.timestamp.isoformat(),
                                "open": completed_bar.open,
                                "high": completed_bar.high,
                                "low": completed_bar.low,
                                "close": completed_bar.close,
                                "volume": completed_bar.volume,
                                "runner_history_count": runner_history_count,
                                "candle_version": int(
                                    self._candle_versions.get(symbol, 0)
                                ),
                            },
                        )
                candle_count = len(self._indicator_engine.get_history(symbol) or [])
                should_log_bar_state = (
                    completed_bar is not None
                    or self._should_log_throttled(
                        f"runner_bar_state:{symbol}:c0:{candle_count == 0}",
                        self._bar_log_throttle_seconds,
                    )
                )
                if should_log_bar_state:
                    self._logger.debug(
                        "RUNNER_BAR_STATE symbol=%s trace_id=%s candle_count=%d required_candles=%d completed_bar=%s",
                        symbol,
                        trace_id,
                        candle_count,
                        self._required_candles,
                        completed_bar is not None,
                        extra={
                            "event": "RUNNER_BAR_STATE",
                            "symbol": symbol,
                            "trace_id": trace_id,
                            "candle_count": candle_count,
                            "required_candles": self._required_candles,
                            "completed_bar": completed_bar is not None,
                        },
                    )
                # NOTE: Do NOT return here when completed_bar is None.
                # The position manager (PHASE 5) must receive every tick to
                # track unrealised P&L and update stop-loss levels in real time.
                # Strategy evaluation is already guarded by the same-bar-skip
                # check in PHASE 9 so it still runs only once per completed bar.
            except ValueError as exc:
                if getattr(builder, "_last_error_ts", 0) < now.timestamp() - 60:
                    self._logger.warning(f"Bar update issue for {symbol}: {exc}")
                    builder._last_error_ts = now.timestamp()

            # =================================================================
            # PHASE 5: POSITION MANAGER UPDATE
            # =================================================================

            if hasattr(self._position_manager, "update_position_price"):
                try:
                    self._position_manager.update_position_price(symbol, price)
                except ValueError:
                    pass  # ✅ FIX: Ignore expected "No open position" errors
                except Exception as e:
                    LOGGER.error(f"Failed to update position price for {symbol}: {e}")

            # =================================================================
            # PHASE 6: Global readiness gate
            # =================================================================
            if self._runner_state != RunnerState.EXECUTION_ENABLED:
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase6",
                    reason="runner_not_execution_enabled",
                    allowed=False,
                    trace_id=trace_id,
                )
                return
            if not bool(self._runtime_startup_ready):
                now_mono = time_module.monotonic()
                if now_mono - float(self._startup_gate_last_log_ts) >= 5.0:
                    self._startup_gate_last_log_ts = now_mono
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase6",
                        reason=(
                            f"{self._runtime_readiness_reason or 'startup_pipeline_incomplete'} "
                            f"selected_ce={self._active_selected_ce} selected_pe={self._active_selected_pe} "
                            f"startup_ready={self._runtime_startup_ready} data_hard_ready={self._runtime_data_hard_ready} "
                            f"evaluation_ready={self._runtime_evaluation_ready} live_orders_armed={self._runtime_live_orders_armed} "
                            f"runner_state={self._runner_state}"
                        ),
                        allowed=False,
                        trace_id=trace_id,
                    )
                return

            # =================================================================
            # PHASE 7: STRATEGY PREPARATION
            # =================================================================
            # NOTE: in_warmup is intentionally NOT a return gate here.
            # Warmup blocks execution via RunnerState.EXECUTION_ENABLED (PHASE 6
            # already returns if _runner_state != EXECUTION_ENABLED).  Adding a
            # second warmup return in PHASE 7 meant that even after the 15-second
            # grace period expired the evaluation flow never restarted on the same
            # tick, because ticks arriving between seconds 0–15 set _startup_timestamp
            # and the next tick (after 15s) continued past the bar builder but then
            # returned here unconditionally.  Remove it entirely.
            if not self._validate_symbol_for_cycle(symbol):
                return

            with self._lock:
                if symbol not in self._active_symbols:
                    self._logger.debug(
                        "Symbol outside active universe",
                        extra={
                            "event": "symbol_outside_active_universe",
                            "symbol": symbol,
                            "reason": "symbol_not_tracked",
                        },
                    )
                    self._mark_symbol_unready(symbol, "universe_violation")
                    return

                state = self._symbol_state.get(symbol)
                if state is None or not state.active:
                    return

                # Use bar-close VWAP accumulators from _ingest_bar only to avoid tick noise.
                vwap_state = self._ensure_symbol_vwap_state(symbol, now)
                cum_vol = float(vwap_state.get("cum_vol", 0.0))
                if state.vwap is None and cum_vol > 0:
                    state.vwap = float(vwap_state.get("cum_pv", 0.0)) / cum_vol
                # ✅ FIX: DO NOT overwrite _last_cumulative_volume with the internal VWAP
                # accumulator (cum_vol = sum of bar deltas since session open).
                # _last_cumulative_volume must track the EXCHANGE's raw cumulative volume
                # so the delta computation in PHASE FIX S5 stays correct.
                # Overwriting it here with a different accumulator caused delta =
                # raw_exchange_vol - vwap_cum_vol → wrong huge delta → avg_volume = 1.357B.
                last_hydration_bar = self._last_readiness_update_by_symbol.get(symbol)
                if last_hydration_bar != self._last_bar_ts.get(symbol):
                    self._last_readiness_update_by_symbol[symbol] = (
                        self._last_bar_ts.get(symbol)
                    )
                    hydration_state = self._update_symbol_readiness(symbol)
                else:
                    hydration_state = self._symbol_states.get(
                        symbol, SymbolState.DISCOVERED
                    )

                min_bars_needed = self._required_candles or 20

                # BUG W2 FIX: Emit a one-shot INFO log the first time each symbol
                # passes the warmup gate so Railway logs clearly show the moment
                # strategies become active.  Without this, logs only show
                # "Indicators fully hydrated" (from app.py) but never confirm that
                # per-symbol evaluation has actually been unblocked.
                if symbol not in self._warmup_complete_logged:
                    try:
                        _wc_bars = len(self._indicator_engine.get_history(symbol) or [])
                    except Exception:
                        _wc_bars = 0
                    if _wc_bars >= min_bars_needed:
                        self._warmup_complete_logged.add(symbol)
                        self._logger.info(
                            "WARMUP_COMPLETE symbol=%s runner_bars=%d required_candles=%d",
                            symbol,
                            _wc_bars,
                            min_bars_needed,
                            extra={
                                "event": "WARMUP_COMPLETE",
                                "symbol": symbol,
                                "runner_bars": _wc_bars,
                                "required_candles": min_bars_needed,
                            },
                        )
                    elif self._should_log_throttled(
                        f"runner_warmup_pending:{symbol}",
                        self._bar_log_throttle_seconds,
                    ):
                        self._logger.info(
                            "RUNNER_WARMUP_PENDING",
                            extra={
                                "event": "RUNNER_WARMUP_PENDING",
                                "symbol": symbol,
                                "runner_bars": _wc_bars,
                                "required_candles": min_bars_needed,
                                "source": "live_tick_path",
                            },
                        )

                # Strategy evaluation is now purely event-driven.
                # ExecutionEngine handles any timing constraints.

                spot_tick = self._get_spot_tick()
                # BUG W2 FIX: Previous code had:
                #   if spot_tick is None: spot_stale = True
                #   spot_stale = False          ← unconditional overwrite — dead code
                #   if not spot_tick: spot_stale = True
                # The middle line always reset the flag, making the first branch useless.
                # Correct logic: stale if tick absent OR if timestamp is too old.
                spot_stale = not spot_tick
                spot_ts = None
                if spot_tick:
                    spot_ts = _extract_float(
                        spot_tick,
                        "received_at",
                        "wallclock",
                        "exchange_timestamp",
                        "timestamp",
                        "ts",
                        "ts_ms",
                        "last_trade_time",
                    )
                if spot_ts is not None and spot_ts > 1_000_000_000_000:
                    spot_ts = spot_ts / 1000.0
                spot_age = time.time() - float(spot_ts) if spot_ts is not None else None
                if spot_age is None and self._market_data is not None:
                    try:
                        since = self._market_data.time_since_last_tick("NSE:NIFTY")
                        if since is not None:
                            spot_age = float(since)
                    except Exception:
                        spot_age = None
                spot_max_age = float(
                    os.environ.get(
                        "RUNNER_INDEX_STALE_TICK_SECONDS",
                        str(self._index_stale_tick_seconds),
                    )
                )
                if spot_age is not None and spot_age > spot_max_age:
                    spot_stale = True

                if spot_stale:
                    log_throttled(
                        self._logger,
                        "spot_stale",
                        f"SPOT_STALE age_s={spot_age} threshold_s={spot_max_age}",
                        interval_sec=120.0,
                        level=logging.WARNING,
                    )
                    if not self._spot_stale_flag:
                        self._spot_stale_flag = True
                else:
                    if self._spot_stale_flag:
                        self._spot_stale_flag = False
                        self._logger.info("SPOT_RECOVERED")

                # =============================================================
                # PHASE 8: TICK STATE
                # =============================================================
                # Entry generation is intentionally centralized in StrategyManager.
                # Runner owns readiness, execution validation and order lifecycle only.
                state.last_tick = dict(tick)

            # =================================================================
            # PHASE 9: SIGNAL SELECTION & STRATEGY MANAGER EVALUATION
            # =================================================================

            route = self._entry_evaluation_route(symbol)
            if route == EntryEvaluationRoute.CONTEXT_ONLY:
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="symbol_role_context_only",
                    allowed=False,
                    trace_id=trace_id,
                    symbol_roles=sorted(self._roles_for_symbol(symbol)),
                    evaluation_route=route.value,
                )
                return
            if route == EntryEvaluationRoute.POSITION_MANAGEMENT:
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="position_management_route_no_new_entry",
                    allowed=False,
                    trace_id=trace_id,
                    symbol_roles=sorted(self._roles_for_symbol(symbol)),
                    evaluation_route=route.value,
                )
                return
            if route == EntryEvaluationRoute.OPTION_CANDIDATE:
                activation = self._live_symbol_activation(symbol)
                if not activation.executable:
                    log_throttled(
                        self._logger,
                        f"live_symbol_pending_activation:{symbol}",
                        "LIVE_SYMBOL_ACTIVATION symbol=%s token=%s executable=%s blockers=%s",
                        activation.symbol,
                        activation.token,
                        activation.executable,
                        list(activation.blockers),
                        interval_sec=30.0,
                        level=logging.INFO,
                        extra={
                            "event": "LIVE_SYMBOL_ACTIVATION",
                            "symbol": activation.symbol,
                            "token": activation.token,
                            "history_ready": activation.history_ready,
                            "mdm_tracked": activation.mdm_tracked,
                            "subscription_requested": activation.subscription_requested,
                            "subscription_confirmed": activation.subscription_confirmed,
                            "current_generation_tick_received": activation.current_generation_tick_received,
                            "runner_delivery_ready": activation.runner_delivery_ready,
                            "executable": activation.executable,
                            "blockers": list(activation.blockers),
                        },
                    )
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase9",
                        reason="live_symbol_pending_activation",
                        allowed=False,
                        trace_id=trace_id,
                        blockers=list(activation.blockers),
                        evaluation_route=route.value,
                    )
                    return

            self._eval_counter = getattr(self, "_eval_counter", 0) + 1
            self._phase9_eval_counter = getattr(self, "_phase9_eval_counter", 0) + 1
            phase = "phase9_strategy_manager"
            # Visible INFO trace so Railway logs confirm PHASE 9 is reached
            log_throttled(
                self._logger,
                f"phase9_entry_{symbol}",
                f"🔍 PHASE9 ENTERED: {symbol} | price={price:.2f} | "
                f"skip={skip_strategy} | runner={self._runner_state}",
                interval_sec=60.0,
                level=logging.DEBUG,
            )

            self._last_global_eval_ts = time.monotonic()
            signal = None
            upstream_version = int(
                tick.get("candle_version")
                or tick.get("version")
                or tick.get("data_version")
                or 0
            )
            if upstream_version > int(self._candle_versions.get(symbol, 0)):
                self._candle_versions[symbol] = upstream_version
            current_version = int(self._candle_versions.get(symbol, 0))
            last_version = int(self._last_strategy_versions.get(symbol, 0))
            candle_count = len(self._indicator_engine.get_history(symbol) or [])
            same_bar_eval_allowed = False
            pending_same_bar_eval_ts = 0.0
            pending_eval_bar_ts = None
            first_hydrated_eval = (
                candle_count > 0
                and symbol not in self._symbol_has_completed_strategy_eval
            )
            if current_version <= last_version and not first_hydrated_eval:
                now_eval_ts = time_module.time()
                same_bar_eval_reason = self._same_bar_eval_reason(
                    symbol=symbol,
                    price=float(price),
                    tick=tick,
                    candle_count=candle_count,
                    now_ts=now_eval_ts,
                    volume_delta=volume,
                )
                if same_bar_eval_reason:
                    same_bar_eval_allowed = True
                    pending_same_bar_eval_ts = now_eval_ts
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase9",
                        reason=same_bar_eval_reason,
                        allowed=True,
                        trace_id=trace_id,
                        current_version=current_version,
                        last_version=last_version,
                        price=price,
                    )
                else:
                    same_bar_block_reason = (
                        self._last_same_bar_eval_block_reason_by_symbol.get(symbol)
                    )
                    same_bar_block_detail = (
                        self._last_same_bar_eval_block_detail_by_symbol.get(symbol, {})
                    )
                    if self._should_log_throttled(
                        f"strategy_eval_skipped_same_bar:{symbol}",
                        float(
                            os.getenv("RUNNER_SAME_BAR_SKIP_LOG_SECONDS", "30") or "30"
                        ),
                    ):
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9",
                            reason="strategy_eval_skipped_same_bar",
                            allowed=False,
                            trace_id=trace_id,
                            current_version=current_version,
                            last_version=last_version,
                            price=price,
                            same_bar_block_reason=same_bar_block_reason,
                            same_bar_block_detail=same_bar_block_detail,
                            active_selected_ce=self._active_selected_ce,
                            active_selected_pe=self._active_selected_pe,
                            intrabar_selected_seconds=os.getenv(
                                "RUNNER_INTRABAR_EVAL_SELECTED_SECONDS", "10"
                            ),
                            intrabar_non_selected_seconds=os.getenv(
                                "RUNNER_INTRABAR_EVAL_NON_SELECTED_SECONDS", "60"
                            ),
                        )
                    return
            elif first_hydrated_eval:
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="initial_hydrated_eval",
                    allowed=True,
                    trace_id=trace_id,
                    current_version=current_version,
                    last_version=last_version,
                    price=price,
                )
            else:
                self._logger.info(
                    "RUNNER_EVAL_DECISION",
                    extra={
                        "event": "RUNNER_EVAL_DECISION",
                        "symbol": symbol,
                        "trace_id": trace_id,
                        "allowed": True,
                        "reason": "new_bar_version",
                        "current_version": current_version,
                        "last_version": last_version,
                        "runner_history_count": candle_count,
                        "required_candles": self._required_candles,
                        "tick_price": price,
                    },
                )
            if is_live_mode and not bool(self._runtime_data_hard_ready):
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason=str(
                        self._runtime_readiness_reason or "runtime_data_not_ready"
                    ),
                    allowed=False,
                    trace_id=trace_id,
                )
                return
            upper_symbol = symbol.upper()
            is_index_symbol = (
                upper_symbol.startswith("NSE:")
                and "NIFTY" in upper_symbol
                and "CE" not in upper_symbol
                and "PE" not in upper_symbol
                and "FUT" not in upper_symbol
            )

            symbol_rate_until = float(
                self._rate_limit_backoff_until_by_symbol.get(symbol, 0.0)
            )
            now_ts = time_module.time()
            if symbol_rate_until and now_ts < symbol_rate_until:
                self._warn_symbol_gate(
                    "rate_limit_breach",
                    symbol,
                    "Symbol temporarily throttled after broker rate-limit signal",
                    reason="symbol_rate_limit_backoff_active",
                    remaining_s=max(0.0, symbol_rate_until - now_ts),
                )
                self._mark_symbol_unready(symbol, "rate_limit_breach")
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="symbol_rate_limit_backoff_active",
                    allowed=False,
                    trace_id=trace_id,
                    remaining_s=max(0.0, symbol_rate_until - now_ts),
                )
                return

            backoff_until = float(getattr(self, "_data_freshness_backoff_until", 0.0))
            if (
                self._should_enforce_freshness_backoff()
                and backoff_until
                and time_module.time() < backoff_until
            ):
                remaining = max(0.0, backoff_until - time_module.time())
                log_throttled(
                    self._logger,
                    f"freshness_backoff_{symbol}",
                    f"⏰ Freshness backoff: {symbol} remaining={remaining:.1f}s "
                    f"detail={getattr(self,'_data_freshness_backoff_detail',None)}",
                    interval_sec=60.0,
                    level=logging.WARNING,
                )
                self._emit_runner_eval_decision(
                    symbol=symbol,
                    stage="phase9",
                    reason="data_freshness_backoff_active",
                    allowed=False,
                    trace_id=trace_id,
                    remaining_s=remaining,
                    backoff_until=backoff_until,
                )
                return

            current_state = SymbolState.DEGRADED
            if state.active:
                ready_state = SymbolState.READY
                current_state = ready_state

            if signal is None and self._required_candles:
                should_evaluate = False
                phase = self._data_phase.get(symbol, "HYDRATION")
                if phase != "LIVE" and not (
                    # Activation was already proven fresh, hydrated and
                    # subscribed above; it is a live quote, not polling fallback.
                    route == EntryEvaluationRoute.OPTION_CANDIDATE
                    and self._is_selected_option_symbol(symbol)
                ):
                    fallback_enabled = bool(
                        getattr(self, "_fallback_enabled", False)
                        or getattr(self, "_allow_polling_fallback", True)
                    )
                    if not fallback_enabled:
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9",
                            reason="non_live_phase_and_fallback_disabled",
                            allowed=False,
                            trace_id=trace_id,
                        )
                        return
                    if not self._symbol_history.get(symbol):
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9",
                            reason="non_live_phase_and_empty_symbol_history",
                            allowed=False,
                            trace_id=trace_id,
                        )
                        return
                with self._lock:
                    state = self._symbol_state.get(symbol)
                    if state:
                        last_eval = getattr(state, "_last_strategy_eval", None)
                        last_bar_ts = self._last_bar_ts.get(symbol)
                        if last_bar_ts is None:
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="bar_ts_missing_waiting_for_closed_candle",
                                allowed=False,
                                trace_id=trace_id,
                            )
                            return
                        # ✅ FIX K: Same-bar-skip for options with no live bars.
                        # When _symbol_history is empty (no live bars ever completed),
                        # _last_bar_ts[symbol] is the last HYDRATION bar timestamp —
                        # a static value that never advances.  Using it for the same-bar-skip
                        # comparison means after the FIRST evaluation, state._last_eval_bar_ts
                        # equals last_bar_ts PERMANENTLY, blocking every subsequent evaluation.
                        # Fix: when no live bars, use current-minute-bucket as the effective
                        # bar_ts (mirrors the PHASE 7 same-bar-skip logic exactly).
                        _has_live_bars_p9 = bool(self._symbol_history.get(symbol))
                        _effective_last_bar_ts = last_bar_ts
                        if not _has_live_bars_p9 and last_bar_ts is not None:
                            _now_bucket = time_module.time()
                            _bucket_ts = _now_bucket - (_now_bucket % 60)
                            _effective_last_bar_ts = datetime.fromtimestamp(
                                _bucket_ts, tz=timezone.utc
                            )
                        disable_same_bar_skip = phase != "LIVE"
                        if (
                            not first_hydrated_eval
                            and not same_bar_eval_allowed
                            and not disable_same_bar_skip
                            and _effective_last_bar_ts
                            and state._last_eval_bar_ts
                        ):
                            if _effective_last_bar_ts <= state._last_eval_bar_ts:
                                logged_map = getattr(
                                    self, "_same_bar_skip_logged", None
                                )
                                if logged_map is None:
                                    logged_map = {}
                                    self._same_bar_skip_logged = logged_map
                                extra_payload = {
                                    "event": "strategy_eval_skipped_same_bar",
                                    "symbol": symbol,
                                    "bar_ts": _effective_last_bar_ts.isoformat(),
                                }
                                if logged_map.get(symbol) != _effective_last_bar_ts:
                                    logged_map[symbol] = _effective_last_bar_ts
                                    self._logger.debug(
                                        "Condition met: strategy_eval_skipped_same_bar",
                                        extra=extra_payload,
                                    )
                                if self._should_log_throttled(
                                    f"strategy_eval_skipped_same_bar:{symbol}",
                                    float(
                                        os.getenv(
                                            "RUNNER_SAME_BAR_SKIP_LOG_SECONDS", "30"
                                        )
                                        or "30"
                                    ),
                                ):
                                    same_bar_block_reason = self._last_same_bar_eval_block_reason_by_symbol.get(
                                        symbol
                                    )
                                    same_bar_block_detail = self._last_same_bar_eval_block_detail_by_symbol.get(
                                        symbol, {}
                                    )
                                    self._emit_runner_eval_decision(
                                        symbol=symbol,
                                        stage="phase9",
                                        reason="strategy_eval_skipped_same_bar",
                                        allowed=False,
                                        trace_id=trace_id,
                                        effective_bar_ts=_effective_last_bar_ts.isoformat(),
                                        same_bar_block_reason=same_bar_block_reason,
                                        same_bar_block_detail=same_bar_block_detail,
                                        active_selected_ce=self._active_selected_ce,
                                        active_selected_pe=self._active_selected_pe,
                                        intrabar_selected_seconds=os.getenv(
                                            "RUNNER_INTRABAR_EVAL_SELECTED_SECONDS",
                                            "10",
                                        ),
                                        intrabar_non_selected_seconds=os.getenv(
                                            "RUNNER_INTRABAR_EVAL_NON_SELECTED_SECONDS",
                                            "60",
                                        ),
                                    )
                                return
                        if last_bar_ts:
                            bar_age = (now - last_bar_ts).total_seconds()
                            # ✅ FIX E: Raise stale-bar threshold for options/futures.
                            # Options tick once per ~13 min; bar_builder needs 2 different
                            # BUG W1 FIX: Use _live_bar_seen (populated on first live
                            # bar, never during backfill) instead of _symbol_history
                            # (populated during hydration with OLD bars).  Before this
                            # fix: _symbol_history always non-empty at startup →
                            # has_live_bars=True → bar_age=(18h hydration age) >> threshold
                            # → stale-bar gate fires on the VERY FIRST tick → PHASE-7
                            # same-bar-skip (already set) locks all subsequent ticks →
                            # zero strategy evaluations until first live bar closes.
                            has_live_bars = symbol in self._live_bar_seen
                            _is_nfo = any(x in symbol for x in ("CE", "PE", "FUT"))
                            _stale_bar_max = 900.0 if _is_nfo else 180.0
                            if has_live_bars and bar_age > _stale_bar_max:
                                log_throttled(
                                    self._logger,
                                    f"strategy_eval_stale_bar_{symbol}",
                                    "Condition met: strategy_eval_stale_bar",
                                    interval_sec=300.0,
                                    level=logging.WARNING,
                                    extra={
                                        "event": "strategy_eval_stale_bar",
                                        "symbol": symbol,
                                        "bar_age_s": bar_age,
                                        "bar_ts": last_bar_ts.isoformat(),
                                    },
                                )
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9",
                                    reason="strategy_eval_stale_bar",
                                    allowed=False,
                                    trace_id=trace_id,
                                    bar_age_s=bar_age,
                                    stale_bar_threshold_s=_stale_bar_max,
                                )
                                return
                        # Frequency limit moved to ExecutionEngine
                        state._last_strategy_eval = now
                        pending_eval_bar_ts = _effective_last_bar_ts
                        should_evaluate = True

                if should_evaluate:
                    if not self._strategy_evaluation_allowed(symbol, trace_id):
                        return
                    if self._is_tradable_symbol(symbol):
                        # This early gate concerns contract membership only.
                        # Direction is resolved below from current underlying
                        # snapshots, never from a previous option evaluation.
                        (
                            selected_only_ok,
                            selected_only_reason,
                            selected_only_details,
                        ) = self._live_entry_candidate_eligibility(symbol)
                        if (
                            _env_flag("LIVE_ENTRY_SELECTED_ONLY", False)
                            and not selected_only_ok
                        ):
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason=selected_only_reason,
                                allowed=False,
                                trace_id=trace_id,
                                **selected_only_details,
                            )
                            self._logger.info(
                                "RUNNER_EVAL_SKIPPED_NON_EXECUTABLE_CANDIDATE symbol=%s reason=%s trace_id=%s",
                                symbol,
                                selected_only_reason,
                                trace_id,
                                extra={
                                    "event": "RUNNER_EVAL_SKIPPED_NON_EXECUTABLE_CANDIDATE",
                                    "symbol": symbol,
                                    "reason": selected_only_reason,
                                    "trace_id": trace_id,
                                    **selected_only_details,
                                },
                            )
                            return
                    log_throttled(
                        self._logger,
                        f"strategy_evaluation_triggered:{symbol}",
                        "Strategy evaluation triggered",
                        interval_sec=self._eval_log_throttle_seconds,
                        level=logging.DEBUG,
                        extra={
                            "event": "strategy_evaluation_triggered",
                            "symbol": symbol,
                        },
                    )
                    # ✅ DIAGNOSTIC LOG: Confirm evaluation is happening
                    log_throttled(
                        self._logger,
                        f"strategy_eval_{symbol}",
                        f"🎯 EVALUATING STRATEGIES: {symbol} | min_bars={self._required_candles}",
                        interval_sec=60.0,
                        level=logging.DEBUG,
                    )
                    # ✅ DIAGNOSTIC LOG: Confirm indicators are ready
                    log_throttled(
                        self._logger,
                        f"indicators_ready_{symbol}",
                        f"✅ INDICATORS READY: {symbol} | Calling StrategyManager...",
                        interval_sec=60.0,
                        level=logging.DEBUG,
                    )
                    if (
                        self._market_data is not None
                        and hasattr(self._market_data, "is_data_stale")
                        and self._market_data.is_data_stale()
                    ):
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9",
                            reason="market_data_global_stale_diagnostic",
                            allowed=True,
                            trace_id=trace_id,
                        )

                    mdm_last_tick = getattr(
                        self._market_data, "_last_tick_time", {}
                    ).get(symbol)
                    _stale_thresh = self._stale_tick_threshold_for_symbol(symbol)
                    if (
                        isinstance(mdm_last_tick, (int, float))
                        and time.time() - float(mdm_last_tick) > _stale_thresh
                    ):
                        _mdm_age = time.time() - float(mdm_last_tick)
                        upper_symbol = symbol.upper()
                        if upper_symbol in {
                            "NSE:NIFTY",
                            "NIFTY",
                            "NSE:NIFTY 50",
                            "NIFTY 50",
                        }:
                            fallback_ltp = None
                            if self._market_data is not None and hasattr(
                                self._market_data, "get_ltp"
                            ):
                                try:
                                    fallback_ltp = self._market_data.get_ltp(symbol)
                                except Exception:
                                    fallback_ltp = None
                            log_throttled(
                                self._logger,
                                f"stale_mdm_tick_{symbol}",
                                f"Stale MDM tick for {symbol} age={_mdm_age:.1f}s; using fallback and continuing",
                                interval_sec=60.0,
                                level=logging.WARNING,
                            )
                            if fallback_ltp and fallback_ltp > 0:
                                self._logger.info(
                                    "MDM_REST_FALLBACK_USED symbol=%s reason=stale_ws_tick",
                                    symbol,
                                    extra={
                                        "event": "MDM_REST_FALLBACK_USED",
                                        "symbol": symbol,
                                        "reason": "stale_ws_tick",
                                    },
                                )
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="stale_mdm_tick_index_fallback",
                                allowed=True,
                                trace_id=trace_id,
                                mdm_tick_age_s=_mdm_age,
                                stale_tick_threshold_s=_stale_thresh,
                            )
                        else:
                            log_throttled(
                                self._logger,
                                f"stale_mdm_tick_{symbol}",
                                f"Stale MDM tick — skipping: {symbol} age={_mdm_age:.1f}s",
                                interval_sec=60.0,
                                level=logging.WARNING,
                            )
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="stale_mdm_tick",
                                allowed=False,
                                trace_id=trace_id,
                                mdm_tick_age_s=_mdm_age,
                                stale_tick_threshold_s=_stale_thresh,
                            )
                            return
                    # ── EARLY MARKET-CLOSED PRE-GATE ──────────────────────────────
                    # Check market state BEFORE logging evaluation_entered so we never
                    # emit allowed=True followed immediately by allowed=False reason=market_closed.
                    _pregate_symbol_role = self._symbol_role_for_runner(symbol)
                    _pregate_market_open = True
                    try:
                        _pregate_market_open = get_market_state() == MarketState.OPEN
                    except Exception:
                        _pregate_market_open = True
                    if not _pregate_market_open:
                        if _pregate_symbol_role in {
                            "spot_context",
                            "futures_context",
                        } and not _env_bool(
                            "ALLOW_OFFMARKET_CONTEXT_DIAGNOSTICS", False
                        ):
                            if self._should_log_throttled(
                                f"pregate_market_closed:{symbol}:context", 60.0
                            ):
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9_pregate",
                                    reason="context_diagnostic_only_market_closed",
                                    allowed=False,
                                    trace_id=trace_id,
                                    symbol_role=_pregate_symbol_role,
                                )
                            return
                        if _pregate_symbol_role == "tradable_option":
                            if self._should_log_throttled(
                                f"pregate_market_closed:{symbol}", 60.0
                            ):
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9_pregate",
                                    reason="market_closed",
                                    allowed=False,
                                    trace_id=trace_id,
                                )
                            # Periodic summary: count suppressed per-symbol market_closed skips.
                            _mc_counts = getattr(
                                self, "_market_closed_skip_counts", None
                            )
                            if _mc_counts is None:
                                self._market_closed_skip_counts: dict[str, int] = {}
                                _mc_counts = self._market_closed_skip_counts
                            _mc_counts[symbol] = _mc_counts.get(symbol, 0) + 1
                            if self._should_log_throttled(
                                "market_closed_skip_summary", 60.0
                            ):
                                total = sum(_mc_counts.values())
                                self._logger.info(
                                    "RUNNER_EVAL_SKIP_SUMMARY reason=market_closed symbols=%d suppressed=%d",
                                    len(_mc_counts),
                                    total,
                                    extra={
                                        "event": "RUNNER_EVAL_SKIP_SUMMARY",
                                        "reason": "market_closed",
                                        "symbols": len(_mc_counts),
                                        "suppressed": total,
                                    },
                                )
                                _mc_counts.clear()
                            return
                    (
                        _same_bar_pregate_skip,
                        _same_bar_pregate_reason,
                        _same_bar_pregate_details,
                    ) = self._should_skip_symbol_eval(
                        symbol,
                        tick,
                        bar_key=pending_eval_bar_ts
                        or self._current_eval_bar_key(symbol, tick),
                    )
                    if _same_bar_pregate_skip:
                        self._log_eval_pregate_skip(
                            symbol, _same_bar_pregate_reason, _same_bar_pregate_details
                        )
                        self._emit_runner_eval_decision(
                            symbol=symbol,
                            stage="phase9_pregate",
                            reason=_same_bar_pregate_reason,
                            allowed=False,
                            trace_id=trace_id,
                            **_same_bar_pregate_details,
                        )
                        return
                    # ── OPTION PRE-GATES ───────────────────────────────────────────
                    # For option symbols, validate quote quality before calling strategy
                    # evaluator. These gates only skip evaluation — they do NOT affect
                    # subscriptions, hydration, DataHub updates, or the active basket.
                    _is_option_pregate = _pregate_symbol_role == "tradable_option"
                    if _is_option_pregate and _env_bool(
                        "SKIP_LOW_PREMIUM_OPTION_EVAL", True
                    ):
                        # Guard: price may be None, non-numeric, or <=0 — never raise from pregate.
                        _pregate_ltp: float | None = None
                        try:
                            _pregate_ltp = float(price) if price is not None else None
                        except (TypeError, ValueError):
                            _pregate_ltp = None
                        if _pregate_ltp is None or _pregate_ltp <= 0:
                            if self._should_log_throttled(
                                f"pregate_missing_price:{symbol}", 60.0
                            ):
                                self._logger.info(
                                    "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_premium_missing_or_invalid ltp=%s",
                                    symbol,
                                    price,
                                    extra={
                                        "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                        "symbol": symbol,
                                        "reason": "option_premium_missing_or_invalid",
                                        "ltp": price,
                                    },
                                )
                            return
                        # EVALUATION policy: what the strategy layer may look
                        # at. Deliberately no stricter than the execution
                        # floor enforced by TradeCandidateSelector.
                        _min_premium = resolve_entry_policy().evaluation_min_premium
                        if _pregate_ltp < _min_premium:
                            if self._should_log_throttled(
                                f"pregate_low_premium:{symbol}", 60.0
                            ):
                                self._logger.info(
                                    "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_premium_below_min ltp=%s min_premium=%s",
                                    symbol,
                                    _pregate_ltp,
                                    _min_premium,
                                    extra={
                                        "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                        "symbol": symbol,
                                        "reason": "option_premium_below_min",
                                        "ltp": _pregate_ltp,
                                        "min_premium": _min_premium,
                                    },
                                )
                            return
                    if _is_option_pregate and _env_bool(
                        "REQUIRE_BID_ASK_FOR_OPTION_EVAL", True
                    ):
                        # Use the canonical execution-readiness quote resolver for consistency with
                        # live readiness checks — same source, same bid/ask/spread extraction.
                        _pregate_quote = self._get_cached_quote_for_live_entry(symbol)
                        _pg_bid, _pg_ask, _, _ = (
                            _resolve_quote_bid_ask_spread(_pregate_quote)
                            if _pregate_quote
                            else (None, None, None, "missing")
                        )
                        if (
                            _pg_bid is None
                            or _pg_ask is None
                            or _pg_bid <= 0
                            or _pg_ask <= 0
                        ):
                            if self._should_log_throttled(
                                f"pregate_no_bid_ask:{symbol}", 60.0
                            ):
                                self._logger.info(
                                    "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_bid_ask_missing_or_invalid bid=%s ask=%s",
                                    symbol,
                                    _pg_bid,
                                    _pg_ask,
                                    extra={
                                        "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                        "symbol": symbol,
                                        "reason": "option_bid_ask_missing_or_invalid",
                                        "bid": _pg_bid,
                                        "ask": _pg_ask,
                                    },
                                )
                            return
                        if _pg_ask < _pg_bid:
                            if self._should_log_throttled(
                                f"pregate_inverted_spread:{symbol}", 60.0
                            ):
                                self._logger.info(
                                    "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_bid_ask_missing_or_invalid bid=%s ask=%s",
                                    symbol,
                                    _pg_bid,
                                    _pg_ask,
                                    extra={
                                        "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                        "symbol": symbol,
                                        "reason": "option_bid_ask_missing_or_invalid",
                                        "bid": _pg_bid,
                                        "ask": _pg_ask,
                                    },
                                )
                            return
                        if _env_bool("SKIP_WIDE_SPREAD_OPTION_EVAL", True):
                            _pg_spread = _pg_ask - _pg_bid
                            _pg_mid = (_pg_bid + _pg_ask) / 2.0
                            # EVALUATION policy: never tighter than the
                            # execution cap, so a contract cannot pass
                            # execution without having been evaluated.
                            _max_spread_pct = (
                                resolve_entry_policy().evaluation_max_spread_pct
                            )
                            if (
                                _pg_mid > 0
                                and (_pg_spread / _pg_mid) * 100.0 > _max_spread_pct
                            ):
                                if self._should_log_throttled(
                                    f"pregate_wide_spread:{symbol}", 60.0
                                ):
                                    self._logger.info(
                                        "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_spread_too_wide spread_pct=%.2f max_pct=%s",
                                        symbol,
                                        (_pg_spread / _pg_mid) * 100.0,
                                        _max_spread_pct,
                                        extra={
                                            "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                            "symbol": symbol,
                                            "reason": "option_spread_too_wide",
                                            "spread_pct": round(
                                                (_pg_spread / _pg_mid) * 100.0, 2
                                            ),
                                            "max_spread_pct": _max_spread_pct,
                                        },
                                    )
                                return
                            _max_spread_abs = os.getenv(
                                "MAX_OPTION_SPREAD_ABS_FOR_EVAL"
                            )
                            if _max_spread_abs:
                                _max_spread_abs_f = float(_max_spread_abs)
                                if (
                                    _max_spread_abs_f > 0
                                    and _pg_spread > _max_spread_abs_f
                                ):
                                    if self._should_log_throttled(
                                        f"pregate_wide_spread_abs:{symbol}", 60.0
                                    ):
                                        self._logger.info(
                                            "RUNNER_EVAL_PREGATE_SKIPPED symbol=%s reason=option_spread_abs_too_wide spread=%s max=%s",
                                            symbol,
                                            _pg_spread,
                                            _max_spread_abs_f,
                                            extra={
                                                "event": "RUNNER_EVAL_PREGATE_SKIPPED",
                                                "symbol": symbol,
                                                "reason": "option_spread_abs_too_wide",
                                                "spread": _pg_spread,
                                                "max_spread_abs": _max_spread_abs_f,
                                            },
                                        )
                                    return
                    # Only an admitted option evaluation needs both underlying
                    # snapshots refreshed. Same-bar/quote vetoes already returned;
                    # the completed-context generation retry remains unchanged.
                    if _is_option_pregate:
                        self._refresh_underlying_context_snapshots(trace_id=trace_id)
                    self._mark_symbol_eval_allowed(
                        symbol,
                        bar_key=(
                            _same_bar_pregate_details.get("bar_key")
                            if isinstance(_same_bar_pregate_details, Mapping)
                            else None
                        ),
                        tick=tick,
                    )
                    # ── END PRE-GATES ──────────────────────────────────────────────
                    self._last_global_eval_ts = time.monotonic()
                    self._logger.debug(
                        "strategy_evaluation_start",
                        extra={
                            "event": "strategy_evaluation_start",
                            "symbol": symbol,
                            "price": price,
                            "state": current_state.value,
                        },
                    )
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase9",
                        reason="evaluation_entered",
                        allowed=True,
                        trace_id=trace_id,
                        price=price,
                    )
                    try:
                        indicators_ctx = self._indicator_engine.get_indicators(symbol)
                        selection = self._current_active_contract_selection()
                        selected_ce = selection.selected_ce or getattr(
                            self, "_active_selected_ce", None
                        )
                        selected_pe = selection.selected_pe or getattr(
                            self, "_active_selected_pe", None
                        )
                        atm_strike = selection.atm_strike or getattr(
                            self, "_active_atm_strike", None
                        )
                        symbol_strike = self._extract_strike_from_symbol(symbol)
                        normalized_symbol = normalize_symbol(symbol)
                        selected_set = {
                            normalize_symbol(item)
                            for item in [selected_ce, selected_pe]
                            if item
                        }
                        runtime_ctx: dict[str, Any] = {
                            "selected_ce": selected_ce,
                            "selected_pe": selected_pe,
                            "atm_strike": atm_strike,
                            "is_selected_option": normalized_symbol in selected_set,
                        }
                        option_side = None
                        symbol_upper = normalized_symbol.upper()
                        if symbol_upper.endswith("CE"):
                            option_side = "CE"
                        elif symbol_upper.endswith("PE"):
                            option_side = "PE"
                        if option_side:
                            runtime_ctx.setdefault("contract_side", option_side)
                            runtime_ctx.setdefault("option_contract_side", option_side)
                        context_ctx = self._underlying_context_from_strategy_manager()
                        if context_ctx:
                            runtime_ctx.update(context_ctx)
                        live_direction_mode = (
                            str(os.getenv("EXECUTION_MODE", "SHADOW")).strip().upper()
                            == "LIVE"
                        )
                        if live_direction_mode and not context_ctx:
                            # No authoritative snapshots: evict any prior
                            # indicator direction before live arbitration.
                            runtime_ctx.update(
                                direction_bias=None,
                                underlying_direction_bias=None,
                                underlying_direction_confidence=None,
                                context_fresh=False,
                            )
                        existing_bias = (
                            runtime_ctx.get("direction_bias")
                            or runtime_ctx.get("underlying_direction_bias")
                        )
                        # In LIVE mode only the current, timestamp-checked
                        # spot/futures snapshots may authorize direction.
                        # An older option indicator or prior runner bias can
                        # otherwise resurrect a CE/PE vote after the current
                        # authorities turn neutral or disagree.
                        if not existing_bias and not live_direction_mode:
                            existing_bias = (
                                indicators_ctx.get("direction_bias")
                                or indicators_ctx.get("underlying_direction_bias")
                                or getattr(self, "_latest_direction_bias", None)
                            )
                        if str(existing_bias or "").upper() in {"CE", "PE"}:
                            runtime_ctx["direction_bias"] = str(existing_bias).upper()
                            runtime_ctx["underlying_direction_bias"] = str(
                                existing_bias
                            ).upper()
                        if symbol_strike is not None and atm_strike is not None:
                            runtime_ctx["strike_distance_from_atm"] = abs(
                                float(symbol_strike) - float(atm_strike)
                            )
                        runtime_ctx["active_selected_ce"] = selected_ce
                        runtime_ctx["active_selected_pe"] = selected_pe
                        runtime_ctx["active_option_count"] = len(
                            getattr(self, "_active_option_symbols", []) or []
                        )
                        if runtime_ctx.get("strike_distance_from_atm") is None:
                            same_side_selected = (
                                selected_ce
                                if option_side == "CE"
                                else selected_pe if option_side == "PE" else None
                            )
                            selected_strike = (
                                self._extract_strike_from_symbol(same_side_selected)
                                if same_side_selected
                                else None
                            )
                            if (
                                symbol_strike is not None
                                and selected_strike is not None
                            ):
                                runtime_ctx["strike_distance_from_atm"] = abs(
                                    float(symbol_strike) - float(selected_strike)
                                )
                        quote_payload = (
                            self.get_quote(symbol) if hasattr(self, "get_quote") else {}
                        )
                        quote_map = (
                            dict(quote_payload)
                            if isinstance(quote_payload, Mapping)
                            else {}
                        )
                        last_tick_store = getattr(self, "_last_tick", None)
                        if isinstance(last_tick_store, Mapping):
                            tick_map = dict(
                                last_tick_store.get(symbol)
                                or last_tick_store.get(normalized_symbol)
                                or {}
                            )
                        else:
                            tick_map = {}
                        # DataHub delegates to the canonical MDM quote. An
                        # explicit empty/negative current book must not revive
                        # a cached runner tick's older depth.
                        quote_quality_source = quote_map or tick_map
                        depth_source = (
                            quote_map
                            if "depth" in quote_map
                            or isinstance(quote_map.get("depth_available"), bool)
                            or isinstance(quote_map.get("quote_depth_valid"), bool)
                            else tick_map
                        )
                        depth_payload = depth_source.get("depth")
                        bid = (
                            quote_map.get("bid")
                            or quote_map.get("best_bid")
                            or tick_map.get("bid")
                            or tick_map.get("best_bid")
                        )
                        ask = (
                            quote_map.get("ask")
                            or quote_map.get("best_ask")
                            or tick_map.get("ask")
                            or tick_map.get("best_ask")
                        )
                        bid_f = _extract_float({"value": bid}, "value")
                        ask_f = _extract_float({"value": ask}, "value")
                        bid_qty = (
                            quote_map.get("bid_qty")
                            or tick_map.get("bid_qty")
                            or quote_map.get("buy_qty")
                            or tick_map.get("buy_qty")
                        )
                        ask_qty = (
                            quote_map.get("ask_qty")
                            or tick_map.get("ask_qty")
                            or quote_map.get("sell_qty")
                            or tick_map.get("sell_qty")
                        )
                        spread = quote_map.get("spread")
                        mid = quote_map.get("mid")
                        if (
                            spread in (None, "")
                            and bid_f is not None
                            and ask_f is not None
                        ):
                            spread = ask_f - bid_f
                        if (
                            mid in (None, "")
                            and bid_f is not None
                            and ask_f is not None
                        ):
                            mid = (ask_f + bid_f) / 2.0
                        spread_pct = quote_map.get("spread_pct")
                        if (
                            spread_pct in (None, "")
                            and spread not in (None, "")
                            and mid not in (None, "", 0)
                        ):
                            spread_f = _extract_float({"value": spread}, "value")
                            mid_f = _extract_float({"value": mid}, "value")
                            if spread_f is not None and mid_f not in (None, 0.0):
                                spread_pct = (spread_f / mid_f) * 100.0
                        # Reuse the existing execution quote contract for its
                        # quality fields, not its eligibility verdict. Preserve
                        # all existing freshness/spread/entry gates below.
                        quote_proof = evaluate_execution_quote(
                            symbol,
                            {
                                **quote_quality_source,
                                "bid": bid_f,
                                "ask": ask_f,
                                "best_bid": bid_f,
                                "best_ask": ask_f,
                                "depth": depth_payload,
                                "depth_available": depth_source.get("depth_available"),
                                "quote_depth_valid": depth_source.get("quote_depth_valid"),
                            },
                            live_mode=live_direction_mode,
                            max_tick_age_ms=float(app_settings.ORDER_MAX_QUOTE_AGE_MS),
                            max_spread_pct=float(os.getenv("SPREAD_MAX_PCT", "12.5") or "12.5"),
                            require_depth=False,
                        )
                        tradable_quote = quote_proof.tradable_quote
                        depth_known = (
                            isinstance(depth_payload, Mapping)
                            or isinstance(depth_source.get("depth_available"), bool)
                            or isinstance(depth_source.get("quote_depth_valid"), bool)
                        )
                        quote_age_s = self._runtime_quote_age_seconds(
                            symbol,
                            quote_map,
                            tick_map,
                        )
                        quote_update_version, quote_update_version_source = (
                            resolve_quote_update_identity(
                                ("datahub_quote", quote_map),
                                ("runner_tick", tick_map),
                                (
                                    "runner_counter",
                                    {
                                        "quote_update_version": self._quote_update_version_for_eval(
                                            symbol
                                        )
                                    },
                                ),
                            )
                        )
                        runtime_ctx.update(
                            {
                                "bid": bid,
                                "ask": ask,
                                "best_bid": bid,
                                "best_ask": ask,
                                "bid_qty": bid_qty,
                                "ask_qty": ask_qty,
                                "buy_qty": quote_map.get("buy_qty")
                                or tick_map.get("buy_qty")
                                or bid_qty,
                                "sell_qty": quote_map.get("sell_qty")
                                or tick_map.get("sell_qty")
                                or ask_qty,
                                "depth": depth_payload,
                                "depth_available": quote_proof.depth_available,
                                # Clear obsolete per-symbol evidence on a new
                                # snapshot with no explicit depth observation.
                                "quote_depth_valid": (
                                    quote_proof.depth_available if depth_known else None
                                ),
                                "tradable_quote": tradable_quote,
                                "spread": spread,
                                "mid": mid,
                                "spread_pct": spread_pct,
                                "bid_ask_source": quote_map.get("bid_ask_source")
                                or tick_map.get("bid_ask_source")
                                or "runner_context",
                                "tick_direction": quote_map.get("tick_direction")
                                or tick_map.get("tick_direction"),
                                "data_age_seconds": quote_age_s,
                                "tick_age_ms": (
                                    quote_age_s * 1000.0
                                    if quote_age_s is not None
                                    else None
                                ),
                                "quote_age_s": quote_age_s,
                                "quote_update_version": quote_update_version,
                                "quote_update_version_source": quote_update_version_source,
                            }
                        )
                        for key in (
                            "ofi_ready",
                            "ofi_event",
                            "ofi_1s",
                            "ofi_3s",
                            "ofi_1s_normalized",
                            "ofi_3s_normalized",
                            "ofi_3s_span_seconds",
                            "ofi_update_count_1s",
                            "ofi_update_count_3s",
                            "ofi_1s_complete",
                            "ofi_3s_complete",
                            "ofi_source",
                            "queue_imbalance_top",
                        ):
                            if key in tick_map:
                                runtime_ctx[key] = tick_map[key]
                        indicators_ctx.update(runtime_ctx)
                        if hasattr(self._indicator_engine, "set_runtime_context"):
                            self._indicator_engine.set_runtime_context(
                                symbol, runtime_ctx
                            )
                        elif self._should_log_throttled(
                            "indicator_ctx_missing_setter", 60.0
                        ):
                            self._logger.warning(
                                "INDICATOR_CONTEXT_SETTER_MISSING symbol=%s engine=%s",
                                symbol,
                                type(self._indicator_engine).__name__,
                            )
                        require_depth_for_signal = os.getenv(
                            "EXECUTION_MODE", "PAPER"
                        ).strip().upper() == "LIVE" and _env_bool(
                            "REQUIRE_MARKET_DEPTH_FOR_SIGNAL", False
                        )
                        market_depth_ok = self.validate_market_depth()
                        if not market_depth_ok and require_depth_for_signal:
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="market_depth_invalid",
                                allowed=False,
                                trace_id=trace_id,
                            )
                            return
                        if not market_depth_ok:
                            log_throttled(
                                self._logger,
                                f"market_depth_soft_fail:{symbol}",
                                "MARKET_DEPTH_SOFT_FAIL_SIGNAL_CONTINUES",
                                interval_sec=60.0,
                                level=logging.INFO,
                                extra={
                                    "event": "MARKET_DEPTH_SOFT_FAIL_SIGNAL_CONTINUES",
                                    "symbol": symbol,
                                },
                            )

                        symbol_role = self._symbol_role_for_runner(symbol)
                        market_open = True
                        try:
                            market_open = get_market_state() == MarketState.OPEN
                        except Exception:
                            market_open = True
                        if (
                            symbol_role in {"spot_context", "futures_context"}
                            and not market_open
                            and not _env_bool(
                                "ALLOW_OFFMARKET_CONTEXT_DIAGNOSTICS", False
                            )
                        ):
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="context_diagnostic_only_market_closed",
                                allowed=False,
                                trace_id=trace_id,
                                symbol_role=symbol_role,
                            )
                            return
                        if not market_open and symbol_role == "tradable_option":
                            log_throttled(
                                self._logger,
                                "market_session_closed_compact",
                                "MARKET_SESSION_CLOSED orders_disabled=True reason=normal_close",
                                interval_sec=120.0,
                                level=logging.INFO,
                                extra={
                                    "event": "MARKET_SESSION_CLOSED",
                                    "orders_disabled": True,
                                    "reason": "normal_close",
                                },
                            )
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="market_closed",
                                allowed=False,
                                trace_id=trace_id,
                            )
                            return
                        resolved_bias, resolved_confidence = resolve_entry_direction(indicators_ctx)
                        runtime_indicators = getattr(self, "_runtime_indicators", None)
                        if runtime_indicators is None:
                            self._runtime_indicators = {}
                            runtime_indicators = self._runtime_indicators
                        runtime_indicators[symbol] = {
                            **(runtime_indicators.get(symbol, {}) or {}),
                            "direction_bias": indicators_ctx.get("direction_bias"),
                            "underlying_direction_bias": indicators_ctx.get(
                                "underlying_direction_bias"
                            ),
                            "context_age_seconds": indicators_ctx.get(
                                "context_age_seconds"
                            ),
                            "underlying_direction_confidence": indicators_ctx.get(
                                "underlying_direction_confidence"
                            ),
                        }
                        self._last_direction_context = runtime_indicators[symbol]
                        spot_fresh, fut_fresh, context_fresh = resolve_entry_context_freshness(indicators_ctx)
                        live_mode = live_direction_mode
                        reversal_capability = getattr(
                            self._strategy_manager,
                            "can_evaluate_verified_reversal",
                            None,
                        )
                        reversal_probe_enabled = bool(
                            live_mode
                            and callable(reversal_capability)
                            and reversal_capability()
                        )
                        if live_mode and (
                            resolved_bias not in {"CE", "PE"} or not context_fresh
                        ):
                            refreshed_context = (
                                self._underlying_context_from_strategy_manager()
                            )
                            if refreshed_context:
                                runtime_ctx.update(refreshed_context)
                                indicators_ctx.update(refreshed_context)
                                resolved_bias, resolved_confidence = resolve_entry_direction(indicators_ctx)
                                spot_fresh, fut_fresh, context_fresh = resolve_entry_context_freshness(indicators_ctx)
                            if resolved_bias in {"CE", "PE"} and context_fresh:
                                runtime_indicators[symbol] = {
                                    **(runtime_indicators.get(symbol, {}) or {}),
                                    "direction_bias": indicators_ctx.get(
                                        "direction_bias"
                                    ),
                                    "underlying_direction_bias": indicators_ctx.get(
                                        "underlying_direction_bias"
                                    ),
                                    "context_age_seconds": indicators_ctx.get(
                                        "context_age_seconds"
                                    ),
                                    "underlying_direction_confidence": indicators_ctx.get(
                                        "underlying_direction_confidence"
                                    ),
                                }
                                self._last_direction_context = runtime_indicators[
                                    symbol
                                ]
                            elif not (
                                reversal_probe_enabled
                                and spot_fresh
                                and fut_fresh
                                and context_fresh
                            ):
                                # Fresh price updates do not imply a conclusive
                                # structural direction. Report the actual cause
                                # without weakening the required direction gate.
                                direction_reason = (
                                    "direction_context_conflict_live"
                                    if refreshed_context.get("direction_context_conflict")
                                    else (
                                        "direction_context_unresolved_live"
                                        if spot_fresh or fut_fresh
                                        else "direction_context_missing_live"
                                    )
                                )
                                # An unresolved direction can coexist with
                                # fresh spot/futures ticks. Preserve both
                                # underlying classifications in the decision
                                # log without inventing a fallback CE/PE bias.
                                spot_snapshot = refreshed_context.get("spot_context")
                                futures_snapshot = refreshed_context.get(
                                    "futures_context"
                                )
                                spot_snapshot = (
                                    spot_snapshot
                                    if isinstance(spot_snapshot, Mapping)
                                    else {}
                                )
                                futures_snapshot = (
                                    futures_snapshot
                                    if isinstance(futures_snapshot, Mapping)
                                    else {}
                                )
                                spot_bias = (
                                    spot_snapshot.get("underlying_direction_bias")
                                    or spot_snapshot.get("direction_bias")
                                    or None
                                )
                                futures_bias = (
                                    futures_snapshot.get("underlying_direction_bias")
                                    or futures_snapshot.get("direction_bias")
                                    or None
                                )
                                spot_direction_reasons = spot_snapshot.get(
                                    "direction_context_reasons"
                                )
                                futures_direction_reasons = futures_snapshot.get(
                                    "direction_context_reasons"
                                )
                                log_throttled(
                                    self._logger,
                                    f"direction_context_blocked:{symbol}:{direction_reason}",
                                    "TRIGGER_EVAL_SKIPPED symbol=%s reason=%s "
                                    "spot_fresh=%s fut_fresh=%s spot_bias=%s "
                                    "fut_bias=%s spot_direction_reasons=%s "
                                    "fut_direction_reasons=%s",
                                    symbol,
                                    direction_reason,
                                    spot_fresh,
                                    fut_fresh,
                                    spot_bias,
                                    futures_bias,
                                    spot_direction_reasons,
                                    futures_direction_reasons,
                                    interval_sec=30.0,
                                    level=logging.WARNING,
                                    extra={
                                        "event": "trigger_eval_skipped",
                                        "reason": direction_reason,
                                        "symbol": symbol,
                                        "spot_fresh": spot_fresh,
                                        "fut_fresh": fut_fresh,
                                        "spot_bias": spot_bias,
                                        "fut_bias": futures_bias,
                                        "spot_direction_reasons": (
                                            spot_direction_reasons
                                        ),
                                        "fut_direction_reasons": (
                                            futures_direction_reasons
                                        ),
                                    },
                                )
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9",
                                    reason=direction_reason,
                                    allowed=False,
                                    trace_id=trace_id,
                                )
                                return
                        if (
                            reversal_probe_enabled
                            and spot_fresh
                            and fut_fresh
                            and context_fresh
                            and resolved_bias not in {"CE", "PE"}
                        ):
                            log_throttled(
                                self._logger,
                                f"reversal_eval_probe:{symbol}",
                                "REVERSAL_EVAL_PROBE symbol=%s reason=direction_unresolved "
                                "scope=verified_range_vwap_only orders_not_preapproved=True",
                                symbol,
                                interval_sec=30.0,
                                level=logging.INFO,
                            )
                        if getattr(self, "_orchestrator", None) is not None and hasattr(
                            self._orchestrator, "reconcile_direction_bias"
                        ):
                            self._orchestrator.reconcile_direction_bias(
                                resolved_bias=resolved_bias or None,
                                confidence=resolved_confidence,
                                symbol=symbol,
                                position_manager=getattr(
                                    self, "_position_manager", None
                                ),
                            )
                        suppress_opposite = str(
                            os.getenv("SUPPRESS_OPPOSITE_SIDE_TRIGGERS", "true")
                        ).lower() in {"1", "true", "yes", "on"}
                        if (
                            suppress_opposite
                            and resolved_bias in {"CE", "PE"}
                        ):
                            upper_sym = symbol.upper()
                            opposite = (
                                resolved_bias == "PE" and upper_sym.endswith("CE")
                            ) or (resolved_bias == "CE" and upper_sym.endswith("PE"))
                            if opposite and not (
                                reversal_probe_enabled
                                and spot_fresh
                                and fut_fresh
                                and context_fresh
                            ):
                                self._logger.debug(
                                    "TRIGGER_EVAL_SKIPPED symbol=%s reason=opposite_side_trigger_suppressed underlying_bias=%s confidence=%.2f",
                                    symbol,
                                    resolved_bias,
                                    resolved_confidence,
                                    extra={
                                        "event": "trigger_eval_skipped",
                                        "reason": "opposite_side_trigger_suppressed",
                                        "symbol": symbol,
                                        "underlying_bias": resolved_bias,
                                        "confidence": resolved_confidence,
                                    },
                                )
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9",
                                    reason="opposite_side_trigger_suppressed",
                                    allowed=False,
                                    trace_id=trace_id,
                                )
                                return
                        signal = self._strategy_manager.generate_signal(
                            symbol,
                            price,
                            trace_id=trace_id,
                        )
                        if (
                            signal is not None
                            and route == EntryEvaluationRoute.OPTION_CANDIDATE
                            and not self._is_selected_option_symbol(symbol)
                        ):
                            # A nearby option cannot inherit the selected
                            # option's setup or remain authorized after a
                            # quote/pair rotation during its evaluation.
                            if (
                                normalize_symbol(str(signal.symbol)) != normalize_symbol(symbol)
                                or not self._independent_premium_fallback_eligible(symbol)
                            ):
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9",
                                    reason="independent_premium_fallback_changed",
                                    allowed=False,
                                    trace_id=trace_id,
                                )
                                signal = None
                            else:
                                side = self._contract_side_from_symbol(symbol)
                                selected_origin = (
                                    self._active_selected_ce
                                    if side == "CE"
                                    else self._active_selected_pe
                                )
                                signal = dataclasses.replace(
                                    signal,
                                    metadata={
                                        **dict(signal.metadata or {}),
                                        "_independent_premium_fallback": True,
                                        "_independent_premium_selected_origin": selected_origin,
                                    },
                                )
                        # A probe is only permission to evaluate. Never pass an
                        # opposite/unknown-direction order unless the combiner
                        # attested the dedicated futures/option-flow reversal.
                        option_side = (
                            "CE" if symbol.upper().endswith("CE") else
                            "PE" if symbol.upper().endswith("PE") else None
                        )
                        if (
                            signal is not None
                            and reversal_probe_enabled
                            and option_side is not None
                            and (
                                resolved_bias not in {"CE", "PE"}
                                or resolved_bias != option_side
                            )
                        ):
                            direction_contract = (
                                (getattr(signal, "metadata", {}) or {}).get(
                                    "direction_contract"
                                ) or {}
                            )
                            if direction_contract.get("reversal_exemption") is not True:
                                self._emit_runner_eval_decision(
                                    symbol=symbol,
                                    stage="phase9",
                                    reason="reversal_contract_missing_after_probe",
                                    allowed=False,
                                    trace_id=trace_id,
                                )
                                signal = None
                        if signal is None and symbol_role == "tradable_option":
                            decision_getter = getattr(
                                self._strategy_manager,
                                "get_last_no_signal_decision",
                                None,
                            )
                            decision = (
                                decision_getter(symbol)
                                if callable(decision_getter) else None
                            )
                            if decision is not None:
                                log_throttled(
                                    self._logger,
                                    f"strategy_blocker_trace:{symbol}",
                                    "STRATEGY_BLOCKER_TRACE symbol=%s stage=%s "
                                    "reason=%s final_block=%s strategy_reasons=%s "
                                    "no_vote_reasons=%s reversal_probe=%s",
                                    symbol,
                                    getattr(decision, "blocked_at", None),
                                    getattr(decision, "reason", None),
                                    getattr(decision, "final_block_reason", None),
                                    getattr(decision, "strategy_reasons", None),
                                    getattr(decision, "no_vote_reason_counts", None),
                                    reversal_probe_enabled,
                                    interval_sec=30.0,
                                    level=logging.INFO,
                                )
                        # Count successful StrategyManager calls separately from
                        # entry-worker completions (which can return at a pre-gate).
                        if (
                            route == EntryEvaluationRoute.OPTION_CANDIDATE
                            and self._is_selected_option_symbol(symbol)
                        ):
                            self._selected_strategy_manager_eval_count = (
                                int(
                                    getattr(
                                        self, "_selected_strategy_manager_eval_count", 0
                                    )
                                    or 0
                                )
                                + 1
                            )
                            self._last_selected_strategy_manager_eval_ts = (
                                time.monotonic()
                            )
                        if (
                            signal is not None
                            and route == EntryEvaluationRoute.UNDERLYING
                            and self._is_tradable_symbol(getattr(signal, "symbol", ""))
                        ):
                            candidate_activation = self._live_symbol_activation(
                                signal.symbol
                            )
                            if not candidate_activation.executable:
                                self._emit_runner_eval_decision(
                                    symbol=signal.symbol,
                                    stage="phase9",
                                    reason="candidate_activation_pending",
                                    allowed=False,
                                    trace_id=trace_id,
                                    blockers=list(candidate_activation.blockers),
                                    evaluation_route=EntryEvaluationRoute.OPTION_CANDIDATE.value,
                                )
                                signal = None
                        self._symbol_has_completed_strategy_eval.add(symbol)
                        if same_bar_eval_allowed and pending_same_bar_eval_ts > 0.0:
                            self._last_same_bar_eval_ts_by_symbol[symbol] = (
                                pending_same_bar_eval_ts
                            )
                        self._last_eval_price_by_symbol[symbol] = float(price)
                        if pending_eval_bar_ts is not None:
                            with self._lock:
                                state_after = self._symbol_state.get(symbol)
                                if state_after is not None:
                                    state_after._last_eval_bar_ts = pending_eval_bar_ts
                        if signal is None:
                            option_required = self._required_bars_for_symbol(symbol)
                            option_count = len(
                                self._indicator_engine.get_history(symbol) or []
                            )
                            category, reason = self._classify_no_trade_decision(
                                symbol=symbol,
                                signal=None,
                                indicators_ctx=indicators_ctx,
                                option_count=option_count,
                                option_required=option_required,
                                broker_attempted=False,
                                trace_id=trace_id,
                            )
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="phase9",
                                reason="evaluation_no_signal",
                                allowed=True,
                                trace_id=trace_id,
                                price=price,
                            )
                            self._emit_no_trade_decision(
                                symbol=symbol,
                                trace_id=trace_id,
                                category=category,
                                reason=reason,
                                indicators_ctx=indicators_ctx,
                                option_history_count=option_count,
                                option_history_required=option_required,
                            )
                        else:
                            self._emit_runner_eval_decision(
                                symbol=symbol,
                                stage="signal_forward",
                                reason="signal_forwarded",
                                allowed=True,
                                trace_id=trace_id,
                                signal_action=signal.action,
                                signal_confidence=getattr(signal, "confidence", None),
                            )
                        self._logger.debug(
                            "STRATEGY_EVALUATED",
                            extra={
                                "event": "strategy_evaluated",
                                "symbol": symbol,
                                "price": price,
                                "has_signal": signal is not None,
                                "signal_action": signal.action if signal else None,
                            },
                        )
                        self._last_strategy_versions[symbol] = current_version
                    except Exception as exc:
                        self._logger.exception(
                            "SIGNAL_EVALUATION_FAILURE symbol=%s phase=%s error_type=%s error=%s trace_id=%s",
                            symbol,
                            "phase9",
                            type(exc).__name__,
                            str(exc),
                            trace_id,
                            extra={
                                "event": "SIGNAL_EVALUATION_FAILURE",
                                "symbol": symbol,
                                "phase": "phase9",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "trace_id": trace_id,
                            },
                        )
                        signal = None
                    self._strategy_window_symbols.add(symbol)
                    if signal is not None:
                        self._candidate_counter += 1
                        self._candidate_total_count = (
                            getattr(self, "_candidate_total_count", 0) + 1
                        )
                        self._strategy_window_signals += 1

                        # --- Objective 8: Prometheus metrics ---
                        signals_generated_total.labels(
                            symbol=symbol,
                            strategy=str(
                                signal.metadata.get("strategy")
                                if signal.metadata
                                else "unknown"
                            ),
                        ).inc()

                        self._logger.info(
                            "SIGNAL_CANDIDATE_GENERATED",
                            extra={
                                "event": "SIGNAL_CANDIDATE_GENERATED",
                                "strategy": str(
                                    signal.metadata.get("strategy")
                                    if signal.metadata
                                    else "unknown"
                                ),
                                "symbol": symbol,
                                "direction": signal.action,
                                "trace_id": trace_id,
                            },
                        )
                        candidate_generated = True
                        self._signals_last_hour.append(time.time())

                    now_ts = time.time()
                    if now_ts - self._last_signal_frequency_check_ts >= 300.0:
                        self._last_signal_frequency_check_ts = now_ts
                        signals_last_60m = sum(
                            1
                            for signal_ts in self._signals_last_hour
                            if now_ts - signal_ts <= 3600
                        )
                        if (
                            signals_last_60m < 2
                            and _signal_frequency_window_elapsed(
                                now_ts,
                                observation_started_at=getattr(
                                    self, "_signal_frequency_monitor_started_at", now_ts
                                ),
                            )
                        ):
                            self._logger.warning(
                                "Low signal frequency detected (%s in observed hour)",
                                signals_last_60m,
                                extra={"event": "low_signal_frequency"},
                            )
                    cycle_stats = getattr(self, "_strategy_cycle_stats", None)
                    if cycle_stats is None:
                        cycle_stats = {}
                        self._strategy_cycle_stats = cycle_stats
                    bar_key = (
                        last_bar_ts.isoformat() if last_bar_ts else now.isoformat()
                    )
                    cycle = cycle_stats.setdefault(
                        bar_key,
                        {
                            "symbols": set(),
                            "total_signals": 0,
                            "reject_reason_counts": defaultdict(int),
                        },
                    )
                    cycle["symbols"].add(symbol)
                    if signal is None:
                        cycle["reject_reason_counts"]["no_signal"] += 1
                    else:
                        cycle["total_signals"] += 1
                    expected_symbols = [
                        sym
                        for sym in self._active_symbols
                        if not (
                            sym.upper().startswith("NSE:")
                            and "NIFTY" in sym.upper()
                            and "CE" not in sym.upper()
                            and "PE" not in sym.upper()
                            and "FUT" not in sym.upper()
                        )
                    ]
                    if expected_symbols and len(cycle["symbols"]) >= len(
                        expected_symbols
                    ):
                        self._logger.info(
                            "strategy_cycle_summary",
                            extra={
                                "event": "strategy_cycle_summary",
                                "total_symbols": len(cycle["symbols"]),
                                "total_signals": cycle["total_signals"],
                                "reject_reason_counts": dict(
                                    cycle["reject_reason_counts"]
                                ),
                            },
                        )
                        cycle_stats.pop(bar_key, None)

            # =================================================================
            # PHASE 10: EXECUTE SIGNAL
            # =================================================================

            if signal and signal.action != "HOLD":
                phase = "phase10_signal_execution"
                self._last_strategy_versions[symbol] = current_version
                signal_phase = self._data_phase.get(symbol)
                entry_symbol = str(signal.symbol or symbol)
                if signal.action == "BUY" and is_nifty_option_symbol(entry_symbol):
                    expiry_blocked, expiry_reason = expiry_theta_block()
                    if expiry_blocked:
                        self._emit_runner_eval_decision(
                            symbol=entry_symbol,
                            stage="phase10_entry_policy",
                            reason=expiry_reason,
                            allowed=False,
                            trace_id=trace_id,
                        )
                        self._reject_signal_execution(
                            symbol=entry_symbol,
                            trace_id=trace_id,
                            reason=expiry_reason,
                            details={
                                "stage": "phase10_entry_policy",
                                "broker_attempted": False,
                            },
                        )
                        return
                live_ready, live_ready_reason, live_ready_details = (
                    self._symbol_live_entry_ready(
                        symbol, signal=signal, trace_id=trace_id
                    )
                )
                if not live_ready:
                    self._logger.info(
                        "SYMBOL_LIVE_ENTRY_READY_CHECK symbol=%s final_ready=%s reason=%s trace_id=%s",
                        symbol,
                        False,
                        live_ready_reason,
                        trace_id,
                        extra={
                            "event": "SYMBOL_LIVE_ENTRY_READY_CHECK",
                            "symbol": symbol,
                            "final_ready": False,
                            "reason": live_ready_reason,
                            "trace_id": trace_id,
                            **live_ready_details,
                        },
                    )
                    self._update_symbol_execution_phase(
                        symbol, "BLOCKED", live_ready_reason
                    )
                    signal_metadata = dict(signal.metadata or {})
                    signal_metadata["shadow_only"] = True
                    signal_metadata["blocked_reason"] = live_ready_reason
                    signal_metadata["data_phase"] = signal_phase
                    self._logger.info(
                        "TRADE_DECISION_TRACE symbol=%s strategy=%s side=%s allowed=%s blocked_at=%s blocked_reason=%s data_phase=%s",
                        symbol,
                        signal_metadata.get("strategy")
                        or signal_metadata.get("strategy_name")
                        or signal.reason,
                        signal_metadata.get("trade_side")
                        or signal_metadata.get("contract_side")
                        or signal_metadata.get("side"),
                        False,
                        "runner_phase10",
                        live_ready_reason,
                        signal_phase,
                        extra={
                            "event": "TRADE_DECISION_TRACE",
                            "symbol": symbol,
                            "strategy": signal_metadata.get("strategy")
                            or signal_metadata.get("strategy_name")
                            or signal.reason,
                            "side": signal_metadata.get("trade_side")
                            or signal_metadata.get("contract_side")
                            or signal_metadata.get("side"),
                            "allowed": False,
                            "blocked_at": "runner_phase10",
                            "blocked_reason": live_ready_reason,
                            "data_phase": signal_phase,
                            "trace_id": trace_id,
                        },
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason=str(live_ready_reason or "live_readiness_failed"),
                        details={
                            **live_ready_details,
                            "stage": "phase10_live_readiness",
                            "broker_attempted": False,
                        },
                    )
                    return
                self._update_symbol_execution_phase(
                    symbol, "LIVE_READY", "symbol_live_ready"
                )
                # Phase-10 readiness is the canonical proof that this concrete
                # option contract is an eligible, orderable candidate with a
                # usable quote. Preserve those already-validated facts on the
                # signal so LIVE and LIVE_SIMULATION reach the same structural
                # execution contract without rerunning a numeric quality gate.
                signal_metadata = dict(signal.metadata or {})
                signal_metadata["candidate_selected"] = True
                signal_metadata["candidate_symbol"] = normalize_symbol(symbol)
                signal_metadata["quote_usable_for_order_plan"] = bool(
                    live_ready_details.get("tradable_quote")
                    and live_ready_details.get("candidate_bid_ask_ready")
                )
                signal_metadata["candidate_eligibility_source"] = (
                    live_ready_details.get("eligibility_source")
                )
                signal = dataclasses.replace(signal, metadata=signal_metadata)
                if signal_phase == "HYDRATION":
                    self._logger.info(
                        "DATA_PHASE_HYDRATION_SYMBOL_LIVE_READY symbol=%s trace_id=%s",
                        symbol,
                        trace_id,
                        extra={
                            "event": "DATA_PHASE_HYDRATION_SYMBOL_LIVE_READY",
                            "symbol": symbol,
                            "trace_id": trace_id,
                        },
                    )
                current_regime = self._compute_regime_snapshot(symbol)
                signal_metadata = dict(signal.metadata or {})
                signal_metadata["runtime_regime"] = current_regime.value
                signal_metadata["runtime_regime_inputs"] = (
                    self._last_regime_inputs_by_symbol.get(symbol, {})
                )
                signal = dataclasses.replace(signal, metadata=signal_metadata)
                signal_strategy = str((signal.metadata or {}).get("strategy") or "")
                coarse_regime = self.detect_market_regime(symbol)
                if coarse_regime == "low_volatility":
                    if self._should_log_throttled(
                        f"runner_regime_low_vol:{symbol}",
                        self._eval_log_throttle_seconds,
                    ):
                        self._logger.info(
                            "RUNNER_REGIME_DECISION",
                            extra={
                                "event": "RUNNER_REGIME_DECISION",
                                "symbol": symbol,
                                "regime": "low_volatility",
                                "hard_block": self._block_low_volatility,
                            },
                        )
                    if self._block_low_volatility:
                        self._logger.info(
                            "SIGNAL_EXECUTION_DECISION symbol=%s stage=phase10 decision=low_volatility_rejected trace_id=%s strategy=%s action=%s confidence=%.2f",
                            symbol,
                            trace_id,
                            signal_strategy or "unknown",
                            signal.action,
                            float(signal.confidence or 0.0),
                            extra={
                                "event": "SIGNAL_EXECUTION_DECISION",
                                "symbol": symbol,
                                "stage": "phase10",
                                "decision": "low_volatility_rejected",
                                "trace_id": trace_id,
                                "strategy": signal_strategy or "unknown",
                                "action": signal.action,
                                "confidence": float(signal.confidence or 0.0),
                            },
                        )
                        self._reject_signal_execution(
                            symbol=entry_symbol,
                            trace_id=trace_id,
                            reason="low_volatility_rejected",
                            details={
                                "stage": "phase10_regime",
                                "broker_attempted": False,
                            },
                        )
                        return
                if (
                    signal.action in {"BUY", "SELL"}
                    and not self._strategy_slots_available()
                ):
                    self._warn_symbol_gate(
                        "strategy_slots_full",
                        symbol,
                        "Strategy execution slots are full; rejecting new entry signal",
                        reason="max_concurrent_strategies_reached",
                        max_slots=self._strategy_slot_limit,
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason="max_concurrent_strategies_reached",
                        details={
                            "stage": "phase10_strategy_slots",
                            "broker_attempted": False,
                        },
                    )
                    return
                with self._lock:
                    state = self._symbol_state.get(
                        entry_symbol
                    ) or self._symbol_state.get(symbol)
                    if state:
                        symbol_now = time.time()
                        remaining_s = state.trade_cooldown_remaining(
                            symbol_now, self._config.trade_cooldown_seconds
                        )
                        if remaining_s > 0.0:
                            last_trade_at = float(state.last_trade_at or symbol_now)
                            elapsed_s = max(symbol_now - last_trade_at, 0.0)
                            if self._should_log_throttled(
                                f"runner_signal_cooldown:{symbol}",
                                self._cooldown_log_throttle_seconds,
                            ):
                                self._logger.info(
                                    "RUNNER_SIGNAL_COOLDOWN",
                                    extra={
                                        "event": "RUNNER_SIGNAL_COOLDOWN",
                                        "symbol": symbol,
                                        "elapsed_s": round(elapsed_s, 3),
                                        "required_s": float(
                                            self._config.trade_cooldown_seconds
                                        ),
                                        "allowed": False,
                                    },
                                )
                            self._reject_signal_execution(
                                symbol=entry_symbol,
                                trace_id=trace_id,
                                reason="trade_cooldown_active",
                                details={
                                    "stage": "phase10_trade_cooldown",
                                    "cooldown_remaining_s": remaining_s,
                                    "broker_attempted": False,
                                },
                            )
                            return

                        state.strategy_data["last_signal"] = {
                            "action": signal.action,
                            "reason": signal.reason,
                            "timestamp": now.isoformat(),
                        }

                self._logger.debug(
                    "SIGNAL_EXECUTING symbol=%s action=%s reason=%s price=%.2f",
                    symbol,
                    signal.action,
                    signal.reason,
                    price,
                    extra={
                        "event": "signal_executing",
                        "symbol": symbol,
                        "action": signal.action,
                    },
                )
                ks_active, ks_status = (
                    self._order_manager_kill_switch_status_for_entry()
                )
                if ks_active:
                    self._logger.warning(
                        "RUNNER_KILL_SWITCH_PRECHECK_BLOCK symbol=%s trace_id=%s",
                        symbol,
                        trace_id,
                        extra={
                            "event": "RUNNER_KILL_SWITCH_PRECHECK_BLOCK",
                            "symbol": symbol,
                            "trace_id": trace_id,
                            "reason": "order_manager_kill_switch_active",
                            "kill_switch_status": ks_status,
                            "broker_attempted": False,
                            "consecutive_failures": ks_status.get(
                                "consecutive_failures"
                            ),
                            "kill_reason": ks_status.get("kill_reason"),
                            "last_exception_type": (
                                ks_status.get("last_failure") or {}
                            ).get("exception_type"),
                            "last_exception_message": (
                                ks_status.get("last_failure") or {}
                            ).get("exception_message"),
                            "recent_failures": ks_status.get("recent_failures"),
                        },
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason="order_manager_kill_switch_active",
                        details={
                            "stage": "phase10_kill_switch",
                            "kill_switch_status": ks_status,
                            "broker_attempted": False,
                        },
                    )
                    return
                self._logger.info(
                    "SIGNAL_GENERATED symbol=%s action=%s reason=%s trace_id=%s",
                    symbol,
                    signal.action,
                    signal.reason,
                    trace_id,
                    extra={
                        "event": "SIGNAL_GENERATED",
                        "symbol": symbol,
                        "action": signal.action,
                        "reason": signal.reason,
                        "trace_id": trace_id,
                    },
                )
                # Global execution arming dominates symbol readiness: while
                # live orders are not armed, stop BEFORE the order path
                # (materializing plans + order requests just to be rejected by
                # the native gate wastes the event loop and floods logs —
                # 2026-07-10 RCA: ORDER_PATH_ENTERED live_orders_armed=False).
                _pipeline_overloaded = bool(
                    getattr(self._market_data, "pipeline_overloaded", False)
                    or getattr(self._data_hub, "pipeline_overloaded", False)
                )
                if _pipeline_overloaded:
                    # DATA_PIPELINE_OVERLOAD: backlog/lag beyond safe bounds.
                    # New entries stop here; protective exits, bracket
                    # monitoring and reconciliation are untouched (they do
                    # not pass through signal preparation).
                    if self._should_log_throttled(
                        f"signal_prep_overload:{symbol}", 30.0
                    ):
                        self._logger.warning(
                            "RUNNER_SIGNAL_PREP_BLOCKED_OVERLOAD symbol=%s trace_id=%s broker_attempted=False",
                            symbol,
                            trace_id,
                            extra={
                                "event": "RUNNER_SIGNAL_PREP_BLOCKED_OVERLOAD",
                                "symbol": symbol,
                                "trace_id": trace_id,
                            },
                        )
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase10_execute",
                        reason="data_pipeline_overloaded",
                        allowed=False,
                        trace_id=trace_id,
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason="data_pipeline_overloaded",
                        details={
                            "stage": "phase10_execute",
                            "broker_attempted": False,
                        },
                    )
                    return
                if getattr(self, "_live_mode", False) and not getattr(
                    self, "_runtime_live_orders_armed", True
                ):
                    if self._should_log_throttled(
                        f"signal_prep_unarmed:{symbol}", 30.0
                    ):
                        self._logger.warning(
                            "RUNNER_SIGNAL_PREP_BLOCKED_UNARMED symbol=%s "
                            "trace_id=%s broker_attempted=False",
                            symbol,
                            trace_id,
                            extra={
                                "event": "RUNNER_SIGNAL_PREP_BLOCKED_UNARMED",
                                "symbol": symbol,
                                "trace_id": trace_id,
                            },
                        )
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase10_execute",
                        reason="live_orders_not_armed",
                        allowed=False,
                        trace_id=trace_id,
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason="live_orders_not_armed",
                        details={
                            "stage": "phase10_execute",
                            "broker_attempted": False,
                        },
                    )
                    return
                scheduled, prepare_reason = self._schedule_signal_preparation(
                    signal, price, now, trace_id
                )
                if not scheduled:
                    self._emit_runner_eval_decision(
                        symbol=symbol,
                        stage="phase10_execute",
                        reason=str(prepare_reason or "signal_prepare_failed"),
                        allowed=False,
                        trace_id=trace_id,
                    )
                    self._reject_signal_execution(
                        symbol=entry_symbol,
                        trace_id=trace_id,
                        reason=str(prepare_reason or "signal_prepare_failed"),
                        details={"broker_attempted": False},
                    )
                return
        except Exception as exc:
            self._logger.error(
                "RUNNER_ON_TICK_ERROR symbol=%s phase=%s error_type=%s error=%s",
                symbol,
                phase,
                type(exc).__name__,
                str(exc),
                extra={
                    "event": "RUNNER_ON_TICK_ERROR",
                    "symbol": symbol,
                    "phase": phase,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                exc_info=True,
            )
            if candidate_generated:
                self._emit_signal_execution_result(
                    symbol=str(getattr(locals().get("signal"), "symbol", symbol)),
                    trace_id=trace_id,
                    result=SignalExecutionResult(
                        False,
                        "phase10_execution_failure",
                        details={
                            "broker_attempted": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    ),
                    broker_attempted=False,
                )
            return

    def _should_enforce_freshness_backoff(self) -> bool:
        """Args: none; Returns: whether freshness backoff should pause strategy; Raises: none."""
        try:
            if get_market_state() != MarketState.OPEN:
                return False
            transport = getattr(self._market_data, "transport_status", None)
            if callable(transport):
                status = transport() or {}
                if bool(status.get("polling")):
                    return False
                ws_state = str(status.get("ws_state") or "").lower()
                if ws_state in {"reconnecting", "connecting", "backoff"}:
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in StrategyRunner._should_enforce_freshness_backoff: %s", exc
            )
            return True

    def verify_state(self) -> bool:
        """Validate broker state before order release. Args: none. Returns: bool. Raises: none."""
        try:
            broker = getattr(self, "_broker", None) or getattr(
                self._order_manager, "_broker", None
            )
            if broker is None or not hasattr(broker, "get_positions"):
                return True

            # Prefer the underlying sync client (ZerodhaKiteClient) when the
            # broker wrapper is an async RobustDataProvider — calling an async
            # method synchronously from within a running event loop is not safe.
            sync_broker = getattr(
                broker,
                "client",
                getattr(broker, "_broker", broker),
            )
            method = getattr(sync_broker, "get_positions", None)
            if method is None:
                return True

            broker_positions = method()
            if asyncio.iscoroutine(broker_positions):
                # If we still ended up with a coroutine, close it to prevent
                # "coroutine was never awaited" warnings and allow trading to
                # proceed — blocking on an unresolvable async call is worse.
                broker_positions.close()
                return True
            return broker_positions is not None
        except Exception as e:
            self._logger.error(f"State verification failed: {e}")
            return False

    def _risk_kill_switch_triggered(self) -> bool:
        """Check hard trading kill switches. Args: none. Returns: bool. Raises: none."""
        settings = self._settings if hasattr(self, "_settings") else get_settings()
        metrics_obj = getattr(self, "metrics", None)
        daily_pnl = float(getattr(metrics_obj, "daily_pnl", 0.0) or 0.0)
        consecutive_losses = int(getattr(metrics_obj, "consecutive_losses", 0) or 0)
        max_daily_loss = float(getattr(settings, "max_daily_loss", float("inf")) or 0.0)
        if max_daily_loss > 0 and daily_pnl <= -max_daily_loss:
            self._logger.critical("Max daily loss hit. Trading halted.")
            return True
        max_consecutive_losses = int(
            getattr(settings, "max_consecutive_losses", 0) or 0
        )
        if max_consecutive_losses > 0 and consecutive_losses >= max_consecutive_losses:
            self._logger.critical("Consecutive loss limit hit.")
            return True
        return False

    def set_data_freshness_backoff(
        self,
        backoff_seconds: float,
        *,
        detail_code: str | None = None,
        symbol: str | None = None,
    ) -> None:
        """Args: backoff_seconds, detail_code, symbol. Returns: None. Raises: Exception."""
        try:
            if not self._should_enforce_freshness_backoff():
                return
            seconds = max(float(backoff_seconds), 0.0)
            now_ts = time_module.time()
            until = now_ts + seconds
            current_until = float(getattr(self, "_data_freshness_backoff_until", 0.0))
            if until > current_until:
                self._data_freshness_backoff_until = until
            logged_until = float(
                getattr(self, "_data_freshness_backoff_logged_until", 0.0)
            )
            if until > logged_until:
                self._data_freshness_backoff_logged_until = until
                self._logger.info(
                    "⏸️ STRATEGY PAUSED — Data freshness degraded",
                    extra={
                        "event": "strategy_eval_backoff_active",
                        "backoff_until": self._data_freshness_backoff_until,
                        "backoff_seconds": seconds,
                        "detail_code": detail_code,
                        "symbol_checked": symbol,
                    },
                )
            self._data_freshness_backoff_detail = detail_code
            self._data_freshness_backoff_symbol = symbol
            if detail_code and "rate" in detail_code.lower():
                if symbol:
                    self._rate_limit_backoff_until_by_symbol[symbol] = until
                    self._mark_symbol_unready(symbol, "rate_limit_breach")
                self._warn_symbol_gate(
                    "rate_limit_breach",
                    symbol or "GLOBAL",
                    "Broker rate-limit breach signaled; throttling polling/subscriptions",
                    reason="broker_rate_limit_signal",
                    detail_code=detail_code,
                    backoff_seconds=seconds,
                )
                update_interval = getattr(
                    self._market_data, "set_poll_interval_seconds", None
                )
                if callable(update_interval):
                    update_interval(max(seconds, 5.0))
            self._logger.debug(
                "Condition met: strategy_eval_backoff_set",
                extra={
                    "event": "strategy_eval_backoff_set",
                    "backoff_seconds": seconds,
                    "backoff_until": self._data_freshness_backoff_until,
                    "detail_code": detail_code,
                    "symbol_checked": symbol,
                },
            )
        except Exception as exc:
            self._logger.error(
                "Failure in StrategyRunner.set_data_freshness_backoff: %s",
                exc,
                extra={"event": "strategy_eval_backoff_error"},
                exc_info=exc,
            )

    def _materialize_option_trade_plan(
        self,
        signal: Signal,
        *,
        execution_price: float,
        atr: float,
        entry_side: OrderSide,
    ) -> Signal:
        """Build final long-option SL/TP from metadata, then normalize geometry."""
        metadata = dict(signal.metadata or {})
        entry_price = float(
            execution_price
            or metadata.get("entry_price")
            or metadata.get("price")
            or 0.0
        )
        if entry_price <= 0:
            return signal

        def _to_float(value: Any) -> float | None:
            try:
                return None if value is None else float(value)
            except (TypeError, ValueError):
                return None

        stop_loss = _to_float(signal.stop_loss)
        take_profit = _to_float(signal.take_profit)
        rr = _to_float(metadata.get("premium_target_rr")) or 2.0
        stop_distance = _to_float(metadata.get("premium_stop_distance"))
        explicit_stop = _to_float(
            metadata.get("setup_invalidation_premium")
        ) or _to_float(metadata.get("premium_stop_price"))
        plan_source = "existing_signal_levels"
        if (
            stop_loss is not None
            and explicit_stop is not None
            and abs(stop_loss - explicit_stop) < 0.01
        ):
            plan_source = "explicit_premium_stop"
        verified_vwap_absolute = (
            metadata.get("vwap_structural_invalidation") is True
            and metadata.get("bracket_anchor_mode") == "absolute_level"
        )
        if not verified_vwap_absolute and (
            stop_loss is None
            or stop_loss <= 0
            or take_profit is None
            or take_profit <= 0
        ):
            if metadata.get("premium_stop_pct") is not None:
                signal = self._apply_premium_targets(
                    signal, premium=entry_price, entry_side=entry_side
                )
                stop_loss = _to_float(signal.stop_loss)
                take_profit = _to_float(signal.take_profit)
                plan_source = "premium_stop_pct"
            else:
                distance = (
                    stop_distance
                    if stop_distance is not None and stop_distance > 0
                    else max(atr * 1.2, entry_price * 0.02, 1.0)
                )
                # An explicit stop is only valid if it sits BELOW entry and within a
                # sane premium range. Strategies sometimes derive the stop from the
                # UNDERLYING (index ~24000) while the trade is on the option PREMIUM
                # (~117); using that directly puts SL far above entry, which the
                # bracket then rejects (protected_price_invalidates_bracket), killing
                # valid entries. Accept the explicit stop only when it is below entry
                # and no further than the entry premium away; otherwise fall back to a
                # premium-distance stop.
                explicit_ok = (
                    explicit_stop is not None
                    and explicit_stop > 0
                    and str(entry_side).upper() == "BUY"
                    and explicit_stop < entry_price
                    and (entry_price - explicit_stop)
                    <= entry_price  # SL not absurdly far (>100% premium)
                )
                if explicit_ok:
                    stop_loss = explicit_stop
                    plan_source = "explicit_premium_stop"
                else:
                    if (
                        explicit_stop is not None
                        and explicit_stop > 0
                        and str(entry_side).upper() == "BUY"
                    ):
                        LOGGER.info(
                            "EXPLICIT_STOP_REJECTED_OUT_OF_PREMIUM_RANGE symbol=%s entry=%.2f explicit_stop=%.2f -> using premium_stop_distance",
                            getattr(signal, "symbol", "?"),
                            entry_price,
                            float(explicit_stop),
                        )
                    stop_loss = entry_price - distance
                    plan_source = "premium_stop_distance"
                risk = max(entry_price - float(stop_loss), max(atr * 0.8, 1.0))
                take_profit = entry_price + risk * rr
            signal = dataclasses.replace(
                signal,
                stop_loss=float(stop_loss) if stop_loss is not None else None,
                take_profit=float(take_profit) if take_profit is not None else None,
                metadata={
                    **metadata,
                    "entry_price": entry_price,
                    "option_trade_plan_source": plan_source,
                },
            )
        signal = self._validate_long_option_geometry(
            signal=signal, entry_price=entry_price, entry_side=entry_side, atr=atr
        )
        signal = self._anchor_sl_tp_to_execution(
            signal=signal,
            signal_price=entry_price,
            execution_price=entry_price,
            entry_side=entry_side,
            atr=atr,
        )
        final_md = dict(signal.metadata or {})
        final_md["entry_price"] = entry_price
        final_md["stop_loss"] = signal.stop_loss
        final_md["take_profit"] = signal.take_profit
        final_md["materialized_trade_plan"] = True
        final_md["option_trade_plan_source"] = final_md.get(
            "option_trade_plan_source", plan_source
        )
        final_md["bracket_anchor_mode"] = (
            "absolute_level"
            if (
                metadata.get("bracket_anchor_mode") == "absolute_level"
                and (
                    metadata.get("range_option_flow_verified") is True
                    or metadata.get("vwap_structural_invalidation") is True
                )
            )
            or final_md["option_trade_plan_source"] == "explicit_premium_stop"
            else "distance"
        )
        self._logger.info(
            "OPTION_TRADE_PLAN_MATERIALIZED symbol=%s entry=%.2f sl=%s tp=%s source=%s",
            signal.symbol,
            entry_price,
            signal.stop_loss,
            signal.take_profit,
            final_md.get("option_trade_plan_source"),
        )
        return dataclasses.replace(signal, metadata=final_md)

    def _handle_signal(
        self,
        signal: Signal,
        price: float,
        timestamp: datetime,
        *,
        trace_id: str | None = None,
    ) -> SignalExecutionResult:
        """
        Handle signal execution with comprehensive error handling.

        ✅ FIX: Added early time guard to prevent processing outside market hours.
        """
        # ═══════════════════════════════════════════════════════════
        # 🛡️ FIX: EARLY TIME GUARD (Check BEFORE any processing)
        # ═══════════════════════════════════════════════════════════

        exchange_open = is_market_hours_cached()
        if not bool(exchange_open):
            self._logger.info(
                "RUNNER_SIGNAL_DECISION",
                extra={
                    "event": "RUNNER_SIGNAL_DECISION",
                    "symbol": signal.symbol,
                    "action": signal.action,
                    "proceed_to_order": False,
                    "reason": "outside_market_hours",
                    "trace_id": trace_id,
                },
            )
            return SignalExecutionResult(
                False, "outside_market_hours", details={"trace_id": trace_id}
            )
        mode = str(os.getenv("EXECUTION_MODE", "SHADOW")).strip().upper()
        is_live_mode = mode in {"LIVE", "LIVE_SIMULATION"} or (
            str(os.getenv("ENABLE_LIVE", "false")).strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if is_live_mode and not bool(self._runtime_data_hard_ready):
            self._logger.info(
                "RUNNER_BLOCKED_RUNTIME_READINESS",
                extra={
                    "event": "RUNNER_BLOCKED_RUNTIME_READINESS",
                    "stage": "handle_signal",
                    "runtime_data_hard_ready": bool(self._runtime_data_hard_ready),
                    "runtime_evaluation_ready": bool(self._runtime_evaluation_ready),
                    "runtime_live_orders_armed": bool(self._runtime_live_orders_armed),
                    "runtime_readiness_reason": self._runtime_readiness_reason,
                    "trace_id": trace_id,
                },
            )
            self._emit_runner_eval_decision(
                symbol=self._normalize_symbol(signal.symbol),
                stage="handle_signal",
                reason=str(self._runtime_readiness_reason or "runtime_data_not_ready"),
                allowed=False,
                trace_id=trace_id,
                readiness={},
            )
            return SignalExecutionResult(False, "runtime_data_not_ready")
        self._logger.info(
            "RUNNER_SIGNAL_DECISION",
            extra={
                "event": "RUNNER_SIGNAL_DECISION",
                "symbol": signal.symbol,
                "action": signal.action,
                "proceed_to_order": True,
                "reason": "market_hours_open",
                "trace_id": trace_id,
            },
        )
        # ═══════════════════════════════════════════════════════════

        self._logger.info(
            f"🔴 1. SIGNAL HANDLER ENTERED: {signal.symbol} {signal.action}"
        )

        base_symbol = ""
        try:
            action = signal.action
            base_symbol = self._normalize_symbol(signal.symbol)
            trade_symbol = base_symbol
            trade_price = price

            if action in {"BUY", "SELL"}:
                return self._handle_entry_signal(
                    signal,
                    base_symbol,
                    trade_symbol,
                    trade_price,
                    timestamp,
                    trace_id=trace_id,
                )

            elif action in {"CLOSE_LONG", "CLOSE_SHORT"}:
                self._transition_execution_state(
                    base_symbol, ExecutionState.EXIT_PENDING
                )
                self._handle_exit_signal(
                    signal, base_symbol, trade_symbol, trade_price, timestamp
                )
                return SignalExecutionResult(
                    True, "exit_submitted", details={"trace_id": trace_id}
                )

            return SignalExecutionResult(
                False,
                "unsupported_action",
                details={"trace_id": trace_id, "action": action},
            )

        except Exception as exc:
            self._logger.error(f"🔴 HANDLER CRASHED: {exc}", exc_info=True)
            if base_symbol:
                try:
                    self._record_trade(
                        base_symbol,
                        TradeRecord(
                            timestamp, signal.action, 0, price, "error", str(exc)
                        ),
                    )
                except Exception as e:
                    LOGGER.exception("[CRITICAL] unhandled exception", exc_info=True)
                    self._logger.error(
                        "Failure in _handle_signal: %s", e, exc_info=True
                    )
            return SignalExecutionResult(
                False,
                "exception",
                details={"trace_id": trace_id, "error": str(exc)},
            )

    def _broker_reports_symbol_flat(self, symbol: str) -> bool:
        """Return True only when the validated PositionManager snapshot proves flat."""

        exposure_getter = getattr(self._position_manager, "broker_exposure_state", None)
        if not callable(exposure_getter):
            return False
        try:
            exposure = exposure_getter(symbol)
        except Exception:
            return False
        return exposure in (BrokerExposureState.FLAT, BrokerExposureState.ABSENT)

    def _adopt_orphan_positions(self) -> None:
        """
        Auto-adopt orphan positions with default risk management.

        ✅ PRODUCTION FIX (Feb 2, 2026):
        - Uses is_symbol_managed() instead of get_bracket(symbol)
        - Uses attach_orphan_position() instead of non-existent create_bracket()
        - Better logging and error handling
        """
        if not self._position_manager:
            return

        if not self._bracket_manager:
            self._logger.debug("BracketManager not available, skipping orphan adoption")
            return

        positions = self._position_manager.get_all_positions()
        adopted_count = 0

        for pos in positions or []:
            try:
                symbol = getattr(pos, "symbol", "")
                if not symbol:
                    continue
                if not is_strategy_instrument(symbol):
                    continue
                if symbol in self._active_orphan_guards:
                    continue

                # Ownership is determined by the durable bracket lifecycle, not by
                # optional strategy/tag attributes that broker-reconciled Position
                # objects do not carry.

                # 1. Determine Side & Quantity Safely
                raw_qty = int(getattr(pos, "quantity", 0) or 0)
                qty = abs(raw_qty)

                # Use 'side' attr if available, else infer from sign
                side = getattr(pos, "side", None)
                if not side:
                    side = "SHORT" if raw_qty < 0 else "LONG"

                entry = float(
                    getattr(pos, "entry_price", 0)
                    or getattr(pos, "avg_price", 0)
                    or getattr(pos, "average_price", 0)
                    or 0
                )

                if qty <= 0 or entry <= 0:
                    continue

                exposure_getter = getattr(
                    self._position_manager, "broker_exposure_state", None
                )
                try:
                    exposure = (
                        exposure_getter(symbol)
                        if callable(exposure_getter)
                        else BrokerExposureState.UNKNOWN
                    )
                except Exception:
                    exposure = BrokerExposureState.UNKNOWN
                lifecycle = classify_symbol_lifecycle(
                    symbol,
                    bracket_manager=self._bracket_manager,
                    local_position_present=True,
                    broker_exposure_state=exposure,
                )
                if lifecycle in (
                    SymbolLifecycleClassification.EXIT_CONVERGING,
                    SymbolLifecycleClassification.PENDING_ENTRY,
                    SymbolLifecycleClassification.PROTECTED_OPEN,
                    SymbolLifecycleClassification.GHOST_FLAT,
                ):
                    continue
                if exposure in (BrokerExposureState.FLAT, BrokerExposureState.ABSENT):
                    continue
                if (
                    exposure == BrokerExposureState.UNKNOWN
                    or lifecycle == SymbolLifecycleClassification.UNRESOLVED
                ):
                    snapshot_getter = getattr(
                        self._position_manager, "broker_exposure_snapshot", None
                    )
                    snapshot = snapshot_getter() if callable(snapshot_getter) else {}
                    self._logger.warning(
                        "ORPHAN_ADOPTION_DEFERRED_BROKER_UNKNOWN symbol=%s exposure_state=%s lifecycle=%s snapshot_age_seconds=%s snapshot_fresh=%s",
                        symbol,
                        getattr(exposure, "value", str(exposure)),
                        getattr(lifecycle, "value", str(lifecycle)),
                        (
                            snapshot.get("age_seconds")
                            if isinstance(snapshot, dict)
                            else None
                        ),
                        snapshot.get("fresh") if isinstance(snapshot, dict) else None,
                        extra={
                            "event": "ORPHAN_ADOPTION_DEFERRED_BROKER_UNKNOWN",
                            "symbol": symbol,
                            "exposure_state": getattr(exposure, "value", str(exposure)),
                            "lifecycle": getattr(lifecycle, "value", str(lifecycle)),
                            "snapshot_age_seconds": (
                                snapshot.get("age_seconds")
                                if isinstance(snapshot, dict)
                                else None
                            ),
                            "snapshot_fresh": (
                                snapshot.get("fresh")
                                if isinstance(snapshot, dict)
                                else None
                            ),
                        },
                    )
                    continue
                if self._bracket_manager.is_symbol_managed(symbol):
                    continue  # Existing pending/active lifecycle owns the position.

                # Add the in-flight guard only after all early classification checks.
                # Every path below is covered by the existing finally block.
                self._active_orphan_guards.add(symbol)
                now = time.time()
                if symbol in self._orphan_retry_last_attempt:
                    if now - self._orphan_retry_last_attempt[symbol] < 10:
                        self._active_orphan_guards.discard(symbol)
                        continue
                if self._orphan_retry_count.get(symbol, 0) >= 3:
                    self._logger.error(
                        "Orphan adoption disabled after max retries: %s", symbol
                    )
                    self._active_orphan_guards.discard(symbol)
                    continue

                # 3. Log the adoption
                self._logger.warning(
                    f"🔧 AUTO-ADOPTING ORPHAN: {symbol} ({side}) | "
                    f"Qty={qty} | Entry={entry:.2f}"
                )

                # ═══════════════════════════════════════════════════════════════
                # ✅ FIX #2: Use attach_orphan_position() instead of create_bracket()
                # ═══════════════════════════════════════════════════════════════
                try:
                    bracket_id = self._bracket_manager.attach_orphan_position(
                        symbol=symbol, side=side, qty=qty, entry_price=entry
                    )
                    self._orphan_retry_count.pop(symbol, None)
                    self._orphan_retry_last_attempt.pop(symbol, None)
                    adopted_count += 1
                    self._logger.info(
                        f"✅ Orphan protected: {symbol} | Bracket={bracket_id}"
                    )

                except Exception:
                    self._orphan_retry_count[symbol] = (
                        self._orphan_retry_count.get(symbol, 0) + 1
                    )
                    self._orphan_retry_last_attempt[symbol] = now
                    self._logger.exception("Failed orphan adoption")
                finally:
                    self._active_orphan_guards.discard(symbol)

            except Exception as e:
                self._active_orphan_guards.discard(symbol)
                self._logger.error(f"❌ Error processing position: {e}")

        if adopted_count > 0:
            self._logger.info(
                f"📊 Orphan Adoption Complete: {adopted_count} positions protected"
            )


    def _handle_entry_signal(
        self,
        signal: Signal,
        base_symbol: str,
        trade_symbol: str,
        trade_price: float,
        timestamp: datetime,
        *,
        trace_id: str | None = None,
    ) -> SignalExecutionResult:
        """
        Handle entry signal execution with comprehensive safeguards.

        Production-grade protections:
        1. Entry lock (atomic execution)
        2. Order-in-flight check
        3. Signal debounce
        4. Position check (no pyramiding)
        5. Risk validation
        """

        # ═══════════════════════════════════════════════════════════════
        # 🛡️ GUARD 0: ATOMIC ENTRY LOCK
        # Prevents race conditions when multiple ticks trigger signals
        # ═══════════════════════════════════════════════════════════════
        if not self._entry_lock.acquire(blocking=False):
            self._logger.debug(
                f"🛡️ ENTRY LOCK BUSY: {base_symbol} | " "Another entry being processed",
                extra={"event": "entry_lock_busy", "symbol": base_symbol},
            )
            return SignalExecutionResult(False, "entry_lock_busy")

        try:
            return self._handle_entry_signal_inner(
                signal,
                base_symbol,
                trade_symbol,
                trade_price,
                timestamp,
                trace_id=trace_id,
            )
        finally:
            self._entry_lock.release()

    def _apply_directional_signal_dedup(
        self,
        *,
        signal: Signal,
        metadata: dict[str, Any],
        underlying: str,
        now_epoch: float,
        selected_symbol: str,
        option_side: str,
        selected_snapshot: dict[str, Any],
        trace_id: str | None = None,
    ) -> SignalExecutionResult | None:
        reason = str(signal.reason or "unknown")
        key = self._directional_dedup_key(
            underlying=underlying, option_side=option_side, reason=reason
        )
        prev = self._signal_attempt_debounce_state.get(key)
        if isinstance(prev, dict) and str(prev.get("status") or "") == "uncertain":
            expires_at = float(prev.get("expires_at") or 0.0)
            if expires_at > 0.0 and now_epoch >= expires_at:
                self._signal_attempt_debounce_state.pop(key, None)
                prev = None
        # Dedup improvement is based on executable economics/market quality,
        # never synthetic strategy-ranking values.
        net_rr_raw = metadata.get("candidate_net_rr")
        if net_rr_raw is None:
            net_rr_raw = metadata.get("candidate_rr")
        net_rr = float(net_rr_raw) if net_rr_raw is not None else 0.0
        tradable_quote = bool(metadata.get("tradable_quote"))
        spread_pct_raw = metadata.get("candidate_spread_pct")
        if spread_pct_raw is None:
            spread_pct_raw = metadata.get("spread_pct")
        spread_pct = float(spread_pct_raw) if spread_pct_raw is not None else 999.0
        tick_age_ms = resolve_tick_age_ms(
            {
                "tick_age_ms": (
                    metadata.get("candidate_tick_age_ms")
                    if metadata.get("candidate_tick_age_ms") is not None
                    else metadata.get("tick_age_ms")
                ),
                "tick_age_s": (
                    metadata.get("candidate_tick_age_s")
                    if metadata.get("candidate_tick_age_s") is not None
                    else metadata.get("tick_age_s")
                ),
                "quote_age_ms": metadata.get("quote_age_ms"),
                "quote_age_s": metadata.get("quote_age_s"),
                "last_tick_age_ms": metadata.get("last_tick_age_ms"),
                "market_data_age_ms": metadata.get("market_data_age_ms"),
            }
        )
        if tick_age_ms is None:
            tick_age_ms = _CANDIDATE_RANK_MISSING_TICK_AGE_MS
        depth_available = bool(
            selected_snapshot.get("depth_available") or selected_snapshot.get("depth")
        )
        premium_ok = bool(selected_snapshot.get("premium_within_range", True))
        distance_raw = selected_snapshot.get("distance_from_atm")
        if distance_raw is None:
            distance_raw = selected_snapshot.get("strike_distance_from_atm")
        if distance_raw is None:
            distance_raw = metadata.get("strike_distance_from_atm")
        if distance_raw is None:
            # Derive from strikes rather than falling back to the 999 sentinel:
            # the snapshot rarely carries an explicit distance, so every
            # candidate reported distance_from_atm=999.0 in production. Only a
            # genuinely ATM strike may become 0.
            distance_raw = _derive_strike_distance_from_atm(
                selected_symbol, selected_snapshot, metadata
            )
        # 999.0 remains the last-resort "unknown" marker when neither an
        # explicit distance nor both strikes are resolvable.
        distance_atm = abs(float(distance_raw)) if distance_raw is not None else 999.0
        ranking_fields = {
            "net_rr": net_rr,
            "tradable_quote": tradable_quote,
            "spread_pct": spread_pct,
            "tick_age_ms": tick_age_ms,
            "depth_available": depth_available,
            "premium_within_range": premium_ok,
            "distance_from_atm": distance_atm,
        }
        rejected_symbols: list[str] = []
        snapshots = metadata.get("candidate_snapshots")
        if isinstance(snapshots, list):
            rejected_symbols = [
                str(snap.get("symbol"))
                for snap in snapshots
                if isinstance(snap, dict)
                and normalize_symbol(str(snap.get("symbol") or ""))
                != normalize_symbol(selected_symbol)
            ]
        bid_raw = selected_snapshot.get("bid")
        ask_raw = selected_snapshot.get("ask")
        try:
            bid = float(bid_raw) if bid_raw is not None else 0.0
        except (TypeError, ValueError):
            bid = 0.0
        try:
            ask = float(ask_raw) if ask_raw is not None else 0.0
        except (TypeError, ValueError):
            ask = 0.0
        mode_snapshot = self._resolve_execution_mode_snapshot()
        is_live_depth_required = bool(mode_snapshot.is_live_mode) and not _env_flag(
            "RUNNER_ALLOW_LIVE_DEPTH_FALLBACK", default=False
        )
        strict_depth = is_live_depth_required or _env_flag(
            "STRICT_OPTION_DEPTH_FOR_PAPER", default=False
        )
        max_spread_pct = float(
            os.getenv("ORDER_MAX_SPREAD_PCT", os.getenv("SPREAD_MAX_PCT", "10.0"))
            or "10.0"
        )
        invalid_spread = (
            spread_pct_raw is None or spread_pct < 0 or spread_pct > max_spread_pct
        )
        # A fresh quote with valid bid/ask and acceptable spread is executable even
        # when the full broker depth array is absent. depth_available=False alone
        # must NOT reject unless REQUIRE_FULL_DEPTH_FOR_EXECUTION is explicitly set.
        # The real tradability checks (tradable_quote, bid/ask > 0, ask > bid, spread)
        # are preserved.
        require_full_depth = _env_flag(
            "REQUIRE_FULL_DEPTH_FOR_EXECUTION", default=False
        )
        bid_ask_invalid = (
            not tradable_quote or bid <= 0 or ask <= 0 or ask <= bid or invalid_spread
        )
        depth_blocks = require_full_depth and not depth_available
        if strict_depth and (bid_ask_invalid or depth_blocks):
            reject_reason = (
                "candidate_depth_missing"
                if depth_blocks and not bid_ask_invalid
                else "candidate_quote_not_tradable"
            )
            self._logger.info(
                "EXECUTION_CANDIDATE_REJECTED symbol=%s reason=%s tradable_quote=%s depth_available=%s bid=%s ask=%s spread_pct=%s require_full_depth=%s trace_id=%s",
                selected_symbol,
                reject_reason,
                tradable_quote,
                depth_available,
                bid,
                ask,
                spread_pct_raw,
                require_full_depth,
                trace_id,
                extra={
                    "event": "EXECUTION_CANDIDATE_REJECTED",
                    "symbol": selected_symbol,
                    "reason": reject_reason,
                    "tradable_quote": tradable_quote,
                    "depth_available": depth_available,
                    "bid": bid,
                    "ask": ask,
                    "spread_pct": spread_pct_raw,
                    "require_full_depth": require_full_depth,
                    "trace_id": trace_id,
                },
            )
            return SignalExecutionResult(
                False,
                reject_reason,
                details={
                    "selected_symbol": selected_symbol,
                    "ranking_fields": ranking_fields,
                },
            )

        self._logger.info(
            "SIGNAL_CANDIDATE_SELECTED direction=%s selected_symbol=%s rejected_symbols=%s ranking_fields=%s",
            option_side,
            selected_symbol,
            rejected_symbols,
            ranking_fields,
        )
        if prev is not None:
            elapsed = now_epoch - float(prev.get("ts", 0.0))
            if elapsed < self._signal_attempt_debounce_seconds:
                prev_fields = (
                    prev.get("ranking_fields")
                    if isinstance(prev.get("ranking_fields"), Mapping)
                    else {}
                )
                previous_key = (
                    float(prev_fields.get("net_rr", float("-inf"))),
                    -float(prev_fields.get("spread_pct", float("inf"))),
                    -float(prev_fields.get("tick_age_ms", float("inf"))),
                    -float(prev_fields.get("distance_from_atm", float("inf"))),
                )
                current_key = (
                    float(net_rr),
                    -float(spread_pct),
                    -float(tick_age_ms),
                    -float(distance_atm),
                )
                if current_key <= previous_key:
                    log_throttled_live(
                        self._logger,
                        logging.INFO,
                        "SIGNAL_ATTEMPT_DEBOUNCE_BLOCKED",
                        f"SIGNAL_ATTEMPT_DEBOUNCE_BLOCKED:{underlying}:{option_side}:{reason}",
                        float(os.getenv("LOG_THROTTLE_DEDUP_SECONDS", "15") or "15"),
                        "SIGNAL_ATTEMPT_DEBOUNCE_CHECK symbol=%s direction=%s allowed=%s age_s=%.2f required_s=%.2f",
                        selected_symbol,
                        option_side,
                        False,
                        elapsed,
                        self._signal_attempt_debounce_seconds,
                        extra={
                            "event": "SIGNAL_ATTEMPT_DEBOUNCE_BLOCKED",
                            "symbol": selected_symbol,
                            "direction": option_side,
                            "allowed": False,
                            "age_s": elapsed,
                            "required_s": self._signal_attempt_debounce_seconds,
                        },
                    )
                    return SignalExecutionResult(False, "signal_attempt_debounce")
        self._signal_attempt_debounce_state[key] = {
            "ts": now_epoch,
            "symbol": selected_symbol,
            "status": "reserved",
            "ranking_fields": ranking_fields,
        }
        return None

    def _handle_entry_signal_inner(
        self,
        signal: Signal,
        base_symbol: str,
        trade_symbol: str,
        trade_price: float,
        timestamp: datetime,
        *,
        trace_id: str | None = None,
    ) -> SignalExecutionResult:
        """Direct order_manager entry path — no ExecutionEngine middleman.

        Args: signal, base_symbol, trade_symbol, trade_price, timestamp.
        Returns: None. Raises: Exception.
        """
        dedup_reserved = False
        dedup_key_context: dict[str, str] | None = None
        try:
            mode_snapshot = self._resolve_execution_mode_snapshot()
            is_live_mode = mode_snapshot.is_live_mode
            execution_mode = mode_snapshot.execution_mode
            candidate = None
            ranked_candidates = []
            selected_snapshot = {}
            self._logger.debug(
                "Entered StrategyRunner._handle_entry_signal_inner (Direct OrderManager Flow)",
                extra={"event": "entry_signal_inner", "symbol": base_symbol},
            )

            if not self._order_manager:
                self._logger.error(
                    "ORDER_BLOCKED: order_manager is None — cannot execute entry for %s",
                    base_symbol,
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "order_manager_missing")

            qty = int(signal.quantity or 0)
            if qty <= 0:
                self._logger.critical(
                    "ORDER_BLOCKED: invalid quantity=%s for %s", qty, base_symbol
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "invalid_quantity")

            self._logger.info(
                "ENTRY_EXECUTION_MODE_RESOLVED symbol=%s trace_id=%s is_live_mode=%s execution_mode=%s env_live_enabled=%s paper_enabled=%s shadow_mode_enabled=%s order_manager_live=%s",
                base_symbol,
                trace_id,
                is_live_mode,
                execution_mode,
                mode_snapshot.env_live_enabled,
                mode_snapshot.paper_enabled,
                mode_snapshot.shadow_mode_enabled,
                mode_snapshot.order_manager_live,
            )

            # Cooldown + burst guard
            now_epoch = time.time()
            underlying = self._extract_underlying(base_symbol) or base_symbol
            if is_live_mode and not self._is_tradable_symbol(base_symbol):
                self._logger.info(
                    "ORDER_PATH_BLOCKED reason=non_option_symbol symbol=%s trace_id=%s",
                    base_symbol,
                    trace_id,
                    extra={
                        "event": "ORDER_PATH_BLOCKED",
                        "reason": "non_option_symbol",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                    },
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "non_option_symbol")
            reason_key = str(signal.reason or "unknown")
            initial_option_side = infer_option_side(
                trade_symbol or base_symbol or signal.symbol,
                getattr(signal, "metadata", {}) or {},
            )
            underlying_reason_key = self._reason_order_cooldown_key(
                underlying=underlying,
                option_side=initial_option_side,
                reason_key=reason_key,
            )
            setup_id = str((getattr(signal, "metadata", {}) or {}).get("setup_id") or "").strip()
            reject_scope = setup_id or f"{base_symbol}:{reason_key}"
            reject_cooldown_key = f"{reject_scope}:structural_contract_rejected"
            # A hard quality rejection belongs to the structural setup. Merely
            # waiting 15 seconds must not let the identical setup repeatedly
            # sample noisy context until one snapshot passes. A genuinely new
            # setup_id escapes this veto immediately.
            signal_reject_seconds = float(
                os.getenv("SIGNAL_REJECT_COOLDOWN_SECONDS", "15") or "15"
            )
            setup_reject_seconds = float(
                os.getenv("SETUP_REJECT_COOLDOWN_SECONDS", "900") or "900"
            )
            required_reject_seconds = (
                setup_reject_seconds if setup_id else signal_reject_seconds
            )
            reject_last_ts = self._signal_reject_cooldown_ts.get(reject_cooldown_key)
            if reject_last_ts is not None and (
                now_epoch - float(reject_last_ts)
            ) < required_reject_seconds:
                reject_age = now_epoch - float(reject_last_ts)
                required_seconds = required_reject_seconds
                self._logger.info(
                    "SIGNAL_REJECT_COOLDOWN_ACTIVE symbol=%s reason=%s trace_id=%s",
                    base_symbol,
                    "structural_contract_rejected",
                    trace_id,
                )
                self._logger.info(
                    "STRUCTURAL_REJECT_COOLDOWN_BLOCKED symbol=%s trace_id=%s cooldown_key=%s age_seconds=%.2f required_seconds=%.2f remaining_seconds=%.2f reason_key=%s underlying=%s strategy=%s last_ts=%.3f now_epoch=%.3f",
                    base_symbol,
                    trace_id,
                    reject_cooldown_key,
                    reject_age,
                    required_seconds,
                    max(0.0, required_seconds - reject_age),
                    reason_key,
                    underlying,
                    reason_key,
                    float(reject_last_ts),
                    now_epoch,
                    extra={
                        "event": "STRUCTURAL_REJECT_COOLDOWN_BLOCKED",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "cooldown_key": reject_cooldown_key,
                        "age_seconds": reject_age,
                        "required_seconds": required_seconds,
                        "remaining_seconds": max(0.0, required_seconds - reject_age),
                        "reason_key": reason_key,
                        "underlying": underlying,
                        "strategy": reason_key,
                        "last_ts": float(reject_last_ts),
                        "now_epoch": now_epoch,
                    },
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(
                    False, "structural_reject_cooldown"
                )
            underlying_last_ts = self._underlying_last_signal_ts.get(underlying)
            reason_last_ts = self._reason_last_signal_ts.get(underlying_reason_key)
            underlying_age = (
                None
                if underlying_last_ts is None
                else now_epoch - float(underlying_last_ts)
            )
            reason_age = (
                None if reason_last_ts is None else now_epoch - float(reason_last_ts)
            )
            self._logger.info(
                "STRATEGY_REASON_ORDER_COOLDOWN_CHECK symbol=%s cooldown_key=%s age_seconds=%s required_seconds=%.2f allowed=%s reason=%s trace_id=%s",
                base_symbol,
                underlying_reason_key,
                f"{reason_age:.2f}" if reason_age is not None else None,
                self._reason_signal_cooldown_seconds,
                (
                    True
                    if reason_age is None
                    else reason_age >= self._reason_signal_cooldown_seconds
                ),
                "first_trade_for_key" if reason_age is None else "cooldown_elapsed",
                trace_id,
            )
            self._logger.info(
                "UNDERLYING_ORDER_COOLDOWN_CHECK symbol=%s cooldown_key=%s age_seconds=%s required_seconds=%.2f allowed=%s reason=%s trace_id=%s",
                base_symbol,
                underlying,
                f"{underlying_age:.2f}" if underlying_age is not None else None,
                self._underlying_signal_cooldown_seconds,
                (
                    True
                    if underlying_age is None
                    else underlying_age >= self._underlying_signal_cooldown_seconds
                ),
                "first_trade_for_key" if underlying_age is None else "cooldown_elapsed",
                trace_id,
            )
            if (
                underlying_age is not None
                and underlying_age < self._underlying_signal_cooldown_seconds
            ):
                self._logger.info(
                    "COOLDOWN_REJECTED reason=underlying_cooldown symbol=%s underlying=%s reason_key=%s cooldown_key=%s last_ts=%.3f now_epoch=%.3f age_seconds=%.2f required_seconds=%.2f",
                    base_symbol,
                    underlying,
                    reason_key,
                    underlying,
                    underlying_last_ts,
                    now_epoch,
                    underlying_age,
                    self._underlying_signal_cooldown_seconds,
                )
                self._logger.info(
                    "UNDERLYING_ORDER_COOLDOWN_BLOCKED symbol=%s trace_id=%s cooldown_key=%s age_seconds=%.2f required_seconds=%.2f remaining_seconds=%.2f reason_key=%s underlying=%s strategy=%s last_ts=%.3f now_epoch=%.3f",
                    base_symbol,
                    trace_id,
                    underlying,
                    underlying_age,
                    self._underlying_signal_cooldown_seconds,
                    max(0.0, self._underlying_signal_cooldown_seconds - underlying_age),
                    reason_key,
                    underlying,
                    reason_key,
                    float(underlying_last_ts),
                    now_epoch,
                    extra={
                        "event": "UNDERLYING_ORDER_COOLDOWN_BLOCKED",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "cooldown_key": underlying,
                        "age_seconds": underlying_age,
                        "required_seconds": self._underlying_signal_cooldown_seconds,
                        "remaining_seconds": max(
                            0.0,
                            self._underlying_signal_cooldown_seconds - underlying_age,
                        ),
                        "reason_key": reason_key,
                        "underlying": underlying,
                        "strategy": reason_key,
                        "last_ts": float(underlying_last_ts),
                        "now_epoch": now_epoch,
                    },
                )
                log_throttled(
                    self._logger,
                    f"runner_underlying_cd_{underlying}",
                    "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                    interval_sec=self._cooldown_log_throttle_seconds,
                    level=logging.INFO,
                    extra={
                        "event": "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                        "symbol": base_symbol,
                        "reason": "underlying_cooldown",
                    },
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "underlying_cooldown")
            if (
                reason_age is not None
                and reason_age < self._reason_signal_cooldown_seconds
            ):
                self._logger.info(
                    "COOLDOWN_REJECTED reason=reason_cooldown symbol=%s underlying=%s reason_key=%s cooldown_key=%s last_ts=%.3f now_epoch=%.3f age_seconds=%.2f required_seconds=%.2f",
                    base_symbol,
                    underlying,
                    reason_key,
                    underlying_reason_key,
                    reason_last_ts,
                    now_epoch,
                    reason_age,
                    self._reason_signal_cooldown_seconds,
                )
                self._logger.info(
                    "STRATEGY_REASON_ORDER_COOLDOWN_BLOCKED symbol=%s trace_id=%s cooldown_key=%s age_seconds=%.2f required_seconds=%.2f remaining_seconds=%.2f reason_key=%s underlying=%s strategy=%s last_ts=%.3f now_epoch=%.3f",
                    base_symbol,
                    trace_id,
                    underlying_reason_key,
                    reason_age,
                    self._reason_signal_cooldown_seconds,
                    max(0.0, self._reason_signal_cooldown_seconds - reason_age),
                    reason_key,
                    underlying,
                    reason_key,
                    float(reason_last_ts),
                    now_epoch,
                    extra={
                        "event": "STRATEGY_REASON_ORDER_COOLDOWN_BLOCKED",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "cooldown_key": underlying_reason_key,
                        "age_seconds": reason_age,
                        "required_seconds": self._reason_signal_cooldown_seconds,
                        "remaining_seconds": max(
                            0.0, self._reason_signal_cooldown_seconds - reason_age
                        ),
                        "reason_key": reason_key,
                        "underlying": underlying,
                        "strategy": reason_key,
                        "last_ts": float(reason_last_ts),
                        "now_epoch": now_epoch,
                    },
                )
                log_throttled(
                    self._logger,
                    f"runner_reason_cd_{reason_key}",
                    "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                    interval_sec=self._cooldown_log_throttle_seconds,
                    level=logging.INFO,
                    extra={
                        "event": "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                        "symbol": base_symbol,
                        "reason": "reason_cooldown",
                    },
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "reason_cooldown")
            while (
                self._order_attempt_window
                and (now_epoch - self._order_attempt_window[0]) > 60.0
            ):
                self._order_attempt_window.popleft()
            if len(self._order_attempt_window) >= self._max_order_attempts_per_minute:
                oldest_attempt_age_s = (
                    None
                    if not self._order_attempt_window
                    else now_epoch - self._order_attempt_window[0]
                )
                self._logger.info(
                    "ORDER_ATTEMPT_RATE_LIMIT_BLOCKED symbol=%s trace_id=%s cooldown_key=%s age_seconds=%s required_seconds=%.2f remaining_seconds=%s reason_key=%s underlying=%s strategy=%s last_ts=%s now_epoch=%.3f attempts_last_60s=%s max_order_attempts_per_minute=%s oldest_attempt_age_s=%s",
                    base_symbol,
                    trace_id,
                    "order_attempt_window",
                    oldest_attempt_age_s,
                    60.0,
                    None,
                    reason_key,
                    underlying,
                    reason_key,
                    None,
                    now_epoch,
                    len(self._order_attempt_window),
                    self._max_order_attempts_per_minute,
                    oldest_attempt_age_s,
                    extra={
                        "event": "ORDER_ATTEMPT_RATE_LIMIT_BLOCKED",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "cooldown_key": "order_attempt_window",
                        "age_seconds": oldest_attempt_age_s,
                        "required_seconds": 60.0,
                        "remaining_seconds": None,
                        "reason_key": reason_key,
                        "underlying": underlying,
                        "strategy": reason_key,
                        "last_ts": None,
                        "now_epoch": now_epoch,
                        "attempts_last_60s": len(self._order_attempt_window),
                        "max_order_attempts_per_minute": self._max_order_attempts_per_minute,
                        "oldest_attempt_age_s": oldest_attempt_age_s,
                    },
                )
                log_throttled(
                    self._logger,
                    "runner_order_attempt_rate",
                    "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                    interval_sec=300.0,
                    level=logging.INFO,
                    extra={
                        "event": "RUNNER_SIGNAL_SUPPRESSED_EXECUTION_HALTED",
                        "symbol": base_symbol,
                        "reason": "max_order_attempts_per_minute",
                    },
                )
                self._reset_execution_state(base_symbol)
                return SignalExecutionResult(False, "max_order_attempts_per_minute")
            metadata = dict(signal.metadata or {})
            decision_research_context: dict[str, Any] | None = None
            # Signal metadata is external to the runner; only this invocation may
            # stamp a replacement after every strict replacement guard passes.
            metadata.pop("_runner_approved_replacement_symbol", None)
            reject_cooldown_result = self._execution_reject_cooldown_result(
                base_symbol, reason_key, now_epoch, trace_id
            )
            if reject_cooldown_result is not None:
                self._reset_execution_state(base_symbol)
                return reject_cooldown_result
            candidate_ready_before = None
            candidate_ready_after = None
            selected_candidate_trace = None

            def _trace(
                stop_reason: str,
                executor_called: bool = False,
                risk_allowed: bool = False,
            ) -> None:
                self._logger.info(
                    "TRADING_PATH_TRACE symbol=%s strategy_name=%s live_orders_armed=%s selected_or_near_atm=%s history_bars_effective=%s signal_generated=%s consensus_side=%s direction_contract=%s setup_contract=%s confirmation_contract=%s candidate_selected=%s candidate_snapshots_present=%s selected_candidate=%s candidate_ready_before=%s candidate_ready_after=%s risk_allowed=%s executor_called=%s stop_reason=%s",
                    signal.symbol,
                    metadata.get("strategy_name")
                    or metadata.get("strategy")
                    or signal.reason,
                    bool(self._runtime_live_orders_armed),
                    bool(
                        metadata.get("candidate_selected")
                        or metadata.get("is_selected_option")
                    ),
                    metadata.get("history_bars_effective"),
                    True,
                    infer_option_side(signal.symbol, metadata),
                    metadata.get("direction_contract"),
                    metadata.get("setup_contract"),
                    metadata.get("confirmation_contract"),
                    bool(
                        metadata.get("candidate_selected")
                        or metadata.get("is_selected_option")
                    ),
                    isinstance(metadata.get("candidate_snapshots"), list)
                    and bool(metadata.get("candidate_snapshots")),
                    selected_candidate_trace,
                    candidate_ready_before,
                    candidate_ready_after,
                    risk_allowed,
                    executor_called,
                    stop_reason,
                )

            self._logger.info(
                "ORDER_PATH_ENTERED symbol=%s reason=%s live_orders_armed=%s trace_id=%s",
                base_symbol,
                reason_key,
                bool(self._runtime_live_orders_armed),
                trace_id,
            )
            option_side = infer_option_side(signal.symbol, metadata)
            if is_live_mode and option_side == "UNKNOWN":
                self._reset_execution_state(base_symbol)
                _trace("unknown_option_side")
                return SignalExecutionResult(False, "unknown_option_side")
            candidate_snapshots_obj = metadata.get("candidate_snapshots")
            is_directional_option = option_side in {"CE", "PE"}
            # Candidate ranking and final order validation must observe one
            # immutable active-contract generation, including symbol/token
            # bindings, not a mix of pre/post-rotation legacy fields.
            candidate_contract_generation = (
                self._current_active_contract_selection()
                if is_live_mode and is_directional_option
                else None
            )
            if signal.action == "BUY" and is_directional_option:
                expiry_blocked, expiry_reason = expiry_theta_block()
                if expiry_blocked:
                    self._reset_execution_state(base_symbol)
                    _trace(expiry_reason)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason=expiry_reason,
                        details={
                            "option_side": option_side,
                            "stage": "expiry_day_entry_cutoff",
                        },
                    )
            selected_symbol = normalize_symbol(
                trade_symbol or base_symbol or signal.symbol
            )
            selected_snapshot: dict[str, Any] = {}
            def _reject_after_dedup(
                *,
                reason: str,
                details: Mapping[str, Any] | None = None,
            ) -> SignalExecutionResult:
                if dedup_reserved:
                    self._mark_directional_dedup_failed(
                        underlying=underlying,
                        option_side=option_side,
                        reason=reason_key,
                    )
                self._reset_execution_state(base_symbol)
                rejection_details = dict(details or {})
                rejection_details.setdefault("selected_candidate", selected_candidate_trace)
                rejection_details.setdefault("direction", option_side)
                if decision_research_context:
                    rejection_details.setdefault(
                        "research_context",
                        {
                            **decision_research_context,
                            "decision_stage": "execution",
                            "rejection_stage": "execution",
                        },
                    )
                return self._reject_signal_execution(
                    symbol=base_symbol,
                    trace_id=trace_id,
                    reason=reason,
                    details=rejection_details,
                )

            existing_snapshots = (
                candidate_snapshots_obj
                if isinstance(candidate_snapshots_obj, list)
                else []
            )
            basket_pending = False
            _basket_source = "existing"
            atm_seed = (
                (candidate_contract_generation.atm_strike if candidate_contract_generation else None)
                or metadata.get("atm_strike")
                or self._extract_strike_from_symbol(signal.symbol)
                or self._active_atm_strike
            )
            if is_live_mode and is_directional_option:
                if len(existing_snapshots) <= 1:
                    basket_snapshots, basket_pending, _basket_source = (
                        self._build_candidate_snapshots_sync_safe(
                            symbol=signal.symbol,
                            underlying=underlying,
                            direction_bias=cast(Literal["CE", "PE"], option_side),
                            atm_strike=int(atm_seed) if atm_seed else None,
                            existing_snapshots=existing_snapshots,
                            window_each_side=int(
                                os.getenv("OPTION_STRIKE_WINDOW_EACH_SIDE", "2") or 2
                            ),
                        )
                    )
                    if basket_snapshots and not basket_pending:
                        metadata["candidate_snapshots"] = basket_snapshots
                        candidate_snapshots_obj = basket_snapshots
                        metadata["candidate_basket_source"] = _basket_source
                    elif not basket_pending:
                        self._logger.info(
                            "EXECUTION_CANDIDATE_BASKET_FALLBACK reason=basket_unavailable symbol=%s",
                            signal.symbol,
                            extra={
                                "event": "EXECUTION_CANDIDATE_BASKET_FALLBACK",
                                "reason": "basket_unavailable",
                                "symbol": signal.symbol,
                            },
                        )
            if is_live_mode and is_directional_option:
                if not isinstance(candidate_snapshots_obj, list):
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="candidate_refresh_pending",
                    )
                if basket_pending and len(candidate_snapshots_obj) <= 1:
                    event_loop_active = (
                        _basket_source == "event_loop_active_refresh_pending"
                    )
                    pending_reason = (
                        "event_loop_active_refresh_pending"
                        if event_loop_active
                        else "candidate_snapshot_refresh_pending"
                    )
                    cache_key_versioned = self._execution_candidate_cache_key(
                        underlying=underlying,
                        option_side=cast(Literal["CE", "PE"], option_side),
                        atm_strike=int(atm_seed) if atm_seed else None,
                        version=int(
                            metadata.get("quote_update_version")
                            or metadata.get("live_candle_version")
                            or 0
                        ),
                    )
                    cache_key_fallback_zero = self._execution_candidate_cache_key(
                        underlying=underlying,
                        option_side=cast(Literal["CE", "PE"], option_side),
                        atm_strike=int(atm_seed) if atm_seed else None,
                        version=0,
                    )
                    cache_entry_versioned = self._execution_candidate_basket_cache.get(
                        cache_key_versioned
                    )
                    cache_entry_fallback = self._execution_candidate_basket_cache.get(
                        cache_key_fallback_zero
                    )
                    cache_age_s = None
                    cache_total = 0
                    cache_hit = False
                    for cache_entry in (cache_entry_versioned, cache_entry_fallback):
                        if not cache_entry:
                            continue
                        age_s = max(
                            0.0,
                            time.time() - float(cache_entry.get("created_at") or 0.0),
                        )
                        if age_s > max(
                            0.0, self._execution_candidate_basket_cache_ttl_seconds
                        ):
                            continue
                        cache_snaps = cache_entry.get("snapshots")
                        cache_total = (
                            len(cache_snaps) if isinstance(cache_snaps, list) else 0
                        )
                        cache_age_s = age_s
                        cache_hit = True
                        break
                    details = {
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "underlying": underlying,
                        "option_side": option_side,
                        "candidate_total": len(candidate_snapshots_obj),
                        "basket_source": _basket_source,
                        "event_loop_active": event_loop_active,
                        "existing_snapshot_symbols": [
                            normalize_symbol(str(s.get("symbol") or ""))
                            for s in existing_snapshots
                            if isinstance(s, dict)
                        ],
                        "cache_key_versioned": str(cache_key_versioned),
                        "cache_key_fallback_zero": str(cache_key_fallback_zero),
                        "cache_hit": cache_hit,
                        "cache_age_s": cache_age_s,
                        "cache_total": cache_total,
                        "atm_seed": atm_seed,
                        "active_atm_strike": self._active_atm_strike,
                        "live_orders_armed": bool(self._runtime_live_orders_armed),
                        "selected_ce": self._selected_option_symbol_for_side(
                            "CE", metadata
                        ),
                        "selected_pe": self._selected_option_symbol_for_side(
                            "PE", metadata
                        ),
                        "preparation_attempted": bool(
                            metadata.get("candidate_preparation_attempted")
                        ),
                        "preparation_source": metadata.get(
                            "candidate_preparation_source"
                        ),
                        "preparation_total": int(
                            metadata.get("candidate_preparation_total") or 0
                        ),
                        "reason": pending_reason,
                    }
                    self._logger.info(
                        "CANDIDATE_REFRESH_PENDING_DIAGNOSTICS symbol=%s trace_id=%s underlying=%s option_side=%s candidate_total=%s basket_source=%s reason=%s",
                        base_symbol,
                        trace_id,
                        underlying,
                        option_side,
                        len(candidate_snapshots_obj),
                        _basket_source,
                        pending_reason,
                        extra={
                            "event": "CANDIDATE_REFRESH_PENDING_DIAGNOSTICS",
                            **details,
                        },
                    )
                    self._logger.info(
                        "SIGNAL_DEFERRED_CANDIDATE_REFRESH_PENDING symbol=%s trace_id=%s strategy=%s direction=%s age_ms=%s retry_allowed=%s",
                        base_symbol,
                        trace_id,
                        reason_key,
                        option_side,
                        int(max(0.0, (cache_age_s or 0.0) * 1000.0)),
                        bool(event_loop_active),
                        extra={
                            "event": "SIGNAL_DEFERRED_CANDIDATE_REFRESH_PENDING",
                            "symbol": base_symbol,
                            "signal_id": trace_id,
                            "strategy": reason_key,
                            "direction": option_side,
                            "candidate_refresh_started_at": None,
                            "candidate_refresh_age_ms": int(
                                max(0.0, (cache_age_s or 0.0) * 1000.0)
                            ),
                            "retry_allowed": bool(event_loop_active),
                            "retry_deadline_ms": int(
                                max(
                                    1000.0,
                                    self._execution_candidate_basket_cache_ttl_seconds
                                    * 1000.0,
                                )
                            ),
                        },
                    )
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="candidate_refresh_pending",
                        details=details,
                    )
            if is_live_mode and is_directional_option and not candidate_snapshots_obj:
                signal_symbol = normalize_symbol(signal.symbol)
                selected_ce = self._selected_option_symbol_for_side("CE", metadata)
                selected_pe = self._selected_option_symbol_for_side("PE", metadata)
                strike_distance = float(
                    metadata.get("strike_distance_from_atm") or 999.0
                )
                selected_or_near = (
                    signal_symbol in {selected_ce, selected_pe}
                    or bool(metadata.get("is_selected_option"))
                    or strike_distance
                    <= float(
                        os.getenv("PREMIUM_FALLBACK_MAX_STRIKE_DISTANCE", "100") or 100
                    )
                )
                quote_fresh = self._is_option_symbol_tick_fresh(
                    signal.symbol,
                    max_age_s=app_settings.ORDER_MAX_QUOTE_AGE_MS / 1000.0,
                )
                sl_ok = signal.stop_loss is not None and signal.take_profit is not None
                if selected_or_near and quote_fresh and sl_ok:
                    metadata["candidate_selected"] = True
                    metadata["candidate_symbol"] = signal.symbol
                    metadata["quote_usable_for_order_plan"] = True
                    signal = dataclasses.replace(signal, metadata=metadata)
                else:
                    self._reset_execution_state(base_symbol)
                    _trace("missing_candidate_snapshots")
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="missing_candidate_snapshots",
                    )
            if isinstance(candidate_snapshots_obj, list):
                atm_strike = int(atm_seed or 0)
                if atm_strike <= 0:
                    for snap in candidate_snapshots_obj:
                        if isinstance(snap, dict) and snap.get("atm_strike"):
                            atm_strike = int(snap["atm_strike"])
                            metadata["atm_strike"] = atm_strike
                            break
                if atm_strike <= 0:
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="missing_atm_strike",
                    )
                valid_snapshots = [
                    snap for snap in candidate_snapshots_obj if isinstance(snap, dict)
                ]
                if candidate_contract_generation is not None:
                    generation_symbols = {
                        normalize_symbol(str(symbol))
                        for symbol in (
                            *candidate_contract_generation.option_symbols,
                            candidate_contract_generation.selected_ce,
                            candidate_contract_generation.selected_pe,
                        )
                        if symbol
                    }
                    valid_snapshots = [
                        snap
                        for snap in valid_snapshots
                        if normalize_symbol(str(snap.get("symbol") or ""))
                        in generation_symbols
                    ]
                if (
                    is_live_mode
                    and is_directional_option
                    and valid_snapshots
                    and len(valid_snapshots) <= 1
                ):
                    basket_source = str(
                        metadata.get("candidate_basket_source") or "existing"
                    )
                    self._logger.info(
                        "EXECUTION_SINGLE_CANDIDATE_SCREEN symbol=%s total=%s source=%s",
                        signal.symbol,
                        len(valid_snapshots),
                        basket_source,
                        extra={
                            "event": "EXECUTION_SINGLE_CANDIDATE_SCREEN",
                            "symbol": signal.symbol,
                            "total": len(valid_snapshots),
                            "source": basket_source,
                        },
                    )
                    lone = valid_snapshots[0]
                    lone_symbol = normalize_symbol(str(lone.get("symbol") or ""))
                    distance_raw = lone.get("strike_distance_from_atm")
                    if distance_raw is None:
                        distance_raw = lone.get("distance_from_atm")
                    strike = int(lone.get("strike") or 0)
                    atm = int(
                        lone.get("atm_strike")
                        or metadata.get("atm_strike")
                        or self._extract_strike_from_symbol(signal.symbol)
                        or self._active_atm_strike
                        or 0
                    )
                    if distance_raw is None and strike and atm:
                        strike_distance = abs(strike - atm)
                    else:
                        strike_distance = float(distance_raw or 999.0)
                    is_selected = (
                        bool(lone.get("is_selected_option"))
                        or lone_symbol == selected_symbol
                    )
                    lone_near_atm = bool(
                        self._live_entry_candidate_eligibility(
                            lone_symbol, direction_bias=option_side
                        )[0]
                    )
                    tick_age_ms = resolve_tick_age_ms(lone)
                    tick_age_s = None if tick_age_ms is None else tick_age_ms / 1000.0
                    max_quote_age_s = app_settings.ORDER_MAX_QUOTE_AGE_MS / 1000.0
                    is_fresh = bool(
                        tick_age_s is not None and tick_age_s <= max_quote_age_s
                    )
                    ltp = float(lone.get("ltp") or 0.0)
                    bid = float(lone.get("bid") or 0.0)
                    ask = float(lone.get("ask") or 0.0)
                    bid_ask_ok = bid > 0 and ask > bid
                    allow_ltp_only = _env_flag(
                        "ALLOW_LTP_ONLY_CANDIDATE", default=False
                    )
                    tradable = (
                        bool(lone.get("tradable_quote"))
                        or bid_ask_ok
                        or (
                            allow_ltp_only
                            and bool(lone.get("ltp_only_fallback"))
                            and ltp > 0
                        )
                    )
                    min_option_premium = float(
                        self._trade_candidate_selector.min_option_premium
                    )
                    max_option_premium = float(
                        self._trade_candidate_selector.max_option_premium
                    )
                    premium_dynamic_override = False
                    dynamic_spread_pct = None
                    if ltp < min_option_premium:
                        dynamic_mid = (bid + ask) / 2.0 if bid_ask_ok else 0.0
                        dynamic_spread_pct = (
                            ((ask - bid) / dynamic_mid * 100.0)
                            if dynamic_mid > 0
                            else None
                        )
                        dynamic_near_atm = bool(
                            is_selected
                            or strike_distance
                            <= (
                                50.0
                                * max(
                                    1,
                                    int(
                                        getattr(
                                            self._trade_candidate_selector,
                                            "option_strike_window_each_side",
                                            2,
                                        )
                                        or 2
                                    ),
                                )
                            )
                        )
                        premium_dynamic_override = bool(
                            _env_flag("MIN_OPTION_PREMIUM_DYNAMIC", default=True)
                            and ltp
                            >= float(
                                os.getenv("MIN_OPTION_PREMIUM_DYNAMIC_FLOOR", "25")
                                or "25"
                            )
                            and bid_ask_ok
                            and is_fresh
                            and dynamic_near_atm
                            and dynamic_spread_pct is not None
                            and dynamic_spread_pct
                            <= float(
                                os.getenv(
                                    "MIN_OPTION_PREMIUM_DYNAMIC_MAX_SPREAD_PCT", "0.75"
                                )
                                or "0.75"
                            )
                        )
                    premium_ok = bool(
                        (min_option_premium <= ltp <= max_option_premium)
                        or premium_dynamic_override
                    )
                    if not (
                        (is_selected or lone_near_atm)
                        and is_fresh
                        and tradable
                        and premium_ok
                        and strike_distance
                        <= float(
                            os.getenv("PREMIUM_FALLBACK_MAX_STRIKE_DISTANCE", "100")
                            or 100
                        )
                    ):
                        basket_details = {
                            "symbol": signal.symbol,
                            "trace_id": trace_id,
                            "candidate_total": len(valid_snapshots),
                            "basket_source": basket_source,
                            "lone_symbol": lone_symbol,
                            "is_selected": is_selected,
                            "lone_near_atm": lone_near_atm,
                            "is_fresh": is_fresh,
                            "tradable": tradable,
                            "premium_ok": premium_ok,
                            "strike_distance": strike_distance,
                            "max_distance": float(
                                os.getenv("PREMIUM_FALLBACK_MAX_STRIKE_DISTANCE", "100")
                                or 100
                            ),
                            "ltp": ltp,
                            "bid": bid,
                            "ask": ask,
                            "tick_age_s": tick_age_s,
                            "min_option_premium": min_option_premium,
                            "max_option_premium": max_option_premium,
                            "premium_dynamic_override": premium_dynamic_override,
                            "dynamic_spread_pct": dynamic_spread_pct,
                            "allow_ltp_only_candidate": allow_ltp_only,
                            "reason": "candidate_screen_failed",
                        }
                        self._logger.info(
                            "EXECUTION_CANDIDATE_BASKET_INADEQUATE symbol=%s trace_id=%s lone_symbol=%s reason=%s",
                            signal.symbol,
                            trace_id,
                            lone_symbol,
                            "candidate_screen_failed",
                            extra={
                                "event": "EXECUTION_CANDIDATE_BASKET_INADEQUATE",
                                **basket_details,
                            },
                        )
                        self._reset_execution_state(base_symbol)
                        return self._reject_signal_execution(
                            symbol=base_symbol,
                            trace_id=trace_id,
                            reason="candidate_basket_inadequate",
                            details=basket_details,
                        )
                preferred_stop_for_capacity = signal.stop_loss
                if preferred_stop_for_capacity is None:
                    try:
                        preferred_distance = float(
                            metadata.get("premium_stop_distance") or 0.0
                        )
                        preferred_entry = float(trade_price or 0.0)
                        if (
                            preferred_distance > 0.0
                            and preferred_entry > preferred_distance
                        ):
                            preferred_stop_for_capacity = (
                                preferred_entry - preferred_distance
                            )
                    except (TypeError, ValueError):
                        preferred_stop_for_capacity = None
                contract_bound_bracket = (
                    metadata.get("vwap_structural_invalidation") is True
                    or metadata.get("range_option_flow_verified") is True
                )
                verified_absolute_bracket = (
                    contract_bound_bracket
                    and metadata.get("bracket_anchor_mode") == "absolute_level"
                )
                try:
                    ranked_candidates = (
                        self._trade_candidate_selector.select_ranked_candidates(
                            direction_bias=option_side,
                            atm_strike=atm_strike,
                            snapshots=valid_snapshots,
                            gross_rr=float(metadata.get("premium_target_rr") or 2.0),
                            absolute_bracket=(
                                (signal.symbol, signal.stop_loss, signal.take_profit)
                                if verified_absolute_bracket
                                else None
                            ),
                        )
                    )
                    if candidate_contract_generation is not None:
                        selected_live = normalize_symbol(
                            candidate_contract_generation.selected_ce
                            if option_side == "CE"
                            else candidate_contract_generation.selected_pe
                        )
                        if metadata.get("_independent_premium_fallback") is True:
                            # This signal was independently evaluated on the
                            # candidate's own completed candles and quotes.
                            # Never remap that thesis to the selected ATM leg.
                            valid_own_signal = (
                                normalize_symbol(
                                    str(metadata.get("_independent_premium_selected_origin") or "")
                                )
                                == selected_live
                                and self._independent_premium_fallback_eligible(signal.symbol)
                            )
                            ranked_candidates = [
                                item
                                for item in ranked_candidates
                                if valid_own_signal
                                and normalize_symbol(item.symbol)
                                == normalize_symbol(signal.symbol)
                            ]
                        elif normalize_symbol(signal.symbol) != selected_live:
                            # A rotated setup must requalify on the current selection.
                            ranked_candidates = [
                                item for item in ranked_candidates
                                if normalize_symbol(item.symbol) == selected_live
                            ]
                    if contract_bound_bracket:
                        # Structural and range proof belong to the qualified
                        # option contract. Never transfer to another strike.
                        ranked_candidates = [
                            item
                            for item in ranked_candidates
                            if normalize_symbol(item.symbol)
                            == normalize_symbol(signal.symbol)
                        ]
                    candidate, candidate_capacity_decisions = (
                        self._select_capital_eligible_candidate(
                            ranked_candidates=ranked_candidates,
                            candidate_snapshots=valid_snapshots,
                            is_live_mode=is_live_mode,
                            trace_id=trace_id,
                            preferred_symbol=signal.symbol,
                            preferred_entry_price=trade_price,
                            preferred_stop_loss=preferred_stop_for_capacity,
                            preferred_stop_is_absolute=bool(
                                signal.stop_loss is not None
                                and verified_absolute_bracket
                            ),
                        )
                    )
                    if candidate is not None:
                        selected_candidate_trace = normalize_symbol(candidate.symbol)
                        selected_decision = candidate_capacity_decisions.get(
                            selected_candidate_trace, {}
                        )
                        candidate_ready_before = selected_decision.get(
                            "execution_ready_before"
                        )
                        candidate_ready_after = selected_decision.get(
                            "execution_ready_after"
                        )
                except Exception as exc:  # noqa: BLE001
                    self._logger.error(
                        "Failure in trade candidate selection: %s",
                        exc,
                        extra={
                            "event": "candidate_selection_error",
                            "symbol": base_symbol,
                            "trace_id": trace_id,
                        },
                        exc_info=exc,
                    )
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="candidate_selection_exception",
                        details={
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "candidate_total": len(valid_snapshots),
                            "direction": option_side,
                            "atm": atm_strike,
                            "trace_id": trace_id,
                        },
                    )
                if candidate is None:
                    capacity_blocked = any(
                        decision.get("reason")
                        in {
                            "minimum_lot_unaffordable",
                            "minimum_lot_risk_unaffordable",
                            "materialized_stop_invalid",
                            "risk_budget_unavailable",
                            "available_balance_unavailable",
                            "executable_quote_unavailable",
                            "lot_size_unresolved",
                        }
                        for decision in candidate_capacity_decisions.values()
                    )
                    if capacity_blocked:
                        self._mark_deterministic_execution_reject_cooldown(
                            symbol=base_symbol,
                            reason_key=reason_key,
                            reason="no_affordable_execution_candidate",
                            now_epoch=now_epoch,
                            broker_attempted=False,
                        )
                        strategy_manager = getattr(self, "_strategy_manager", None)
                        notify_entry_rejected = getattr(
                            strategy_manager, "notify_entry_rejected", None
                        )
                        if callable(notify_entry_rejected):
                            try:
                                notify_entry_rejected(
                                    str(
                                        metadata.get("strategy_name")
                                        or metadata.get("strategy")
                                        or signal.reason
                                        or ""
                                    ),
                                    option_side,
                                    setup_id=(
                                        str(metadata.get("setup_id") or "").strip()
                                        or None
                                    ),
                                    reason="no_affordable_execution_candidate",
                                )
                            except Exception as exc:  # noqa: BLE001 - rejection stands
                                self._logger.error(
                                    "STRATEGY_ENTRY_REJECTED_HOOK_FAILED "
                                    "strategy=%s side=%s reason=%s error=%s",
                                    str(
                                        metadata.get("strategy_name")
                                        or metadata.get("strategy")
                                        or signal.reason
                                        or ""
                                    ),
                                    option_side,
                                    "no_affordable_execution_candidate",
                                    exc,
                                    exc_info=exc,
                                )
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason=(
                            "no_affordable_execution_candidate"
                            if capacity_blocked
                            else "no_execution_ready_candidate"
                        ),
                        details={
                            "candidate_total": len(valid_snapshots),
                            "candidate_ranked": len(ranked_candidates),
                            "candidate_rejects": getattr(
                                self._trade_candidate_selector, "_last_rejects", {}
                            ),
                            "direction": option_side,
                            "atm": atm_strike,
                            "min_option_premium": (
                                self._trade_candidate_selector.min_option_premium
                            ),
                            "max_option_premium": (
                                self._trade_candidate_selector.max_option_premium
                            ),
                            "candidate_capacity_decisions": (
                                candidate_capacity_decisions
                            ),
                        },
                    )
                selected_symbol = normalize_symbol(candidate.symbol)
                original_symbol = normalize_symbol(signal.symbol)
                original_trade_price = float(trade_price or 0.0)
                replacement_blocked_reason: str | None = None
                if selected_symbol != original_symbol:
                    replacement_blocked_reason, replacement_policy = (
                        self._candidate_replacement_contract_guard(
                            original_symbol=original_symbol,
                            selected_symbol=selected_symbol,
                            original_trade_price=original_trade_price,
                            candidate_trade_price=float(
                                getattr(candidate, "entry_price", 0.0) or 0.0
                            ),
                        )
                    )
                    if replacement_blocked_reason is None:
                        replacement_readiness = (
                            self._ensure_symbol_execution_ready_result(
                                selected_symbol, trace_id=trace_id
                            )
                        )
                        if not replacement_readiness.allowed:
                            replacement_blocked_reason = "quote_not_tradable"

                    if replacement_blocked_reason is not None:
                        self._logger.info(
                            "CANDIDATE_REPLACEMENT_BLOCKED original_symbol=%s selected_symbol=%s reason=%s original_premium=%s candidate_premium=%s",
                            original_symbol,
                            selected_symbol,
                            replacement_blocked_reason,
                            original_trade_price,
                            getattr(candidate, "entry_price", None),
                            extra={
                                "event": "CANDIDATE_REPLACEMENT_BLOCKED",
                                "original_symbol": original_symbol,
                                "selected_symbol": selected_symbol,
                                "reason": replacement_blocked_reason,
                                **replacement_policy,
                            },
                        )
                        selected_symbol = original_symbol
                    else:
                        metadata["_runner_approved_replacement_symbol"] = (
                            selected_symbol
                        )
                elif metadata.get("_independent_premium_fallback") is True:
                    # An independently qualified alternative is not a transfer
                    # of the selected ATM contract's thesis. OrderManager still
                    # needs the existing explicit basket-alternative permit to
                    # accept its token; grant it only after rechecking origin,
                    # current selection, and the live own-contract entry gate.
                    current_selected = ""
                    if candidate_contract_generation is not None:
                        current_selected = normalize_symbol(
                            str(
                                candidate_contract_generation.selected_ce
                                if option_side == "CE"
                                else candidate_contract_generation.selected_pe
                            )
                        )
                    if (
                        not current_selected
                        or current_selected == selected_symbol
                        or normalize_symbol(
                            str(metadata.get("_independent_premium_selected_origin") or "")
                        )
                        != current_selected
                        or not self._independent_premium_fallback_eligible(
                            selected_symbol
                        )
                    ):
                        return _reject_after_dedup(
                            reason="independent_premium_fallback_changed",
                            details={"candidate_symbol": selected_symbol},
                        )
                    metadata["_runner_approved_replacement_symbol"] = selected_symbol

                # The final order symbol, candidate, quote snapshot and premium plan
                # are one atomic decision. A rejected replacement must never leak
                # its price/SL/TP into the original instrument.
                candidate = _ranked_candidate_for_symbol(
                    ranked_candidates, selected_symbol
                )
                if candidate is None:
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="final_symbol_candidate_unavailable",
                        details={
                            "original_symbol": original_symbol,
                            "final_symbol": selected_symbol,
                            "replacement_blocked_reason": replacement_blocked_reason,
                        },
                    )
                if selected_symbol != original_symbol:
                    trade_symbol = selected_symbol
                    base_symbol = selected_symbol
                    signal = dataclasses.replace(
                        signal,
                        symbol=selected_symbol,
                        stop_loss=candidate.stop_loss or signal.stop_loss,
                        take_profit=candidate.target or signal.take_profit,
                        metadata=metadata,
                    )
                metadata["spread_pct"] = candidate.spread_pct
                metadata["candidate_selected"] = True
                metadata["candidate_symbol"] = candidate.symbol
                metadata["candidate_entry_price"] = candidate.entry_price
                metadata["candidate_stop_loss"] = candidate.stop_loss
                metadata["candidate_target"] = candidate.target
                metadata["candidate_rr"] = candidate.rr
                metadata["candidate_net_rr"] = candidate.net_rr
                metadata["candidate_spread_pct"] = candidate.spread_pct
                metadata["candidate_tick_age_s"] = getattr(
                    candidate, "tick_age_s", None
                )
                selected_snapshot = next(
                    (
                        snap
                        for snap in candidate_snapshots_obj
                        if isinstance(snap, dict)
                        and normalize_symbol(str(snap.get("symbol") or ""))
                        == normalize_symbol(candidate.symbol)
                    ),
                    {},
                )
                selected_snapshot = dict(selected_snapshot or {})
                metadata["selected_snapshot_symbol"] = selected_snapshot.get("symbol")
                selected_trade_price = float(
                    getattr(candidate, "entry_price", None)
                    or selected_snapshot.get("ask")
                    or selected_snapshot.get("ltp")
                    or metadata.get("candidate_entry_price")
                    or trade_price
                    or 0.0
                )
                if selected_symbol != original_symbol:
                    self._logger.info(
                        "SIGNAL_SYMBOL_REPLACED_BY_CANDIDATE original_symbol=%s selected_symbol=%s original_trade_price=%s selected_trade_price=%s candidate_entry_price=%s selected_snapshot_ask=%s selected_snapshot_ltp=%s candidate_stop_loss=%s candidate_target=%s candidate_rr=%s trace_id=%s",
                        original_symbol,
                        candidate.symbol,
                        original_trade_price,
                        selected_trade_price,
                        getattr(candidate, "entry_price", None),
                        selected_snapshot.get("ask"),
                        selected_snapshot.get("ltp"),
                        getattr(candidate, "stop_loss", None),
                        getattr(candidate, "target", None),
                        getattr(candidate, "rr", None),
                        trace_id,
                        extra={
                            "event": "SIGNAL_SYMBOL_REPLACED_BY_CANDIDATE",
                            "original_signal_symbol": original_symbol,
                            "final_trade_symbol": selected_symbol,
                            "original_symbol": original_symbol,
                            "selected_symbol": candidate.symbol,
                            "original_trade_price": original_trade_price,
                            "selected_trade_price": selected_trade_price,
                            "candidate_entry_price": getattr(
                                candidate, "entry_price", None
                            ),
                            "selected_snapshot_ask": selected_snapshot.get("ask"),
                            "selected_snapshot_ltp": selected_snapshot.get("ltp"),
                            "candidate_stop_loss": getattr(
                                candidate, "stop_loss", None
                            ),
                            "candidate_target": getattr(candidate, "target", None),
                            "candidate_rr": getattr(candidate, "rr", None),
                            "trace_id": trace_id,
                        },
                    )
                snapshot_bid = selected_snapshot.get("bid")
                snapshot_ask = selected_snapshot.get("ask")

                try:
                    snapshot_bid_f = (
                        float(snapshot_bid) if snapshot_bid is not None else 0.0
                    )
                except (TypeError, ValueError):
                    snapshot_bid_f = 0.0

                try:
                    snapshot_ask_f = (
                        float(snapshot_ask) if snapshot_ask is not None else 0.0
                    )
                except (TypeError, ValueError):
                    snapshot_ask_f = 0.0

                snapshot_bid_ask_valid = bool(
                    snapshot_bid_f > 0 and snapshot_ask_f > snapshot_bid_f
                )

                snapshot_tradable_quote = bool(
                    selected_snapshot.get("tradable_quote") or snapshot_bid_ask_valid
                )

                mdm_tradable_quote = False
                mdm_bid_ask_valid = False
                if self._market_data is not None:
                    try:
                        latest_snapshot = self._market_data.get_symbol_snapshot(
                            candidate.symbol
                        )
                        latest_bid = float(latest_snapshot.bid or 0.0)
                        latest_ask = float(latest_snapshot.ask or 0.0)
                        mdm_bid_ask_valid = bool(
                            latest_bid > 0 and latest_ask > latest_bid
                        )
                        mdm_tradable_quote = bool(
                            latest_snapshot.tradable_quote and mdm_bid_ask_valid
                        )
                        metadata["latest_quote_bid"] = latest_bid
                        metadata["latest_quote_ask"] = latest_ask
                        metadata["latest_quote_tradable"] = bool(
                            latest_snapshot.tradable_quote
                        )
                    except Exception as quote_exc:  # noqa: BLE001
                        self._logger.warning(
                            "QUOTE_REVALIDATION_FAILED symbol=%s err=%s trace_id=%s",
                            candidate.symbol,
                            quote_exc,
                            trace_id,
                            extra={
                                "event": "QUOTE_REVALIDATION_FAILED",
                                "symbol": candidate.symbol,
                                "trace_id": trace_id,
                                "error": str(quote_exc),
                            },
                        )

                allow_ltp_live_plan = _env_flag(
                    "ALLOW_LTP_ONLY_LIVE_ORDER_PLAN", default=False
                )

                metadata["tradable_quote"] = bool(
                    snapshot_tradable_quote or mdm_tradable_quote
                )
                trade_price = selected_trade_price
                metadata["entry_price"] = trade_price
                metadata["signal_price"] = trade_price
                metadata["price"] = trade_price
                metadata["candidate_entry_price"] = trade_price
                metadata["selected_execution_price"] = trade_price

                metadata["quote_usable_for_order_plan"] = bool(
                    snapshot_tradable_quote
                    or mdm_tradable_quote
                    or (
                        allow_ltp_live_plan
                        and selected_snapshot.get("ltp_only_fallback")
                        and candidate.entry_price
                        and candidate.stop_loss
                        and candidate.target
                    )
                )
                reject_cooldown_result = self._execution_reject_cooldown_result(
                    trade_symbol or base_symbol, reason_key, now_epoch, trace_id
                )
                if reject_cooldown_result is not None:
                    self._reset_execution_state(base_symbol)
                    return reject_cooldown_result
                dedup_result = self._apply_directional_signal_dedup(
                    signal=signal,
                    metadata=metadata,
                    underlying=underlying,
                    now_epoch=now_epoch,
                    selected_symbol=selected_symbol,
                    option_side=option_side,
                    selected_snapshot=selected_snapshot,
                    trace_id=trace_id,
                )
                if dedup_result is not None:
                    self._reset_execution_state(base_symbol)
                    return dedup_result
                dedup_reserved = True
                dedup_key_context = {
                    "underlying": underlying,
                    "option_side": option_side,
                    "reason": reason_key,
                }

                if is_live_mode:
                    readiness = self._ensure_symbol_execution_ready_result(
                        trade_symbol or base_symbol, trace_id=trace_id
                    )
                    if not readiness.allowed:
                        selected_candidate = (
                            candidate.symbol
                            if candidate is not None
                            else metadata.get("candidate_symbol")
                        )
                        readiness_details = dict(readiness.details or {})
                        readiness_details["readiness_reason"] = readiness.reason
                        readiness_details["trace_id"] = trace_id
                        self._logger.info(
                            "SYMBOL_EXECUTION_READY_DIAGNOSTICS symbol=%s trace_id=%s selected_candidate=%s reason=%s details=%s",
                            base_symbol,
                            trace_id,
                            selected_candidate,
                            readiness.reason,
                            readiness_details,
                            extra={
                                "event": "SYMBOL_EXECUTION_READY_DIAGNOSTICS",
                                "symbol": base_symbol,
                                "trace_id": trace_id,
                                "selected_candidate": selected_candidate,
                                "readiness_reason": readiness.reason,
                                "readiness_details": readiness_details,
                            },
                        )
                        self._execution_reject_cooldown_ts[
                            f"{normalize_symbol(trade_symbol or base_symbol)}:{reason_key}:runtime_symbol_execution_not_ready"
                        ] = now_epoch
                        _trace("runtime_symbol_execution_not_ready")
                        return _reject_after_dedup(
                            reason="runtime_symbol_execution_not_ready",
                            details=readiness_details,
                        )
            requires_execution_validation = bool(
                metadata.get("requires_runner_execution_validation")
            )
            atr_for_plan = max(float(metadata.get("atr", 0.0) or 0.0), 1.0)
            try:
                signal = apply_premium_risk_contract(
                    dataclasses.replace(signal, metadata=dict(metadata)),
                    float(trade_price or 0.0),
                )
                signal = self._materialize_option_trade_plan(
                    signal,
                    execution_price=float(trade_price or 0.0),
                    atr=atr_for_plan,
                    entry_side=str(signal.action or "BUY"),
                )
                materialized_metadata = dict(signal.metadata or {})
                metadata = {
                    **metadata,
                    **materialized_metadata,
                }
                if "candidate_symbol" not in metadata and candidate is not None:
                    metadata["candidate_symbol"] = candidate.symbol
                if "candidate_selected" not in metadata and candidate is not None:
                    metadata["candidate_selected"] = True
                if "candidate_rr" not in metadata and candidate is not None:
                    metadata["candidate_rr"] = candidate.rr
                if "candidate_spread_pct" not in metadata and candidate is not None:
                    metadata["candidate_spread_pct"] = candidate.spread_pct
                if "quote_usable_for_order_plan" not in metadata:
                    metadata["quote_usable_for_order_plan"] = bool(
                        metadata.get("tradable_quote")
                    )
                signal = dataclasses.replace(signal, metadata=dict(metadata))
                metadata["entry_price"] = float(
                    trade_price or metadata.get("entry_price") or 0.0
                )
                metadata["stop_loss"] = signal.stop_loss
                metadata["take_profit"] = signal.take_profit
                if candidate is not None and selected_symbol != original_symbol:
                    replacement_rejection = replacement_plan_rejection_reason(
                        signal,
                        selected_symbol=selected_symbol,
                        candidate_entry_price=candidate.entry_price,
                        candidate_stop_loss=candidate.stop_loss,
                        candidate_target=candidate.target,
                        execution_price=trade_price,
                    )
                    if replacement_rejection is not None:
                        self._logger.warning(
                            "REPLACEMENT_FINAL_PLAN_REJECTED symbol=%s "
                            "reason=%s entry=%s stop=%s target=%s trace_id=%s",
                            selected_symbol,
                            replacement_rejection,
                            trade_price,
                            signal.stop_loss,
                            signal.take_profit,
                            trace_id,
                        )
                        return _reject_after_dedup(
                            reason=replacement_rejection,
                            details={
                                "selected_symbol": selected_symbol,
                                "candidate_stop": candidate.stop_loss,
                                "final_stop": signal.stop_loss,
                                "candidate_entry": candidate.entry_price,
                                "execution_entry": trade_price,
                            },
                        )
            except Exception as materialize_exc:
                candidate_symbol = None if candidate is None else candidate.symbol
                self._logger.exception(
                    "TRADE_PLAN_MATERIALIZATION_FAILED symbol=%s trace_id=%s error=%s",
                    base_symbol,
                    trace_id,
                    materialize_exc,
                    extra={
                        "event": "TRADE_PLAN_MATERIALIZATION_FAILED",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "error_type": type(materialize_exc).__name__,
                    },
                )
                self._logger.error(
                    "TRADE_PLAN_MATERIALIZATION_DIAGNOSTICS symbol=%s trace_id=%s action=%s quantity=%s trade_price=%s error_type=%s error=%s",
                    base_symbol,
                    trace_id,
                    signal.action,
                    signal.quantity,
                    trade_price,
                    type(materialize_exc).__name__,
                    materialize_exc,
                    extra={
                        "event": "TRADE_PLAN_MATERIALIZATION_DIAGNOSTICS",
                        "symbol": base_symbol,
                        "trace_id": trace_id,
                        "action": signal.action,
                        "quantity": signal.quantity,
                        "trade_price": trade_price,
                        "entry_price": metadata.get("entry_price"),
                        "stop_loss": signal.stop_loss,
                        "take_profit": signal.take_profit,
                        "candidate_symbol": candidate_symbol,
                        "candidate_entry_price": metadata.get("candidate_entry_price"),
                        "candidate_stop_loss": metadata.get("candidate_stop_loss"),
                        "candidate_target": metadata.get("candidate_target"),
                        "candidate_rr": metadata.get("candidate_rr"),
                        "lot_size": metadata.get("lot_size"),
                        "tick_size": metadata.get("tick_size"),
                        "metadata_keys": sorted(list(metadata.keys())),
                        "error_type": type(materialize_exc).__name__,
                        "error": str(materialize_exc),
                    },
                )
                _trace("trade_plan_materialization_failed")
                return _reject_after_dedup(
                    reason="trade_plan_materialization_failed",
                    details={"error": str(materialize_exc)},
                )
            signal_strategy = str(
                metadata.get("strategy")
                or metadata.get("strategy_name")
                or signal.reason
                or ""
            )
            current_regime = self._compute_regime_snapshot(base_symbol)
            metadata["runtime_regime"] = current_regime.value
            metadata["runtime_regime_inputs"] = self._last_regime_inputs_by_symbol.get(
                base_symbol, {}
            )
            # Regime influence is already applied once by StrategyManager through
            # canonical regime weighting. Runner records the runtime regime for
            # diagnostics, then owns final signal quality and execution readiness.
            metadata["regime_decision"] = "observe_only"
            metadata["regime_reason"] = "manager_weighted_observe_only"
            has_candidate = bool(metadata.get("candidate_selected"))
            has_quote_usable = bool(metadata.get("quote_usable_for_order_plan"))
            direction_contract = (
                dict(metadata.get("direction_contract") or {})
                if isinstance(metadata.get("direction_contract"), Mapping)
                else {}
            )
            setup_contract = (
                dict(metadata.get("setup_contract") or {})
                if isinstance(metadata.get("setup_contract"), Mapping)
                else {}
            )
            confirmation_contract = (
                dict(metadata.get("confirmation_contract") or {})
                if isinstance(metadata.get("confirmation_contract"), Mapping)
                else {}
            )
            current_side = infer_option_side(signal.symbol, metadata)
            contract_failures: list[str] = []
            if requires_execution_validation:
                if not has_candidate:
                    contract_failures.append("candidate_not_selected")
                if not has_quote_usable:
                    contract_failures.append("quote_not_usable_for_order_plan")
            if direction_contract.get("passed") is not True:
                contract_failures.append("direction_contract_not_passed")
            if setup_contract.get("passed") is not True:
                contract_failures.append("setup_contract_not_passed")
            if confirmation_contract.get("passed") is not True:
                contract_failures.append("confirmation_contract_not_passed")
            contract_direction = str(
                direction_contract.get("underlying_direction") or ""
            ).upper()
            contract_side = str(direction_contract.get("side") or current_side).upper()
            if contract_side not in {"CE", "PE"} or contract_direction not in {"CE", "PE"}:
                contract_failures.append("direction_contract_incomplete")
            elif contract_side != contract_direction or current_side != contract_direction:
                # No blanket countertrend admission. A manager-stamped exception
                # must independently pass the same structural reversal contract.
                if not (
                    direction_contract.get("reversal_exemption") is True
                    and current_side == contract_side
                    and verified_range_vwap_reversal(
                        metadata,
                        strategy=signal_strategy,
                        side=current_side,
                    )
                ):
                    contract_failures.append("countertrend_direction_mismatch")
            if str(direction_contract.get("underlying_state") or "").upper() == "TRANSITION":
                contract_failures.append("underlying_direction_transition")

            decision_research_context = self._decision_research_context(
                metadata=metadata,
                stage="runner_structural_execution_validation",
                rejection_reasons=contract_failures or None,
            )
            if contract_failures:
                rejection_reason = contract_failures[0]
                self._logger.info(
                    "STRUCTURAL_ENTRY_REJECTED symbol=%s strategy=%s side=%s "
                    "reason=%s failures=%s trace_id=%s",
                    base_symbol,
                    signal_strategy,
                    current_side,
                    rejection_reason,
                    contract_failures,
                    trace_id,
                    extra={
                        "event": "STRUCTURAL_ENTRY_REJECTED",
                        "symbol": base_symbol,
                        "strategy": signal_strategy,
                        "side": current_side,
                        "reason": rejection_reason,
                        "failures": contract_failures,
                        "trace_id": trace_id,
                        "direction_contract": direction_contract,
                        "setup_contract": setup_contract,
                        "confirmation_contract": confirmation_contract,
                    },
                )
                transition_setup(
                    SetupStage.CONTRACT_REJECTED,
                    metadata,
                    strategy=metadata.get("strategy"),
                    symbol=signal.symbol,
                    side=current_side,
                    reason=rejection_reason,
                )
                self._signal_reject_cooldown_ts[reject_cooldown_key] = now_epoch
                self._record_trade_decision_snapshot(
                    symbol=signal.symbol,
                    direction=current_side,
                    final_reason=rejection_reason,
                    selected_candidate=signal.symbol,
                    strategy_allowed=False,
                    risk_allowed=None,
                    order_submitted=False,
                    trace_id=trace_id,
                    research_context={
                        **(decision_research_context or {}),
                        "rejection_stage": "runner_structural_contract",
                    },
                )
                return _reject_after_dedup(
                    reason=rejection_reason,
                    details={"failures": contract_failures},
                )

            transition_setup(
                SetupStage.RUNNER_APPROVED,
                metadata,
                strategy=metadata.get("strategy"),
                symbol=signal.symbol,
                side=current_side,
                reason="runner_structural_execution_validation",
            )
            self._structural_approved_counter = (
                getattr(self, "_structural_approved_counter", 0) + 1
            )
            self._structural_approved_total_count = (
                getattr(self, "_structural_approved_total_count", 0) + 1
            )
            self._logger.info(
                "SIGNAL_APPROVED symbol=%s strategy=%s side=%s "
                "approval_path=%s trace_id=%s",
                base_symbol,
                signal_strategy,
                current_side,
                metadata.get("approval_path"),
                trace_id,
                extra={
                    "event": "SIGNAL_APPROVED",
                    "symbol": base_symbol,
                    "strategy": signal_strategy,
                    "side": current_side,
                    "approval_path": metadata.get("approval_path"),
                    "direction_contract": metadata.get("direction_contract"),
                    "setup_contract": metadata.get("setup_contract"),
                    "confirmation_contract": metadata.get("confirmation_contract"),
                    "trace_id": trace_id,
                    "approval_stage": "runner_structural_execution_validation",
                },
            )
            signal = dataclasses.replace(signal, metadata=dict(metadata))

            self._logger.info(
                "SIGNAL_RECEIVED symbol=%s action=%s qty_lots=%s price=%s sl=%s tp=%s reason=%s trace_id=%s",
                signal.symbol,
                signal.action,
                signal.quantity,
                trade_price,
                signal.stop_loss,
                signal.take_profit,
                signal.reason,
                trace_id,
            )

            lot_size = 1
            final_qty = qty
            try:
                # One lot is the MINIMUM VALID TRADE, never a fallback for
                # invalid input. None/0/negative requested lots is a strategy
                # contract violation and must fail closed rather than silently
                # becoming a live one-lot order.
                requested_lots = int(signal.quantity or 0)
                if requested_lots <= 0:
                    self._logger.warning(
                        "ORDER_BLOCKED: invalid_requested_lots symbol=%s "
                        "requested_lots=%s trace_id=%s",
                        trade_symbol or base_symbol,
                        signal.quantity,
                        trace_id,
                        extra={
                            "event": "ORDER_BLOCKED",
                            "reason": "invalid_requested_lots",
                            "symbol": trade_symbol or base_symbol,
                            "requested_lots": signal.quantity,
                            "trace_id": trace_id,
                        },
                    )
                    self._mark_directional_dedup_failed(
                        underlying=underlying,
                        option_side=option_side,
                        reason=reason_key,
                    )
                    self._reset_execution_state(base_symbol)
                    return self._reject_signal_execution(
                        symbol=base_symbol,
                        trace_id=trace_id,
                        reason="invalid_requested_lots",
                    )
                qty_lots = requested_lots
                if hasattr(self._order_manager, "resolve_lot_size"):
                    lot_size = int(
                        self._order_manager.resolve_lot_size(
                            trade_symbol or base_symbol
                        )
                    )
                # Single conversion point: complete lots -> broker units.
                final_qty = qty_lots * lot_size
                self._logger.info(
                    "ORDER_QTY_NORMALIZED symbol=%s input_qty_lots=%s lot_size=%s final_qty=%s trace_id=%s",
                    trade_symbol or base_symbol,
                    qty_lots,
                    lot_size,
                    final_qty,
                    trace_id,
                    extra={
                        "event": "ORDER_QTY_NORMALIZED",
                        "symbol": trade_symbol or base_symbol,
                        "input_qty_lots": qty_lots,
                        "lot_size": lot_size,
                        "final_qty": final_qty,
                    },
                )
            except Exception as lot_exc:
                self._logger.warning(
                    "ORDER_BLOCKED: invalid_lot_quantity symbol=%s error=%s",
                    trade_symbol or base_symbol,
                    lot_exc,
                )
                self._mark_directional_dedup_failed(
                    underlying=underlying, option_side=option_side, reason=reason_key
                )
                self._execution_reject_cooldown_ts[
                    f"{normalize_symbol(trade_symbol or base_symbol)}:{reason_key}:invalid_lot_quantity"
                ] = now_epoch
                self._reset_execution_state(base_symbol)
                return self._reject_signal_execution(
                    symbol=base_symbol, trace_id=trace_id, reason="invalid_lot_quantity"
                )
            qty = final_qty
            if qty <= 0 or (lot_size > 0 and qty % lot_size != 0):
                self._logger.warning(
                    "ORDER_BLOCKED: invalid_lot_quantity symbol=%s qty=%s lot_size=%s",
                    trade_symbol or base_symbol,
                    qty,
                    lot_size,
                )
                self._mark_directional_dedup_failed(
                    underlying=underlying, option_side=option_side, reason=reason_key
                )
                self._execution_reject_cooldown_ts[
                    f"{normalize_symbol(trade_symbol or base_symbol)}:{reason_key}:invalid_lot_quantity"
                ] = now_epoch
                self._reset_execution_state(base_symbol)
                return self._reject_signal_execution(
                    symbol=base_symbol, trace_id=trace_id, reason="invalid_lot_quantity"
                )

            # Resolve price: prefer signal metadata, fall back to live tick
            price: float | None = None
            raw_price = signal.metadata.get("signal_price") or signal.metadata.get(
                "price"
            )
            if raw_price:
                try:
                    price = float(raw_price)
                except (TypeError, ValueError):
                    price = None
            if not price or price <= 0:
                price = trade_price if trade_price > 0 else None

            if price is not None and price > 0:
                try:
                    quote_bid = float(selected_snapshot.get("bid") or 0.0)
                    quote_ask = float(selected_snapshot.get("ask") or 0.0)
                except (TypeError, ValueError):
                    quote_bid = quote_ask = 0.0
                quote_half_spread = (
                    (quote_ask - quote_bid) / 2.0
                    if quote_bid > 0.0 and quote_ask >= quote_bid
                    else None
                )
                signal = apply_cost_aware_risk_floor(
                    signal,
                    entry_price=price,
                    quantity=qty,
                    half_spread=quote_half_spread,
                )
                metadata = dict(signal.metadata or {})
                if (
                    metadata.get("premium_cost_floor_viable") is False
                    and metadata.get("premium_cost_target_repair_viable") is not True
                ):
                    return _reject_after_dedup(
                        reason="premium_cost_geometry_unviable",
                        details={
                            "entry_price": price,
                            "quantity": qty,
                            "gross_rr": metadata.get("premium_target_rr"),
                            "maximum_risk_distance": price * 0.60,
                        },
                    )
                if metadata.get("premium_cost_floor_applied"):
                    self._logger.info(
                        "PREMIUM_COST_FLOOR_APPLIED symbol=%s entry=%.2f quantity=%s original_distance=%.2f viable_distance=%.2f half_spread=%.4f",
                        trade_symbol or base_symbol,
                        price,
                        qty,
                        float(
                            metadata.get("premium_cost_floor_original_distance") or 0.0
                        ),
                        float(metadata.get("premium_cost_floor_distance") or 0.0),
                        float(metadata.get("premium_cost_floor_half_spread") or 0.0),
                        extra={
                            "event": "PREMIUM_COST_FLOOR_APPLIED",
                            "symbol": trade_symbol or base_symbol,
                            "entry_price": price,
                            "quantity": qty,
                            "gross_rr": metadata.get("premium_target_rr"),
                            "original_distance": metadata.get(
                                "premium_cost_floor_original_distance"
                            ),
                            "viable_distance": metadata.get(
                                "premium_cost_floor_distance"
                            ),
                            "half_spread": metadata.get(
                                "premium_cost_floor_half_spread"
                            ),
                        },
                    )

            # Stop-loss is mandatory for all intraday entries
            stop_loss = signal.stop_loss
            take_profit = signal.take_profit
            strategy_name = str(
                signal.metadata.get("strategy_name")
                or signal.metadata.get("strategy_id")
                or signal.metadata.get("strategy")
                or "runner"
            )
            if normalize_strategy_name(strategy_name) == "range_vwap_reclaim":
                if not verified_range_vwap_final_order_risk(
                    dict(signal.metadata or {}),
                    strategy=strategy_name,
                    symbol=normalize_symbol(signal.symbol),
                    final_symbol=normalize_symbol(trade_symbol or base_symbol),
                    broker_quantity=int(qty),
                    broker_lot_size=int(lot_size),
                    entry_price=float(price or 0.0),
                    ask_price=float(selected_snapshot.get("ask") or 0.0),
                    stop_price=float(stop_loss or 0.0),
                    target_price=float(take_profit or 0.0),
                ):
                    return _reject_after_dedup(
                        reason="range_vwap_final_order_cash_risk_or_contract_mismatch",
                    )
            failure_cd_prefix = f"{base_symbol}|{signal.action}|{strategy_name}|"
            failure_cd_until = max(
                (
                    float(v)
                    for k, v in self._order_failure_cooldown_until.items()
                    if str(k).startswith(failure_cd_prefix)
                ),
                default=0.0,
            )
            if now_epoch < failure_cd_until:
                self._logger.warning(
                    "ORDER_FAILURE_COOLDOWN_ACTIVE symbol=%s side=%s strategy=%s cooldown_remaining_s=%.1f trace_id=%s",
                    base_symbol,
                    signal.action,
                    strategy_name,
                    failure_cd_until - now_epoch,
                    trace_id,
                    extra={
                        "event": "ORDER_FAILURE_COOLDOWN_ACTIVE",
                        "symbol": base_symbol,
                        "side": signal.action,
                        "strategy": strategy_name,
                        "cooldown_until": failure_cd_until,
                        "trace_id": trace_id,
                    },
                )
                return _reject_after_dedup(reason="order_failure_cooldown_active")

            execution_symbol = normalize_symbol(trade_symbol or base_symbol)
            state_ok, state_reason, state_details = (
                self._prepare_order_state_for_submission(
                    execution_symbol, trace_id=trace_id
                )
            )
            if not state_ok:
                self._logger.warning(
                    "EXECUTION_STATE_TRANSITION_REJECTED symbol=%s trade_symbol=%s signal_symbol=%s trace_id=%s target_state=%s state_details=%s",
                    execution_symbol,
                    trade_symbol,
                    signal.symbol,
                    trace_id,
                    ExecutionState.ORDER_PENDING.value,
                    state_details,
                    extra={
                        "event": "EXECUTION_STATE_TRANSITION_REJECTED",
                        "symbol": execution_symbol,
                        "trade_symbol": trade_symbol,
                        "signal_symbol": signal.symbol,
                        "trace_id": trace_id,
                        "state_details": state_details,
                        "target_state": ExecutionState.ORDER_PENDING.value,
                        "reason": state_reason,
                        "reason_key": reason_key,
                    },
                )
                self._mark_directional_dedup_failed(
                    underlying=underlying, option_side=option_side, reason=reason_key
                )
                self._reset_execution_state(execution_symbol)
                return self._reject_signal_execution(
                    symbol=base_symbol,
                    trace_id=trace_id,
                    reason=state_reason,
                    details={
                        "state_details": state_details,
                        "target_state": ExecutionState.ORDER_PENDING.value,
                        "execution_symbol": execution_symbol,
                        "trade_symbol": trade_symbol,
                        "signal_symbol": signal.symbol,
                    },
                )

            self._logger.info(
                "RUNNER_ORDER_REQUEST symbol=%s side=%s qty=%s price=%s sl=%s tp=%s strategy=%s trace_id=%s",
                base_symbol,
                signal.action,
                qty,
                price,
                stop_loss,
                take_profit,
                strategy_name,
                trace_id,
                extra={
                    "event": "RUNNER_ORDER_REQUEST",
                    "symbol": base_symbol,
                    "trace_id": trace_id,
                },
            )

            max_quote_age_ms = app_settings.ORDER_MAX_QUOTE_AGE_MS
            max_spread_pct = resolve_entry_policy().execution_max_spread_pct
            min_depth_qty = int(
                float(
                    os.getenv("ORDER_MIN_DEPTH_QTY", os.getenv("MIN_DEPTH_QTY", "0"))
                    or 0
                )
            )
            allow_market_entry = str(
                os.getenv("ALLOW_MARKET_ENTRY", "false")
            ).strip().lower() in {"1", "true", "yes", "on"}
            order_symbol = trade_symbol or signal.symbol or base_symbol
            if candidate_contract_generation is not None:
                current_generation = self._current_active_contract_selection()
                if current_generation != candidate_contract_generation:
                    return _reject_after_dedup(
                        reason="candidate_basket_generation_changed",
                        details={
                            "candidate_basket_version": candidate_contract_generation.basket_version,
                            "current_basket_version": current_generation.basket_version,
                            "candidate_selected_ce": candidate_contract_generation.selected_ce,
                            "candidate_selected_pe": candidate_contract_generation.selected_pe,
                            "current_selected_ce": current_generation.selected_ce,
                            "current_selected_pe": current_generation.selected_pe,
                        },
                    )
            readiness_snapshot = self._option_side_readiness_snapshot()
            contract_mismatch = self._candidate_contract_mismatch_details(
                order_symbol,
                snapshot=readiness_snapshot,
                approved_replacement_symbol=metadata.get(
                    "_runner_approved_replacement_symbol"
                ),
            )
            if contract_mismatch is not None:
                self._logger.warning(
                    "ORDER_BLOCKED selected_contract_mismatch "
                    "candidate_symbol=%s selected_ce=%s selected_pe=%s",
                    contract_mismatch.get("candidate_symbol"),
                    contract_mismatch.get("selected_ce"),
                    contract_mismatch.get("selected_pe"),
                    extra={
                        "event": "ORDER_BLOCKED",
                        "reason": "selected_contract_mismatch",
                        **contract_mismatch,
                    },
                )
                return _reject_after_dedup(
                    reason="selected_contract_mismatch", details=contract_mismatch
                )
            candidate_readiness = self._readiness_for_candidate_symbol(
                order_symbol, snapshot=readiness_snapshot
            )
            if candidate_readiness is not None:
                self._emit_candidate_execution_readiness(
                    candidate_readiness,
                    live_orders_armed=bool(
                        getattr(self, "_runtime_live_orders_armed", False)
                    ),
                    snapshot=readiness_snapshot,
                )
                if not candidate_readiness.executable:
                    reject_reason = (
                        "selected_ce_unready"
                        if candidate_readiness.side == "CE"
                        else "selected_pe_unready"
                    )
                    return _reject_after_dedup(
                        reason=reject_reason,
                        details={
                            "candidate_symbol": candidate_readiness.symbol,
                            "candidate_side": candidate_readiness.side,
                            "candidate_blockers": list(candidate_readiness.blockers),
                            "candidate_subscription_ready": (
                                candidate_readiness.subscribed
                            ),
                            "candidate_quote_fresh": candidate_readiness.quote_fresh,
                            "candidate_depth_ready": candidate_readiness.depth_ready,
                            "candidate_history_count": (
                                candidate_readiness.history_count
                            ),
                            "candidate_required_bars": (
                                candidate_readiness.required_bars
                            ),
                        },
                    )
            _resolved_lot_size = 0
            _requested_lots = 0
            _instrument_token = None
            _basket_version = None
            _contract_expiry = None
            _selection_timestamp = None
            try:
                _resolved_lot_size = int(
                    self._order_manager._lot_size_for_symbol(order_symbol) or 0
                )
                # Derive lots by exact division. The previous form only ever
                # produced 1 (when qty == lot_size) or 0, so every multi-lot
                # trade recorded requested_lots=0 in the TradePlan.
                if _resolved_lot_size > 0 and int(qty) % _resolved_lot_size == 0:
                    _requested_lots = int(qty) // _resolved_lot_size
                else:
                    _requested_lots = 0
            except Exception:
                _resolved_lot_size = 0
            _basket = getattr(self, "_active_contract_basket", None) or {}
            _selection = candidate_contract_generation
            if _selection is None:
                with suppress(Exception):
                    _selection = active_contract_selection_from_basket(_basket)
            if _selection is not None:
                _basket_version = getattr(_selection, "basket_version", None)
                _contract_expiry = getattr(_selection, "expiry", None)
                _selection_timestamp = getattr(_selection, "committed_at", None)
                _token_map = getattr(_selection, "token_by_symbol", None) or {}
                if isinstance(_token_map, Mapping):
                    _instrument_token = _token_map.get(order_symbol) or _token_map.get(
                        str(order_symbol).split(":", 1)[-1]
                    )
            elif isinstance(_basket, Mapping):
                _basket_version = _basket.get("basket_version") or _basket.get(
                    "version"
                )
                _contract_expiry = _basket.get("expiry") or _basket.get(
                    "contract_expiry"
                )
                _selection_timestamp = _basket.get("selected_at") or _basket.get(
                    "committed_at"
                )
                _token_map = dict(_basket.get("token_by_symbol") or {})
                _instrument_token = _token_map.get(order_symbol) or _token_map.get(
                    str(order_symbol).split(":", 1)[-1]
                )
                if not _instrument_token and order_symbol == str(
                    _basket.get("selected_ce") or ""
                ):
                    _instrument_token = _basket.get("selected_ce_token")
                if not _instrument_token and order_symbol == str(
                    _basket.get("selected_pe") or ""
                ):
                    _instrument_token = _basket.get("selected_pe_token")
            _identity_parts = (
                str(signal.deterministic_id or ""),
                str(strategy_name or "runner"),
                str(_basket_version or ""),
                str(_instrument_token or ""),
                str(signal.action or ""),
                str(_requested_lots),
                str(
                    getattr(self, "_session_date", "")
                    or datetime.now(timezone.utc).date()
                ),
            )
            _identity_seed = "|".join(_identity_parts)
            _identity_digest = hashlib.sha256(
                _identity_seed.encode("utf-8")
            ).hexdigest()[:20]
            _client_order_id = f"nfo:{_identity_digest}"
            _trade_lifecycle_id = f"tl:{_identity_digest}"
            _broker_tag = f"r{_identity_digest[:12]}"
            _entry_submit_ts = time.time()
            # Request-normalization telemetry: strategy lots -> dynamic
            # lot-size resolution -> REQUESTED broker units. Nothing here is
            # final by name or by value.
            #
            # This remains a requested quantity. RuntimeOrderManager's canonical
            # submit_trade_plan_result() path owns final entry-side affordability
            # sizing and may reduce it before broker submission. ENTRY_MARGIN_DECISION
            # is the authoritative final sizing event.
            self._logger.info(
                "OPTION_LOT_REQUEST_NORMALIZED symbol=%s requested_lots=%s "
                "resolved_lot_size=%s requested_broker_quantity=%s "
                "option_entry_price=%s option_stop_loss=%s trace_id=%s",
                order_symbol,
                requested_lots,
                _resolved_lot_size,
                qty,
                price,
                stop_loss,
                trace_id,
                extra={
                    "event": "OPTION_LOT_REQUEST_NORMALIZED",
                    "symbol": order_symbol,
                    "requested_lots": requested_lots,
                    "resolved_lot_size": _resolved_lot_size,
                    "requested_broker_quantity": qty,
                    "option_entry_price": price,
                    "option_stop_loss": stop_loss,
                    "trace_id": trace_id,
                },
            )
            plan = TradePlan(
                symbol=order_symbol,
                side=signal.action,
                quantity=qty,
                entry_price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                bracket_anchor_mode=(
                    "absolute_level"
                    if metadata.get("bracket_anchor_mode") == "absolute_level"
                    else "distance"
                ),
                strategy_name=strategy_name,
                signal_id=signal.deterministic_id,
                trace_id=trace_id,
                tag=_broker_tag,
                product="MIS",
                variety="regular",
                max_quote_age_ms=max_quote_age_ms,
                max_spread_pct=max_spread_pct,
                min_depth_qty=min_depth_qty,
                allow_market_entry=allow_market_entry,
                max_signal_age_seconds=max(
                    0.0,
                    float(os.getenv("ENTRY_MAX_SIGNAL_AGE_SECONDS", "15") or "15"),
                ),
                max_entry_drift_pct=max(
                    0.0,
                    float(os.getenv("ENTRY_MAX_PRICE_DRIFT_PCT", "2.0") or "2.0"),
                ),
                trade_lifecycle_id=_trade_lifecycle_id,
                client_order_id=_client_order_id,
                basket_version=_basket_version,
                instrument_token=(
                    int(_instrument_token)
                    if _instrument_token not in (None, "")
                    else None
                ),
                contract_expiry=str(_contract_expiry) if _contract_expiry else None,
                selection_timestamp=(
                    float(_selection_timestamp)
                    if isinstance(_selection_timestamp, (int, float))
                    else None
                ),
                requested_lots=_requested_lots,
                resolved_lot_size=_resolved_lot_size,
                trade_provenance={
                    "strategy_name": strategy_name,
                    "strategy_key": metadata.get("strategy_key"),
                    "strategy_role": metadata.get("strategy_role"),
                    "signal_family": metadata.get("signal_family"),
                    "setup_name": str(
                        metadata.get("setup_name")
                        or metadata.get("setup_type")
                        or metadata.get("feature")
                        or signal.reason
                        or strategy_name
                    ),
                    "regime": str(metadata.get("runtime_regime") or "UNKNOWN"),
                    "range_option_hold_minutes": metadata.get("range_option_hold_minutes"),
                    "range_futures_contract": metadata.get("range_futures_contract"),
                    "range_futures_side": metadata.get("range_futures_side"),
                    "range_futures_target": metadata.get("range_futures_target"),
                    "range_futures_invalidation": metadata.get("range_futures_invalidation"),
                    "signal_id": signal.deterministic_id,
                    "trace_id": trace_id,
                    "strategy_profile_version": getattr(self, "_build_info", {}).get(
                        "strategy_profile_version", "unknown"
                    ),
                    "approval_path": metadata.get("approval_path"),
                    "direction_contract": metadata.get("direction_contract"),
                    "setup_contract": metadata.get("setup_contract"),
                    "smc_sweep_timestamp": (
                        str(metadata["sweep_timestamp"])
                        if metadata.get("sweep_timestamp") is not None
                        else None
                    ),
                    "smc_regime": metadata.get("smc_regime"),
                    "smc_local_support_sources": list(
                        metadata.get("smc_local_support_sources") or []
                    ),
                    "smc_quality_corroborated": metadata.get(
                        "smc_quality_corroborated"
                    ),
                    "confirmation_contract": metadata.get("confirmation_contract"),
                    "confirming_trigger_strategies": list(
                        metadata.get("confirming_trigger_strategies") or []
                    ),
                    "context_confirmation_strategies": metadata.get(
                        "context_confirmation_strategies"
                    ),
                    "context_confirmation_evidence": metadata.get(
                        "context_confirmation_evidence"
                    ),
                    "vwap_reference_evidence": metadata.get(
                        "vwap_reference_evidence"
                    ),
                    "vwap_signal_bar_evidence": metadata.get(
                        "vwap_signal_bar_evidence"
                    ),
                    "entry_arrival_price": price,
                    "entry_quote_bid": selected_snapshot.get("bid"),
                    "entry_quote_ask": selected_snapshot.get("ask"),
                    "contract_expiry": str(_contract_expiry) if _contract_expiry else None,
                    "premium_cost_target_adjusted": bool(metadata.get("premium_cost_target_adjusted", False)),
                    "premium_cost_floor_original_target": metadata.get("premium_cost_floor_original_target"),
                    "premium_cost_floor_original_distance": metadata.get("premium_cost_floor_original_distance"),
                    "premium_cost_adjusted_target": metadata.get("premium_cost_adjusted_target"),
                    "decision_ts": now_epoch,
                    "entry_submit_ts": _entry_submit_ts,
                    **(
                        {
                            "runner_approved_replacement_symbol": metadata[
                                "_runner_approved_replacement_symbol"
                            ]
                        }
                        if metadata.get("_runner_approved_replacement_symbol")
                        else {}
                    ),
                },
            )
            self._logger.info(
                "ENTRY_EXECUTION_MODE_RESOLVED symbol=%s trace_id=%s is_live_mode=%s execution_mode=%s env_live_enabled=%s paper_enabled=%s shadow_mode_enabled=%s",
                order_symbol,
                trace_id,
                is_live_mode,
                execution_mode,
                mode_snapshot.env_live_enabled,
                mode_snapshot.paper_enabled,
                mode_snapshot.shadow_mode_enabled,
            )
            # The basket may rotate while the plan is being materialized.
            # Recheck immediately before handing the request to OrderManager;
            # broker-time contract validation still remains authoritative.
            if candidate_contract_generation is not None:
                before_submit_generation = self._current_active_contract_selection()
                if before_submit_generation != candidate_contract_generation:
                    return _reject_after_dedup(
                        reason="candidate_basket_generation_changed",
                        details={
                            "stage": "before_submit",
                            "candidate_basket_version": candidate_contract_generation.basket_version,
                            "current_basket_version": before_submit_generation.basket_version,
                            "order_symbol": order_symbol,
                        },
                    )
            # A queued candidate may outlive its original market regime.
            # Reuse the same manager gate, not a second classifier or risk owner.
            regime_manager = getattr(
                getattr(self, "_strategy_manager", None), "_regime_manager", None
            )
            if is_live_mode and (
                str(execution_mode).upper() == "LIVE" or regime_manager is not None
            ):
                gate_reasons = ()
                try:
                    regime_allowed = regime_manager is not None and regime_manager.can_trade(
                        context={
                            "component": "runner_before_submit", "symbol": order_symbol,
                            "vwap_retest_probe": (
                                metadata.get("regime_guarded_vwap_retest_only") is True
                                and metadata.get("vwap_guarded_unknown_retest") is True
                                and metadata.get("vwap_continuation_proof") == "retest_rebreak"
                            ),
                        },
                        record_decision=False,
                        expected_regime=metadata.get("regime_effective") or "UNKNOWN",
                        expected_completed_bar_timestamp=metadata.get(
                            "regime_completed_bar_timestamp"
                        ),
                    )
                    if regime_manager is not None:
                        gate_reasons = tuple(regime_manager.get_filter_reasons())
                except Exception as exc:
                    self._logger.error("Final regime revalidation failed: %s", exc)
                    regime_allowed = False
                if not regime_allowed:
                    return _reject_after_dedup(
                        reason="regime_changed_or_unavailable_before_submit",
                        details={
                            "stage": "before_submit",
                            "broker_attempted": False,
                            "gate_reasons": gate_reasons,
                        },
                    )
            submit_result_fn = getattr(
                self._order_manager, "submit_trade_plan_result", None
            )
            order_id = None
            submit_reason = "order_rejected"
            submit_details = {"trace_id": trace_id}
            broker_attempted = True
            if callable(submit_result_fn):
                submit_result = submit_result_fn(plan)
                broker_attempted = bool(
                    getattr(submit_result, "broker_attempted", False)
                )
                if submit_result.accepted and submit_result.order_id:
                    order_id = submit_result.order_id
                else:
                    reason_base = str(submit_result.reason or "order_rejected")
                    submit_reason = (
                        reason_base
                        if reason_base.startswith("order_manager_")
                        else f"order_manager_{reason_base}"
                    )
                    submit_details = {
                        **dict(getattr(submit_result, "details", {}) or {}),
                        "trace_id": trace_id,
                        "broker_attempted": broker_attempted,
                    }
                    self._mark_deterministic_execution_reject_cooldown(
                        symbol=order_symbol,
                        reason_key=reason_key,
                        reason=submit_result.reason,
                        now_epoch=now_epoch,
                        broker_attempted=broker_attempted,
                    )
                    if submit_result.reason == "kill_switch_active" and hasattr(
                        self._order_manager, "get_kill_switch_status"
                    ):
                        submit_details["kill_switch_status"] = (
                            self._order_manager.get_kill_switch_status()
                        )
                    self._logger.warning(
                        "RUNNER_ORDER_MANAGER_REJECTED symbol=%s order_symbol=%s reason=%s runner_reason=%s broker_attempted=%s trace_id=%s",
                        base_symbol,
                        order_symbol,
                        submit_result.reason,
                        submit_reason,
                        submit_result.broker_attempted,
                        trace_id,
                        extra={
                            "event": "RUNNER_ORDER_MANAGER_REJECTED",
                            "symbol": base_symbol,
                            "order_symbol": order_symbol,
                            "reason": submit_result.reason,
                            "runner_reason": submit_reason,
                            "broker_attempted": submit_result.broker_attempted,
                            "details": submit_details,
                            "trace_id": trace_id,
                        },
                    )
                    if submit_result.reason == "broker_placement_exception":
                        error_type = str(
                            (submit_details or {}).get("error_type") or "unknown"
                        )
                        cd_key = f"{base_symbol}|{signal.action}|{strategy_name}|{error_type}"
                        cd_seconds = self._order_failure_cooldown_seconds
                        self._order_failure_cooldown_until[cd_key] = (
                            now_epoch + cd_seconds
                        )
                        self._logger.warning(
                            "ORDER_FAILURE_COOLDOWN_MARKED symbol=%s side=%s strategy=%s error_type=%s cooldown_seconds=%s trace_id=%s",
                            base_symbol,
                            signal.action,
                            strategy_name,
                            error_type,
                            cd_seconds,
                            trace_id,
                            extra={
                                "event": "ORDER_FAILURE_COOLDOWN_MARKED",
                                "symbol": base_symbol,
                                "side": signal.action,
                                "strategy": strategy_name,
                                "error_type": error_type,
                                "cooldown_seconds": cd_seconds,
                                "trace_id": trace_id,
                            },
                        )
            else:
                order_id = self._order_manager.submit_trade_plan(plan)
                broker_attempted = True

            if broker_attempted:
                self._order_attempt_window.append(now_epoch)

            if order_id:
                orchestrator = getattr(self, "_orchestrator", None)
                if orchestrator is not None and hasattr(orchestrator, "notify_entry"):
                    orchestrator.notify_entry(signal.symbol, reason="order_accepted")
                strategy_manager = getattr(self, "_strategy_manager", None)
                notify_entry_accepted = getattr(
                    strategy_manager, "notify_entry_accepted", None
                )
                if callable(notify_entry_accepted):
                    try:
                        notify_entry_accepted(
                            strategy_name,
                            option_side,
                            setup_id=(
                                str(metadata.get("setup_id") or "").strip() or None
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001 - order is accepted
                        self._logger.error(
                            "STRATEGY_ENTRY_ACCEPTED_HOOK_FAILED "
                            "strategy=%s side=%s order_id=%s error=%s",
                            strategy_name,
                            option_side,
                            order_id,
                            exc,
                            exc_info=exc,
                        )
                # Stamp the order id onto the execution state machine so stale-state
                # reconciliation can tell a real pending order from a wedged one.
                try:
                    with self._execution_state_lock:
                        _machine = self._execution_state_by_symbol.get(
                            normalize_symbol(trade_symbol or base_symbol)
                        )
                        if (
                            _machine is not None
                            and _machine.state == ExecutionState.ORDER_PENDING
                        ):
                            _machine.set_order_id(str(order_id))
                except Exception:  # noqa: BLE001 - observability only
                    pass
                self._logger.info(
                    "ORDER_SUBMITTED order_id=%s symbol=%s side=%s qty=%s trace_id=%s",
                    order_id,
                    base_symbol,
                    signal.action,
                    qty,
                    trace_id,
                )
                self._underlying_last_signal_ts[underlying] = now_epoch
                self._mark_directional_dedup_submitted(
                    underlying=underlying,
                    option_side=option_side,
                    reason=reason_key,
                    order_id=order_id,
                )
                self._reason_last_signal_ts[underlying_reason_key] = now_epoch
                self._logger.info(
                    "DUPLICATE_DIRECTION_COOLDOWN_MARKED symbol=%s direction=%s reason=order_submitted order_id=%s",
                    base_symbol,
                    option_side,
                    order_id,
                    extra={
                        "event": "DUPLICATE_DIRECTION_COOLDOWN_MARKED",
                        "symbol": base_symbol,
                        "direction": option_side,
                        "reason": "order_submitted",
                        "order_id": order_id,
                    },
                )
                self._submitted_entry_order_context[str(order_id)] = {
                    "symbol": base_symbol,
                    "base_symbol": base_symbol,
                    "underlying": underlying,
                    "option_side": option_side,
                    "reason_key": reason_key,
                    "underlying_reason_key": underlying_reason_key,
                    "ts": now_epoch,
                }
                try:
                    self._record_trade(
                        base_symbol,
                        TradeRecord(
                            timestamp,
                            signal.action,
                            qty,
                            price or 0.0,
                            "submitted",
                            signal.reason,
                            order_id,
                        ),
                    )
                except Exception as rec_exc:
                    self._logger.error("record_trade failed: %s", rec_exc)
                self._record_trade_decision_snapshot(
                    symbol=base_symbol,
                    direction=option_side,
                    final_reason="order_submitted",
                    candidate_count=(
                        len(valid_snapshots) if "valid_snapshots" in locals() else None
                    ),
                    candidate_rejects=getattr(
                        self._trade_candidate_selector, "_last_rejects", {}
                    ),
                    selected_candidate=base_symbol,
                    strategy_allowed=True,
                    risk_allowed=True,
                    order_submitted=True,
                    trace_id=trace_id,
                    signal_id=signal.deterministic_id,
                    research_context=(
                        {
                            **decision_research_context,
                            "decision_stage": "order_submitted",
                        }
                        if decision_research_context
                        else None
                    ),
                )
                # Terminal setup observability is downstream of the accepted
                # broker order. It never influences the entry or risk decision.
                try:
                    transition_setup(
                        SetupStage.BROKER_ACCEPTED,
                        metadata,
                        strategy=metadata.get("strategy") or signal_strategy,
                        symbol=signal.symbol,
                        side=option_side,
                        reason=str(order_id),
                    )
                except Exception as lifecycle_exc:  # noqa: BLE001 - telemetry only
                    self._logger.warning(
                        "SETUP_LIFECYCLE_BROKER_ACCEPTED_TELEMETRY_FAILED "
                        "error_type=%s",
                        type(lifecycle_exc).__name__,
                    )
                return SignalExecutionResult(
                    True,
                    "order_submitted",
                    order_id=order_id,
                    details={"trace_id": trace_id},
                )
            else:
                deterministic_rejections = {
                    "order_manager_place_order_rejected",
                    "order_manager_order_rejected",
                    "order_manager_fatal_order_error",
                    "order_manager_invalid_quantity",
                    "order_manager_invalid_symbol",
                    "order_manager_insufficient_margin",
                    "order_manager_broker_rejected",
                    "order_manager_protected_price_invalidates_bracket",
                    "order_manager_protected_limit_unavailable",
                    "order_manager_quote_unavailable",
                    "order_manager_quote_stale",
                    "order_manager_spread_too_wide",
                    "order_manager_depth_insufficient",
                    "order_manager_kill_switch_active",
                }
                if not broker_attempted or submit_reason in deterministic_rejections:
                    self._mark_directional_dedup_failed(
                        underlying=underlying,
                        option_side=option_side,
                        reason=reason_key,
                    )
                else:
                    # Both the former reason-matching and default paths marked
                    # broker-attempted ambiguous failures identically.
                    self._mark_directional_dedup_uncertain(
                        underlying=underlying,
                        option_side=option_side,
                        reason=reason_key,
                        trace_id=trace_id,
                        details={
                            "submit_reason": submit_reason,
                            **dict(submit_details or {}),
                        },
                    )
                self._logger.info(
                    "DUPLICATE_DIRECTION_COOLDOWN_NOT_MARKED symbol=%s reason=no_order_submitted",
                    base_symbol,
                    extra={
                        "event": "DUPLICATE_DIRECTION_COOLDOWN_NOT_MARKED",
                        "symbol": base_symbol,
                        "reason": "no_order_submitted",
                    },
                )
                # Preserve the causal fields. This warning previously carried
                # only the symbol, so a rejection could not be attributed to a
                # safety gate, local validation, margin/sizing or an actual
                # broker failure -- and could not be correlated with the
                # matching RUNNER_ORDER_MANAGER_REJECTED record. All of
                # submit_reason, submit_details, broker_attempted and trace_id
                # are already in scope here; they were simply discarded.
                # broker_attempted is the key discriminator: False means the
                # order never reached the broker.
                _reject_details = dict(submit_details or {})
                log_throttled(
                    self._logger,
                    f"runner_order_rejected_{base_symbol}_{submit_reason}",
                    "ORDER_REJECTED by order_manager symbol=%s reason=%s "
                    "broker_attempted=%s trace_id=%s"
                    % (base_symbol, submit_reason, broker_attempted, trace_id),
                    interval_sec=300.0,
                    level=logging.WARNING,
                    extra={
                        "event": "ORDER_REJECTED",
                        "symbol": base_symbol,
                        "order_symbol": order_symbol,
                        "reason": submit_reason,
                        "broker_attempted": broker_attempted,
                        "trace_id": trace_id,
                        "signal_id": getattr(signal, "signal_id", None),
                        "details": _reject_details,
                    },
                )
                self._reset_execution_state(base_symbol)
                self._record_trade_decision_snapshot(
                    symbol=base_symbol,
                    direction=option_side,
                    final_reason=submit_reason,
                    candidate_count=(
                        len(valid_snapshots) if "valid_snapshots" in locals() else None
                    ),
                    candidate_rejects=getattr(
                        self._trade_candidate_selector, "_last_rejects", {}
                    ),
                    selected_candidate=base_symbol,
                    strategy_allowed=True,
                    risk_allowed=False,
                    order_submitted=False,
                    trace_id=trace_id,
                    research_context=(
                        {
                            **decision_research_context,
                            "decision_stage": "order_manager",
                            "rejection_stage": "order_manager",
                        }
                        if decision_research_context
                        else None
                    ),
                )
                return SignalExecutionResult(
                    False, submit_reason, details=submit_details
                )

        except Exception as exc:
            if dedup_reserved and dedup_key_context:
                self._mark_directional_dedup_failed(**dedup_key_context)
                self._logger.warning(
                    "DIRECTIONAL_DEDUP_ROLLED_BACK reason=entry_exception trace_id=%s underlying=%s option_side=%s reason_key=%s",
                    trace_id,
                    dedup_key_context.get("underlying"),
                    dedup_key_context.get("option_side"),
                    dedup_key_context.get("reason"),
                    extra={
                        "event": "DIRECTIONAL_DEDUP_ROLLED_BACK",
                        "rollback_reason": "entry_exception",
                        "trace_id": trace_id,
                        **dedup_key_context,
                    },
                )
            self._logger.error("🔴 ENTRY LOGIC CRASH: %s", exc, exc_info=True)
            self._reset_execution_state(base_symbol)
            return SignalExecutionResult(
                False,
                "entry_exception",
                details={"trace_id": trace_id, "error": str(exc)},
            )

    def notify_entry_order_failed(
        self, *, order_id: str, symbol: str | None = None, reason: str = "unknown"
    ) -> None:
        context = self._submitted_entry_order_context.get(str(order_id), {})
        underlying = str(
            context.get("underlying")
            or self._extract_underlying(symbol or "")
            or "NIFTY"
        )
        underlying_reason_key = str(context.get("underlying_reason_key") or "")
        has_position = False
        if self._position_manager is not None and symbol:
            try:
                has_position = bool(self._position_manager.has_open_position(symbol))
            except Exception:
                has_position = True
        if not has_position:
            resolved_symbol = str(symbol or context.get("symbol") or "")
            if resolved_symbol:
                self._release_entry_guards(
                    resolved_symbol,
                    start_cooldown=False,
                    reason=f"entry_order_{reason}",
                )
            orchestrator = getattr(self, "_orchestrator", None)
            if orchestrator is not None and hasattr(
                orchestrator, "clear_direction_lock"
            ):
                try:
                    orchestrator.clear_direction_lock(
                        reason="entry_order_failed",
                        symbol=symbol or str(context.get("symbol") or ""),
                    )
                except Exception:
                    pass
            self._underlying_last_signal_ts.pop(underlying, None)
            if underlying_reason_key:
                self._reason_last_signal_ts.pop(underlying_reason_key, None)
        self._submitted_entry_order_context.pop(str(order_id), None)
        self._logger.info(
            "ENTRY_ORDER_FAILED_RECONCILED order_id=%s symbol=%s reason=%s has_position=%s",
            order_id,
            symbol or context.get("symbol"),
            reason,
            has_position,
        )


    def _extract_underlying(self, symbol: str) -> str:
        """Extract underlying symbol. Args: symbol. Returns: underlying. Raises: none."""
        raw = str(symbol or "").strip().upper()
        if not raw:
            return ""
        if ":" in raw:
            _, raw = raw.split(":", 1)
        compact = "".join(raw.replace("_", " ").split())
        if compact.startswith("BANKNIFTY"):
            return "BANKNIFTY"
        if compact.startswith("FINNIFTY"):
            return "FINNIFTY"
        if compact.startswith("NIFTY"):
            return "NIFTY"
        import re

        match = re.match(r"^([A-Z]+)", compact)
        if match:
            prefix = match.group(1)
            if prefix in {"NFO", "NSE"}:
                return "NIFTY"
            return prefix
        return compact

    @staticmethod
    def _extract_strike_from_symbol(symbol: str) -> int | None:
        """Extract option strike via active-basket SSOT parser."""
        return extract_symbol_strike(str(symbol or ""))

    def _stale_tick_threshold_for_symbol(self, symbol: str) -> float:
        """Return configured stale threshold for symbol type."""
        return float(stale_threshold_for_symbol(symbol, is_market_open_now()))

    def _handle_exit_signal(
        self,
        signal: Signal,
        base_symbol: str,
        trade_symbol: str,
        trade_price: float,
        timestamp: datetime,
    ) -> None:
        """Direct order_manager exit path — no ExecutionEngine middleman."""
        try:
            self._logger.debug(
                "Entered StrategyRunner._handle_exit_signal (Direct OrderManager Flow)",
                extra={"event": "exit_signal_inner", "symbol": base_symbol},
            )

            # ── PHASE 2: SIGNAL_RECEIVED log ────────────────────────────────
            self._logger.info(
                "SIGNAL_RECEIVED symbol=%s action=%s reason=%s",
                signal.symbol,
                signal.action,
                signal.reason,
            )

            if not self._order_manager:
                self._logger.critical(
                    "ORDER_BLOCKED: order_manager is None — cannot execute exit for %s",
                    base_symbol,
                )
                return
            now_epoch = time.time()
            underlying = self._extract_underlying(base_symbol) or base_symbol
            reason_key = str(signal.reason or "unknown")

            # Determine exit side from action
            if signal.action == "CLOSE_LONG":
                exit_side = "SELL"
            elif signal.action == "CLOSE_SHORT":
                exit_side = "BUY"
            else:
                self._logger.critical(
                    "ORDER_BLOCKED: unknown exit action=%s for %s",
                    signal.action,
                    base_symbol,
                )
                return

            # Resolve quantity from position manager
            qty = int(signal.quantity or 0)
            if qty <= 0 and self._position_manager:
                pos = self._position_manager.get_position(base_symbol)
                if pos:
                    qty = abs(int(getattr(pos, "quantity", 0)))
            if qty <= 0:
                self._logger.critical(
                    "ORDER_BLOCKED: cannot determine exit qty for %s", base_symbol
                )
                return

            from nifty_scalper_bot.execution.order_manager import ExitIntent

            exit_intent = ExitIntent(
                symbol=base_symbol,
                qty=qty,
                product="MIS",
                exchange="NFO",
                order_type="MARKET",
                tag=f"runner_{signal.action.lower()}",
            )

            self._logger.info(
                "EXIT_TRIGGERED symbol=%s side=%s qty=%s reason=%s",
                base_symbol,
                exit_side,
                qty,
                signal.reason,
            )

            order_id = self._order_manager.place_reduce_only_exit(exit_intent)

            if order_id:
                self._logger.info(
                    "ORDER_SUBMITTED order_id=%s symbol=%s side=%s qty=%s (EXIT)",
                    order_id,
                    base_symbol,
                    exit_side,
                    qty,
                )
                self._underlying_last_signal_ts[underlying] = now_epoch
                self._reason_last_signal_ts[
                    self._reason_order_cooldown_key(
                        underlying=underlying,
                        option_side=infer_option_side(
                            base_symbol, getattr(signal, "metadata", {}) or {}
                        ),
                        reason_key=reason_key,
                    )
                ] = now_epoch
                try:
                    self._record_trade(
                        base_symbol,
                        TradeRecord(
                            timestamp,
                            signal.action,
                            qty,
                            trade_price,
                            "submitted",
                            signal.reason,
                            order_id,
                        ),
                    )
                except Exception as rec_exc:
                    self._logger.error("record_trade failed: %s", rec_exc)
            else:
                self._logger.warning(
                    "🔴 EXIT REJECTED by order_manager for %s — check ORDER_BLOCKED logs above",
                    base_symbol,
                )

        except Exception as exc:
            self._logger.error("🔴 EXIT LOGIC CRASH: %s", exc, exc_info=True)

    # [PASTE THIS METHOD INTO StrategyRunner CLASS]
    def calculate_portfolio_greeks(self) -> dict[str, float]:
        """Calculate portfolio-level Greeks aggregation."""
        try:
            from nifty_scalper_bot.indicators.greeks import BlackScholesCalculator
        except ImportError:
            return {"net_delta": 0.0, "net_gamma": 0.0, "net_theta": 0.0}

        calculator = BlackScholesCalculator()
        net_delta = 0.0
        net_gamma = 0.0
        net_theta = 0.0

        if not self._position_manager:
            return {"net_delta": 0.0, "net_gamma": 0.0, "net_theta": 0.0}

        # Fetch Spot Price (Simplified for robustness)
        spot = 26000.0  # Default fallback

        # ✅ FIX: Try both attribute names to be safe
        mdm = self._market_data

        if mdm:
            # Try getting LTP
            ltp = self._get_spot_price()
            if ltp and ltp > 0:
                spot = ltp

        for pos in self._position_manager.get_all_positions():
            if pos.quantity == 0 or "NIFTY" not in pos.symbol:
                continue

            try:
                # Extract Strike & Type from Symbol (e.g. NIFTY25DEC26000CE)
                import re

                match = re.search(r"(\d{5})([CP]E)", pos.symbol)
                if not match:
                    continue

                strike = float(match.group(1))
                opt_type = match.group(2)

                # Dynamic Time to Expiry (Target: 15:30 on Expiry Day)
                # Simplified: 1 day to expiry
                t_years = 1.0 / 365.0

                # IV Estimate (Using ATR proxy or fixed 15%)
                iv = 0.15

                greeks = calculator.calculate_greeks(
                    spot, strike, t_years, iv, opt_type
                )

                # Directional Adjustment
                sign = 1 if pos.side == "LONG" else -1
                net_delta += sign * pos.quantity * greeks.delta
                net_gamma += sign * pos.quantity * greeks.gamma
                net_theta += sign * pos.quantity * greeks.theta
            except Exception:
                continue

        return {"net_delta": net_delta, "net_gamma": net_gamma, "net_theta": net_theta}

    @staticmethod
    def _is_authoritative_accepted_entry_record(record: TradeRecord) -> bool:
        """Return whether a record proves that an entry was accepted."""
        return (
            str(record.action or "").upper() in {"BUY", "SELL"}
            and int(record.quantity or 0) > 0
            and bool(str(record.order_id or "").strip())
            and str(record.status or "").strip().lower()
            in {"submitted", "accepted", "open", "filled", "complete", "completed"}
        )

    def _record_trade(self, symbol: str, record: TradeRecord) -> None:
        """Record a trade for auditing and persistence."""
        with self._lock:
            state = self._symbol_state.get(symbol)
            if state is None:
                return

            state.trade_history.append(record)
            if self._is_authoritative_accepted_entry_record(record):
                state.last_trade_at = _coerce_epoch_seconds(record.timestamp)
                state.last_order_id = record.order_id
                state.last_trade_symbol = symbol

        manager = self._persistent_state
        if manager is not None:
            payload = {"symbol": symbol, **record.to_dict()}
            try:
                manager.save_trade(payload)
            except Exception as exc:
                self._logger.error("Failure in _record_trade persistence: %s", exc)

    def _monthly_lockout_active(
        self, expiry: datetime, timestamp: datetime
    ) -> tuple[bool, float]:
        """Return monthly expiry lockout state and minutes to expiry."""
        if self._monthly_halt_minutes <= 0:
            return False, 0.0

        if not _is_monthly_expiry(expiry):
            return False, 0.0

        expiry_dt = expiry if expiry.tzinfo else expiry.replace(tzinfo=timezone.utc)
        now_dt = (
            timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)
        )

        minutes_to_expiry = (expiry_dt - now_dt).total_seconds() / 60.0

        if minutes_to_expiry < 0:
            return False, minutes_to_expiry

        return minutes_to_expiry <= self._monthly_halt_minutes, minutes_to_expiry

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        """Normalize symbol to canonical exchange-qualified form."""
        normalized = enforce_canonical(normalize_symbol(symbol))
        if not normalized:
            msg = "symbol must not be empty"
            raise ValueError(msg)
        return normalized


__all__ = [
    "StrategyRunner",
    "StrategyRunnerConfig",
    "SymbolState",
    "SymbolRuntimeState",
    "TradeRecord",
    "OrderRouter",
]
