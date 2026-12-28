# fmt: off
# ruff: noqa: E501,I001,F401,F841,E402
# mypy: ignore-errors
"""Thread-safe bracket manager with virtual (internal) SL/TP execution.

Runtime role:
- Persist confirmed entry cumulative quantity so a delayed smaller fill cannot
  shrink existing protection or re-anchor its price. Legacy inferred quantity
  remains correctable by the first explicit broker fill quantity.
- Replaces broker-side bracket orders with high-speed internal monitoring of
  stop-loss and take-profit for each open position.
- Supports ATR trailing, multi-target exits (TP1/TP2), partial scaling, and
  orphan/position resync.
- LIVE executable bid/ask cache ages from broker event time, never receipt time.
- _record_trade_quality_shadow separates cached top bids from same-tick
  full-lot, timestamp-attested bid evidence for research only; never controls stops.
- _is_replayed_protection_tick permanently vetoes provably pre-fill or
  out-of-order exchange events, retaining legitimate same-second updates.
- _range_vwap_underlying_exit_action reuses the existing protective/target exit
  dispatcher with a verified active futures cache and frozen session-VWAP
  invalidation/target carried through the canonical TradePlan provenance.
- _time_stop_action enforces the Range VWAP strategy-specific maximum hold
  regardless of the optional global stalled-position time-stop setting. The
  watchdog also checks that absolute deadline without a new option tick,
  using only a fresh canonical exit book and the existing exit dispatcher;
  stale/missing books leave protection and quote recovery intact.
- Reconciles later cumulative entry fills via _reconcile_active_entry_vwap
  without resetting the original trade clock, protective ratchet or exit state.
- Broker order completion cannot close a residual position; emergency market
  flatten verifies signed net residual after terminal cancellation.
- LIVE bracket-specific flatness checks require exact broker product identity.
- reconcile_symbol_flat has an opt-in broker-filled-stop settlement mode for
  ghost cleanup: journal a proven protective exit before removing the bracket;
  defer on missing fill or unresolved ledger accounting.
- Exit escalation reserves atomically under _lock (_reserve_exit_escalation_locked)
  and runs cancel/status/position/MARKET I/O outside _lock
  (_dispatch_reserved_exit_escalation), scoping residuals by product, allowing
  retry after unconfirmed cancels, and always recording broker order IDs.
- Post-fill stop geometry validates tick bounds, approved risk budget, and
  monotonic protection (never loosening an acknowledged exchange or trailed
  stop); TIME_STOP/RANGE_VWAP_MAX_HOLD exits price off executable bid/ask with
  a bounded concession; restored-bracket subscriptions forward tick payloads
  and exchange timestamps.

Position in the pipeline:
    execution/order_manager.py -> THIS FILE (bracket_manager.py)
    (monitors fills/positions and issues exit orders back through the order path)

Owns / does NOT own:
- Owns: the virtual bracket state per position (SL/TP/trailing) and the decision
  to fire an exit.
- Does NOT own: entry decisions (runner) or raw order placement mechanics
  (order_manager). It decides WHEN to exit; placement still goes through the path.

Safe-edit notes:
- Live money and thread-sensitive (RLock-guarded). Preserve locking and the
  exit-trigger logic; a missed/duplicated exit is a real financial risk.
- Initial exchange stop placement remains unverified until exact broker readback;
  an ambiguous failed amend requires reconciliation before another modify.
- Linked-portfolio group exits are currently broker-truth diagnostic only;
  this owner never blindly submits a portfolio leg or claims flat by intent.
- Every ordered protection tick is assessed even when second-resolution Kite
  exchange timestamps repeat; a failed deferred exit must not kill the worker.
"""

from __future__ import annotations

from collections import deque
import hashlib
from contextlib import suppress
from queue import Queue
import threading
from threading import RLock
import time
import json
import logging
import os
import tempfile
from nifty_scalper_bot.config.env_utils import parse_float_env, parse_int_env
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import math
from pathlib import Path

_THREADING_MODULE = threading
_RLOCK_CLASS = RLock
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    cast,
    runtime_checkable,
)

from nifty_scalper_bot.utils.log_throttle import log_throttled as log_throttled_live
from nifty_scalper_bot.utils.logging import get_logger
from nifty_scalper_bot.utils.symbols import normalize_symbol
from nifty_scalper_bot.execution.exchange_stop_proof import verify_exchange_stop_order
from nifty_scalper_bot.execution.position_snapshot import (
    PositionSnapshot,
    PositionSnapshotError,
    decode_position_snapshot,
)

from nifty_scalper_bot.execution.readiness import resolve_quote_bid_ask_spread
from nifty_scalper_bot.utils.pricing import (
    canonical_stop_limit_prices,
    configured_stop_limit_buffer_pct,
)

try:
    from nifty_scalper_bot.risk.cost_model import (
        estimate_round_trip_cost,
        minimum_net_reward_risk,
    )
except ImportError:  # pragma: no cover - cost model is always present in prod
    estimate_round_trip_cost = None  # type: ignore[assignment]
    minimum_net_reward_risk = None  # type: ignore[assignment]

# --- NEW IMPORTS FOR WORLD-CLASS TRAILING ---
try:
    from nifty_scalper_bot.indicators.atr_provider import SafeATRProvider

    # Assuming TrailingSpec is defined in adaptive_trailing or we define a local fallback
    from nifty_scalper_bot.execution.adaptive_trailing import (
        AdaptiveTrailingController,
        TrailingSpec,
    )
except ImportError:
    SafeATRProvider = None
    AdaptiveTrailingController = None

    # Fallback definition if import fails
    @dataclass
    class TrailingSpec:  # type: ignore[no-redef]
        trail_by: float
        step: float
        activation: float


if TYPE_CHECKING:
    from journal.trade_journal import TradeJournal
    from nifty_scalper_bot.infra.metrics import MetricsCollector

# --------------------------------------------------------------------------
# METRICS INTEGRATION
# --------------------------------------------------------------------------
METRICS_AVAILABLE = False
METRICS = None

LOGGER = get_logger(__name__)


def _build_exit_correlation_id(*, bracket_id: str, attempt: int) -> str:
    """Return a broker-safe Zerodha tag for correlating exit callbacks."""

    digest = hashlib.blake2s(str(bracket_id).encode("utf-8"), digest_size=4).hexdigest()
    raw = f"exit_{digest}_{int(attempt)}"
    safe = "".join(ch for ch in raw if ch.isalnum() or ch in {"_", "-"})
    return (safe or "ex")[:20]


def _round_to_tick(price: float, tick_size: float = 0.05) -> float:
    """Round *price* to broker-compatible tick precision."""
    if tick_size <= 0:
        return round(price, 2)
    return round(round(float(price) / tick_size) * tick_size, 2)


def _normalize_bracket_side(side: str) -> str:
    """Normalize side to 'BUY'/'SELL' for consistent bracket comparisons.

    CRITICAL FIX (6 Feb 2026): attach_orphan_position stored 'LONG'/'SHORT'
    but _evaluate_exit_fast compared against 'BUY'/'SELL', causing SL to NEVER trigger.
    """
    s = side.strip().upper()
    if s in ("BUY", "LONG"):
        return "BUY"
    if s in ("SELL", "SHORT"):
        return "SELL"
    raise ValueError(f"Invalid bracket side: {side!r}. Must be BUY/LONG or SELL/SHORT.")


_FILLED_STATUSES = {"FILLED", "COMPLETE", "COMPLETED"}
_CANCELLED_STATUSES = {"CANCELLED", "REJECTED", "CANCELED"}
_ENTRY_WITH_FILL_EVIDENCE_STATUSES = _FILLED_STATUSES | _CANCELLED_STATUSES | {
    "OPEN", "PARTIAL", "PARTIAL_FILLED", "PARTIALLY FILLED", "PARTIALLY_FILLED",
}
_TERMINAL_OWNERSHIP_STATES = {"CLOSED", "EXIT_FILLED", "EXIT_RECONCILED_FLAT"}


def _is_nonterminal_owner(bracket: Any) -> bool:
    """Return whether a bracket still owns its symbol lifecycle."""
    with suppress(Exception):
        if int(getattr(bracket, "remaining_quantity", 0) or 0) <= 0:
            return False
    if bool(getattr(bracket, "exit_executed", False)):
        return False
    state = str(getattr(bracket, "exit_state", "") or "").upper()
    return state not in _TERMINAL_OWNERSHIP_STATES


def _existing_owner(
    manager: Any,
    symbol: str,
    order_id: str | None = None,
) -> Any | None:
    """Return another non-terminal bracket already owning the symbol."""
    brackets = getattr(manager, "_brackets", {})
    if not isinstance(brackets, Mapping):
        return None
    canonical_symbol = normalize_symbol(symbol)
    for bracket in brackets.values():
        if order_id and str(getattr(bracket, "entry_order_id", "")) == str(order_id):
            continue
        if normalize_symbol(str(getattr(bracket, "symbol", "") or "")) != canonical_symbol:
            continue
        if _is_nonterminal_owner(bracket):
            return bracket
    return None
# Seconds after entry fill during which ticks older than the fill timestamp
# are rejected (pre-fill/replayed signal ticks must not fire a false exit).
STALE_TICK_ARM_WINDOW_SEC = 5.0


def tick_exchange_epoch(
    tick: Mapping[str, Any], *, allow_receipt: bool = True
) -> float | None:
    """Read event epoch; receipt fallback is for legacy protection routing only."""
    for key in (
        "exchange_timestamp",
        "timestamp",
        "last_trade_time",
        "last_traded_time",
        "last_trade_timestamp",
        "received_at",
        "received_ts",
        "received_time",
    ):
        if not allow_receipt and key.startswith("received_"):
            break
        raw = tick.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, str):
            try:
                parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            # Never guess the timezone of an ambiguous string.
            if parsed.tzinfo is None:
                continue
            value = parsed.timestamp()
        elif isinstance(raw, (int, float)):
            value = float(raw)
            if value > 1e12:
                value /= 1000.0
        elif hasattr(raw, "timestamp"):
            try:
                value = float(raw.timestamp())
            except (TypeError, ValueError, OSError, OverflowError):
                continue
        else:
            continue
        if math.isfinite(value) and value > 0.0:
            return value
    return None

_PROTECTIVE_EXIT_REASON_TOKENS = (
    "HARD_SL_BREACH",
    "WATCHDOG_HARD_SL",
    "FORCED_SL_EXIT",
    "EOD_FLATTEN",
    "EXIT_ESCALATED",
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------
# PROTOCOLS
# --------------------------------------------------------------------------
@runtime_checkable
class SupportsCancelOrder(Protocol):
    """Protocol representing broker cancel capability."""

    def cancel_order(self, order_id: str, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class SupportsModifyOrder(Protocol):
    """Protocol representing broker order modification capability."""

    def modify_order(self, order_id: str, **kwargs: Any) -> Any: ...


# --------------------------------------------------------------------------
# DATA STRUCTURES
# --------------------------------------------------------------------------


class BracketExitLifecycle(str, Enum):
    OPEN_PENDING_FILL = "OPEN_PENDING_FILL"
    OPEN_ACTIVE = "OPEN_ACTIVE"
    EXIT_TRIGGERED = "EXIT_TRIGGERED"
    EXIT_ORDER_PENDING = "EXIT_ORDER_PENDING"
    EXIT_ORDER_SUBMITTED = "EXIT_ORDER_SUBMITTED"
    EXIT_PARTIALLY_FILLED = "EXIT_PARTIALLY_FILLED"
    EXIT_FILLED = "EXIT_FILLED"
    EXIT_REJECTED_RETRYABLE = "EXIT_REJECTED_RETRYABLE"
    EXIT_REJECTED_FATAL = "EXIT_REJECTED_FATAL"
    EXIT_RECONCILED_FLAT = "EXIT_RECONCILED_FLAT"
    EXIT_FAILED_ESCALATED = "EXIT_FAILED_ESCALATED"
    CLOSED = "CLOSED"


class BracketTickDecision(str, Enum):
    HOLD = "HOLD"
    TRAIL_UPDATED = "TRAIL_UPDATED"
    EXIT_STOP = "EXIT_STOP"
    EXIT_TARGET = "EXIT_TARGET"
    EXIT_RISK = "EXIT_RISK"


@dataclass
class TargetLevel:
    """Represents a partial profit target level."""

    price: float
    quantity: int
    executed: bool = False
    name: str = "TP"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe target snapshot."""
        return {
            "price": float(self.price),
            "quantity": int(self.quantity),
            "executed": bool(self.executed),
            "name": str(self.name),
        }


@dataclass
class BracketState:
    """
    State container for a managed trade exit.
    Held in memory; survives restarts if persisted via TradeStore.
    """

    entry_order_id: str
    symbol: str
    side: str  # Entry Side (BUY/SELL)
    quantity: int  # Original Quantity
    entry_price: float

    # Execution Triggers
    sl_trigger_price: float
    tp_trigger_price: float  # Final/Ultimate TP
    initial_sl_trigger_price: float = 0.0
    requested_entry_quantity: int = 0
    broker_confirmed_entry_quantity: int = 0

    # Multi-Target & Scaling State (NEW)
    remaining_quantity: int = 0
    tp_levels: List[TargetLevel] = field(default_factory=list)

    # Trailing & Logic State (NEW)
    is_virtual: bool = True
    active: bool = True  # If False, waits for confirmation or is finished
    trailing_enabled: bool = True
    trailing_config: Dict[str, Any] = field(
        default_factory=dict
    )  # e.g. {'mode': 'ATR', 'mult': 1.5}
    virtual_sl_id: str = ""  # ID for the Adaptive Controller

    # Market Data Tracking (NEW)
    highest_ltp: float = 0.0  # High water mark since entry (for BUY)
    lowest_ltp: float = float("inf")  # Low water mark since entry (for SELL)
    last_ltp: float = 0.0  # Latest price seen
    previous_ltp: float = 0.0  # Previous tick for stop-loss cross detection

    # Metadata
    tag: str | None = None
    trade_provenance: Dict[str, Any] = field(default_factory=dict)
    entry_order_intent: str = "ENTRY"
    trade_lifecycle_id: str | None = None
    linked_exit_order_ids: list[str] = field(default_factory=list)
    exchange_stop_order_id: str | None = None
    exchange_stop_quantity: int = 0
    exchange_stop_trigger_price: float | None = None
    exchange_stop_limit_price: float | None = None
    exchange_stop_triggered_at: float | None = None
    exchange_stop_degraded_reason: str | None = None
    exchange_stop_modify_count: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    exit_executed: bool = False
    # Tracks the most recently submitted (but not yet confirmed filled) exit order.
    # Set by _fire_exits_batch / _watchdog_exit_loop when the exit order is placed.
    # Cleared to None once the exit is confirmed FILLED, or used by
    # _handle_order_rejected / on_order_update(CANCELLED) to reactivate the bracket
    # when Zerodha rejects/cancels the exit order.
    pending_exit_order_id: str | None = None
    exit_in_progress: bool = False
    entry_confirmed: bool = False
    monitoring_only: bool = False
    entry_status: str = "PENDING_ENTRY"
    exit_state: str = BracketExitLifecycle.OPEN_PENDING_FILL.value
    exit_order_id: str | None = None
    exit_submission_inflight: bool = False
    exit_intent: str | None = None
    expected_exit_side: str | None = None
    expected_exit_qty: int = 0
    exit_correlation_id: str | None = None
    entry_fill_price: float | None = None
    # Wall-clock time the entry fill was confirmed (bracket activation).
    # Used to reject pre-fill/replayed ticks against a freshly activated bracket.
    entry_fill_ts: float | None = None
    exit_reason: str | None = None
    exit_triggered_at: float | None = None
    exit_submitted_at: float | None = None
    exit_arrival_price: float | None = None
    exit_quote_bid: float | None = None
    exit_quote_ask: float | None = None
    exit_order_type: str | None = None
    exit_market_fallback: bool = False
    exit_rejected_attempts: int = 0
    exit_attempt_count: int = 0
    last_exit_attempt_at: float | None = None
    last_exit_error: str | None = None
    exit_pending: bool = False
    next_exit_attempt_at: float | None = None
    last_exit_summary_at: float = 0.0
    closed_at: float | None = None
    position_flat_confirmed: bool = False
    flat_nonterminal_since_monotonic: float | None = None
    flat_nonterminal_since_utc: str | None = None
    close_source: str | None = None
    exit_price: float | None = None
    escalated_at: float | None = None
    # True once the forced MARKET exit on escalation has been fired, so it happens
    # exactly once per bracket (not every reconcile cycle).
    _market_escalation_fired: bool = False
    _market_escalation_in_flight: bool = False
    _escalation_generation: int = 0
    _atr_warning_logged: bool = False
    ledger_realized_pnl: dict[str, Any] | None = None
    _ledger_pending_entry_price: float | None = None
    _ledger_pending_exit_order_id: str | None = None
    _ledger_pending_exit_quantity: int = 0
    _ledger_pending_exit_price: float | None = None
    _ledger_pending_exit_target: str | None = None
    _ledger_release_hook_fired: bool = False
    _filled_exit_sync_started_at: float = 0.0
    _filled_exit_sync_order_id: str | None = None
    _last_exit_reconcile_at: float = 0.0
    last_processed_tick_id: str | None = None
    last_trail_price: float | None = None
    trail_revision: int = 0
    product: str = "MIS"

    @property
    def bracket_id(self) -> str:
        return self.entry_order_id

    @property
    def entry_qty(self) -> int:
        return self.quantity

    @property
    def remaining_qty(self) -> int:
        return self.remaining_quantity

    @remaining_qty.setter
    def remaining_qty(self, value: int) -> None:
        self.remaining_quantity = int(value)

    @property
    def current_sl(self) -> float:
        return self.sl_trigger_price

    @current_sl.setter
    def current_sl(self, value: float) -> None:
        self.sl_trigger_price = float(value)

    @property
    def current_target(self) -> float:
        return self.tp_trigger_price

    @current_target.setter
    def current_target(self, value: float) -> None:
        self.tp_trigger_price = float(value)

    @property
    def trailing_state(self) -> Dict[str, Any]:
        return self.trailing_config

    def __post_init__(self):
        self.side = _normalize_bracket_side(self.side)
        self.product = str(self.product or "MIS").strip().upper()
        if self.requested_entry_quantity <= 0:
            self.requested_entry_quantity = self.quantity
        # Auto-initialize state fields if not set
        if self.remaining_quantity == 0:
            self.remaining_quantity = self.quantity

        # Initialize High/Low water marks with entry price
        if self.highest_ltp == 0.0 or self.highest_ltp < self.entry_price:
            self.highest_ltp = self.entry_price

        if self.lowest_ltp == float("inf") or self.lowest_ltp > self.entry_price:
            self.lowest_ltp = self.entry_price
        if self.initial_sl_trigger_price <= 0:
            self.initial_sl_trigger_price = self.sl_trigger_price

    # ✅ FIX: Add Serialization for Persistence
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for SQLite persistence."""
        return {
            "entry_order_id": self.entry_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "requested_entry_quantity": self.requested_entry_quantity,
            "broker_confirmed_entry_quantity": self.broker_confirmed_entry_quantity,
            "entry_price": self.entry_price,
            "sl_trigger_price": self.sl_trigger_price,
            "tp_trigger_price": self.tp_trigger_price,
            "initial_sl_trigger_price": self.initial_sl_trigger_price,
            "remaining_quantity": self.remaining_quantity,
            "tp_levels": [tp.to_dict() for tp in self.tp_levels],
            "is_virtual": self.is_virtual,
            "active": self.active,
            "trailing_enabled": self.trailing_enabled,
            "trailing_config": self.trailing_config,
            "highest_ltp": self.highest_ltp,
            "lowest_ltp": self.lowest_ltp,
            "last_ltp": self.last_ltp,
            "tag": self.tag,
            "product": self.product,
            "trade_provenance": dict(self.trade_provenance),
            "linked_exit_order_ids": list(self.linked_exit_order_ids),
            "exchange_stop_order_id": self.exchange_stop_order_id,
            "exchange_stop_quantity": self.exchange_stop_quantity,
            "exchange_stop_trigger_price": self.exchange_stop_trigger_price,
            "exchange_stop_limit_price": self.exchange_stop_limit_price,
            "exchange_stop_triggered_at": self.exchange_stop_triggered_at,
            "exchange_stop_degraded_reason": self.exchange_stop_degraded_reason,
            "exchange_stop_modify_count": self.exchange_stop_modify_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "exit_executed": self.exit_executed,
            "pending_exit_order_id": self.pending_exit_order_id,
            "previous_ltp": self.previous_ltp,
            "exit_in_progress": self.exit_in_progress,
            "entry_confirmed": self.entry_confirmed,
            "monitoring_only": self.monitoring_only,
            "entry_status": self.entry_status,
            "exit_state": self.exit_state,
            "exit_order_id": self.exit_order_id or self.pending_exit_order_id,
            "exit_correlation_id": self.exit_correlation_id,
            "entry_fill_price": self.entry_fill_price,
            "entry_fill_ts": self.entry_fill_ts,
            "exit_reason": self.exit_reason,
            "exit_triggered_at": self.exit_triggered_at,
            "exit_submitted_at": self.exit_submitted_at,
            "exit_arrival_price": self.exit_arrival_price,
            "exit_quote_bid": self.exit_quote_bid,
            "exit_quote_ask": self.exit_quote_ask,
            "exit_order_type": self.exit_order_type,
            "exit_market_fallback": self.exit_market_fallback,
            "exit_rejected_attempts": self.exit_rejected_attempts,
            "exit_attempt_count": self.exit_attempt_count,
            "last_exit_attempt_at": self.last_exit_attempt_at,
            "last_exit_error": self.last_exit_error,
            "exit_pending": self.exit_pending,
            "next_exit_attempt_at": self.next_exit_attempt_at,
            "closed_at": self.closed_at,
            "position_flat_confirmed": self.position_flat_confirmed,
            "flat_nonterminal_since_utc": self.flat_nonterminal_since_utc,
            "close_source": self.close_source,
            "exit_price": self.exit_price,
            "escalated_at": self.escalated_at,
            "atr_warning_logged": self._atr_warning_logged,
            "ledger_realized_pnl": self.ledger_realized_pnl,
            "ledger_pending_entry_price": self._ledger_pending_entry_price,
            "ledger_pending_exit_order_id": self._ledger_pending_exit_order_id,
            "ledger_pending_exit_quantity": self._ledger_pending_exit_quantity,
            "ledger_pending_exit_price": self._ledger_pending_exit_price,
            "ledger_pending_exit_target": self._ledger_pending_exit_target,
            "ledger_release_hook_fired": self._ledger_release_hook_fired,
            "market_escalation_fired": self._market_escalation_fired,
            "last_exit_summary_at": self.last_exit_summary_at,
            "filled_exit_sync_started_at": self._filled_exit_sync_started_at,
            "filled_exit_sync_order_id": self._filled_exit_sync_order_id,
            "last_exit_reconcile_at": self._last_exit_reconcile_at,
            "last_processed_tick_id": self.last_processed_tick_id,
            "last_trail_price": self.last_trail_price,
            "trail_revision": self.trail_revision,
        }


@dataclass
class ExitExecutionResult:
    """Result envelope for bracket exit execution attempts."""

    submitted: bool
    confirmed: bool
    order_id: str | None
    filled_qty: int
    reason: str
    status: str | None = None


@dataclass
class SubmitExitOrderResult:
    """Structured result returned by submit_exit_order."""

    accepted: bool
    order_id: str | None
    status: str
    error_type: str | None = None
    error_message: str | None = None
    retryable: bool = False
    broker_payload: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "order_id": self.order_id,
            "status": self.status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "retryable": self.retryable,
            "broker_payload": dict(self.broker_payload),
        }


# Mock Journal for Adaptive Controller (In-Memory)
class MockJournal:
    def set(self, key, value):
        pass

    def get(self, key):
        return None


class BracketManager:
    """
    The 'Sniper' Engine.
    Monitors LTP/ATR internally and fires immediate MARKET exits when levels are hit.
    Supports TP1/TP2 scaling, ATR-based Trailing, and Broker Sync.
    """

    def __init__(
        self,
        order_manager: Any,
        indicator_engine: Any = None,
        market_data: Any = None,
        trade_journal: "TradeJournal | None" = None,
    ):
        """Initialize the canonical bracket runtime and recover durable state first."""
        self.order_manager = order_manager
        self._trade_journal = trade_journal
        self._brackets: Dict[str, BracketState] = {}
        self._order_to_entry: Dict[str, str] = {}
        self._symbol_map: Dict[str, List[str]] = {}
        self._indicator_engine = indicator_engine
        self._market_data = market_data
        self._atr_provider = None
        if SafeATRProvider and indicator_engine:
            self._atr_provider = SafeATRProvider(indicator_engine, max_cache_age=60.0)
        self._recent_ticks: Dict[str, deque] = {}
        # symbol -> (bid, ask, event time in LIVE; receipt time in replay).
        # Stop breach must be judged on the
        # side the position is actually liquidated into, not on LTP.
        self._exit_quotes: Dict[str, tuple[float, float, float]] = {}
        self._exit_quote_max_age = max(
            0.0, parse_float_env(os.getenv("EXIT_QUOTE_MAX_AGE_SEC"), 3.0)
        )
        self._max_tick_history = 20
        self._orphan_retry_count: Dict[str, int] = {}
        self._orphan_retry_last_attempt: Dict[str, float] = {}
        self._exit_executor: Callable[[str, int], Any] | None = None
        self._on_exit_complete_hook: Callable[..., None] | None = None
        self._on_position_open_priority_hook: Callable[[str], None] | None = None
        self._on_position_closed_priority_hook: Callable[[str], None] | None = None
        self._active_bracket_symbols_hook: Callable[[Iterable[str]], None] | None = None
        self._current_atr: Dict[str, float] = {}
        self._last_price_cache: Dict[str, float] = {}
        self._exit_cooldowns: Dict[str, float] = {}
        self._notifier: Callable[[str, Mapping[str, object] | None], None] | None = None
        self._trail_notify_at: Dict[str, float] = {}
        self._trail_notify_sl: Dict[str, float] = {}
        self._tick_error_logged: Dict[str, bool] = {}
        self._throttle_log_at: Dict[str, float] = {}
        # Broker orderbook follow-up for partially filled active entries.
        self._partial_entry_probe_next_at: Dict[str, float] = {}
        self._partial_entry_terminal_orders: set[str] = set()
        self._lock = _RLOCK_CLASS()
        self._reconcile_lock = threading.Lock()
        self._exit_dispatch_scheduled: set[str] = set()
        self._exit_dispatch_queue: Queue[
            tuple[BracketState, Mapping[str, Any]] | None
        ] = Queue()
        self._exit_dispatch_thread = threading.Thread(
            target=self._exit_dispatch_loop,
            name="bracket-exit",
            daemon=True,
        )
        self._exit_dispatch_thread.start()
        self._running = True
        self._persistence_degraded_reason: str | None = None
        self._recovery_degraded_reason: str | None = None
        self._last_persist_success_at: float | None = None
        self._state_storage_path: str | None = None
        self._state_storage_durable = False

        self._auto_reduce_sl = True
        self._pending_entry_reconcile_after_sec = max(
            1.0,
            parse_float_env(
                os.getenv("BRACKET_PENDING_ENTRY_RECONCILE_AFTER_SEC"), 5.0
            ),
        )
        self._pending_entry_stale_after_sec = max(
            120.0,
            parse_float_env(
                os.getenv("BRACKET_PENDING_ENTRY_STALE_AFTER_SEC"), 120.0
            ),
        )
        self._stale_cleanup_age = 86400
        self._trail_tier1_pct = parse_float_env(os.getenv("TRAIL_TIER1_PCT"), 1.0)
        self._trail_tier2_pct = parse_float_env(os.getenv("TRAIL_TIER2_PCT"), 2.0)
        self._trail_tier3_pct = parse_float_env(os.getenv("TRAIL_TIER3_PCT"), 4.0)
        self._trail_tier4_pct = parse_float_env(os.getenv("TRAIL_TIER4_PCT"), 6.0)
        # Canonical tier metric is the R-multiple of open profit. The premium-%
        # thresholds above are only the degraded fallback used when the initial
        # risk distance is unknown: a fixed 2% of premium is 0.2R on a wide stop
        # and 1.2R on a tight one, so identical protection was applied to very
        # different risk. Tiers are therefore keyed to R.
        self._time_stop_seconds = max(
            0.0, parse_float_env(os.getenv("LIFECYCLE_TIME_STOP_MIN"), 12.0) * 60.0
        )
        self._time_stop_min_progress_r = max(
            0.0, parse_float_env(os.getenv("TIME_STOP_MIN_PROGRESS_R"), 0.5)
        )
        self._trail_tier2_r = parse_float_env(os.getenv("TRAIL_TIER2_R"), 1.0)
        self._trail_tier3_r = parse_float_env(os.getenv("TRAIL_TIER3_R"), 2.0)
        self._trail_tier4_r = parse_float_env(os.getenv("TRAIL_TIER4_R"), 3.0)
        self._exit_retry_enabled = os.getenv(
            "EXIT_RETRY_ENABLE", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._exit_max_retry_attempts = max(
            1, parse_int_env(os.getenv("EXIT_MAX_RETRY_ATTEMPTS"), 4)
        )
        self._exit_retry_backoffs = self._parse_exit_backoffs(
            os.getenv("EXIT_RETRY_BACKOFF_SECONDS", "1,2,5")
        )
        self._exit_fatal_error_patterns = tuple(
            value.strip().lower()
            for value in os.getenv("EXIT_RETRY_FATAL_ERROR_PATTERNS", "").split(",")
            if value.strip()
        )
        self._exit_reconcile_interval_seconds = max(
            0.25,
            parse_float_env(os.getenv("EXIT_POSITION_RECONCILE_INTERVAL_SECONDS"), 1.0),
        )
        self._exit_flat_confirmation_required = os.getenv(
            "EXIT_FLAT_CONFIRMATION_REQUIRED", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._exit_unresolved_escalation_seconds = max(
            1.0, parse_float_env(os.getenv("EXIT_UNRESOLVED_ESCALATION_SECONDS"), 15.0)
        )
        self._exit_continue_retry_after_escalation = os.getenv(
            "EXIT_CONTINUE_RETRY_AFTER_ESCALATION", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._exit_force_market_on_escalation = os.getenv(
            "EXIT_FORCE_MARKET_ON_ESCALATION", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._exit_protective_order_mode = (
            str(os.getenv("EXIT_PROTECTIVE_ORDER_MODE", "MARKET") or "MARKET")
            .strip()
            .upper()
        )
        self._exit_marketable_limit_slippage_ticks = max(
            0, parse_int_env(os.getenv("EXIT_MARKETABLE_LIMIT_SLIPPAGE_TICKS"), 5)
        )
        self._exit_marketable_limit_max_slippage_pct = max(
            0.0,
            parse_float_env(os.getenv("EXIT_MARKETABLE_LIMIT_MAX_SLIPPAGE_PCT"), 2.0),
        )
        self._exit_fallback_to_market_on_quote_missing = _env_bool(
            "EXIT_FALLBACK_TO_MARKET_ON_QUOTE_MISSING", True
        )
        self._exchange_protective_stop_enabled = _env_bool(
            "EXCHANGE_PROTECTIVE_STOP_ENABLED", True
        )
        self._exchange_protective_stop_limit_buffer_pct = (
            configured_stop_limit_buffer_pct()
        )
        self._exchange_protective_stop_grace_seconds = max(
            0.25,
            parse_float_env(
                os.getenv("EXCHANGE_PROTECTIVE_STOP_GRACE_SECONDS"),
                1.0,
            ),
        )
        self._exchange_protective_stop_min_ratchet_points = max(
            0.05,
            parse_float_env(
                os.getenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_POINTS"),
                0.50,
            ),
        )
        self._exchange_protective_stop_min_ratchet_pct = max(
            0.0,
            parse_float_env(
                os.getenv("EXCHANGE_PROTECTIVE_STOP_MIN_RATCHET_PCT"),
                0.25,
            ),
        )
        self._exchange_protective_stop_max_modifications = min(
            20,
            max(
                1,
                parse_int_env(
                    os.getenv("EXCHANGE_PROTECTIVE_STOP_MAX_MODIFICATIONS"),
                    20,
                ),
            ),
        )

        if _env_bool("BRACKET_AUTO_RESTORE", True):
            try:
                self.load_state()
            except Exception as exc:  # noqa: BLE001
                self._mark_persistence_degraded("startup_restore_failed", exc)

        # Serialize broker-side SL modifications: multiple trailing owners can
        # otherwise acknowledge out of order and weaken the resting exchange stop.
        self._exchange_stop_modify_mutex = threading.RLock()
        # Broker status probes belong on the watchdog, not the market-data
        # callback. Throttle unsettled modifications by exchange order ID.
        self._exchange_stop_verify_next_at: Dict[str, float] = {}
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_exit_loop,
            name="bracket-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    @staticmethod
    def _parse_exit_backoffs(raw: str | None) -> list[float]:
        values: list[float] = []
        for chunk in str(raw or "").split(","):
            try:
                value = float(chunk.strip())
            except ValueError:
                continue
            if value >= 0:
                values.append(value)
        return values or [1.0, 2.0, 5.0]

    def _exchange_stop_protection_degraded(self, bracket: BracketState) -> bool:
        """Block new live exposure only when protective broker truth is uncertain."""
        reason = str(bracket.exchange_stop_degraded_reason or "")
        requires_reconciliation = reason.startswith(
            (
                "placement_",
                "broker_stop_",
                "restore_",
                "quantity_unknown",
                "invalid_stop_limit_prices",
                "modify_failed",
                "modify_unavailable",
                "cancel_unconfirmed",
                "cancel_unavailable",
                "cancel_preflight_unverified",
            )
        )
        return bool(
            requires_reconciliation
            and self._exchange_protective_stop_enabled
            and self._is_live_execution()
            and bracket.active
            and bracket.entry_confirmed
            and bracket.remaining_quantity > 0
        )

    def has_unresolved_exit(self) -> bool:
        """Return whether persistence, recovery, or an exit lifecycle blocks entries."""
        if self._persistence_degraded_reason or self._recovery_degraded_reason:
            return True
        unresolved = {
            BracketExitLifecycle.EXIT_TRIGGERED.value,
            BracketExitLifecycle.EXIT_ORDER_PENDING.value,
            BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value,
            BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value,
            BracketExitLifecycle.EXIT_FAILED_ESCALATED.value,
        }
        with self._lock:
            return any(
                bracket.remaining_quantity > 0
                and (
                    bracket.exit_pending
                    or bracket.exit_state in unresolved
                    or self._exchange_stop_protection_degraded(bracket)
                )
                for bracket in self._brackets.values()
            )

    def get_first_unresolved_exit_bracket_id(self) -> str | None:
        """Return the first recovery blocker or unresolved bracket identifier."""
        if self._persistence_degraded_reason:
            return f"persistence:{self._persistence_degraded_reason}"
        if self._recovery_degraded_reason:
            return f"recovery:{self._recovery_degraded_reason}"
        with self._lock:
            for bracket in self._brackets.values():
                if bracket.remaining_quantity <= 0:
                    continue
                if self._exchange_stop_protection_degraded(bracket):
                    return bracket.bracket_id
                if bracket.exit_pending or bracket.exit_state.startswith("EXIT_"):
                    if bracket.exit_state not in {
                        BracketExitLifecycle.EXIT_FILLED.value,
                        BracketExitLifecycle.EXIT_RECONCILED_FLAT.value,
                        BracketExitLifecycle.CLOSED.value,
                    }:
                        return bracket.bracket_id
        return None

    def managed_symbols(self) -> tuple[str, ...]:
        """Return normalized symbols currently indexed by BracketManager."""
        with self._lock:
            return tuple(self._symbol_map.keys())

    def attach_exit_executor(self, executor: Callable[[str, int], Any] | None) -> None:
        """Attach an external market-exit executor. Args: executor; Returns: None; Raises: None."""
        self._exit_executor = executor

    def attach_on_exit_complete(self, hook: Callable[..., None] | None) -> None:
        """Attach callback fired with symbol when bracket fully closes. Lets runner clear orchestrator direction lock."""
        self._on_exit_complete_hook = hook

    def attach_trade_provenance(
        self, order_id: str, provenance: Mapping[str, Any]
    ) -> bool:
        """Persist strategy/setup identity on the bracket owned by *order_id*."""
        with self._lock:
            bracket = self._brackets.get(str(order_id))
            if bracket is None:
                return False
            bracket.trade_provenance.update(dict(provenance or {}))
            bracket.updated_at = time.time()
        self.save_state()
        return True

    def get_completed_trade_outcome(self, symbol: str) -> dict[str, Any] | None:
        """Return the latest completed outcome for *symbol*, when available."""
        normalized = normalize_symbol(symbol)
        with self._lock:
            matches = [
                bracket
                for bracket in self._brackets.values()
                if bracket.symbol == normalized
                and isinstance(
                    getattr(bracket, "_completed_trade_outcome", None), Mapping
                )
            ]
            if not matches:
                return None
            latest = max(
                matches,
                key=lambda bracket: float(
                    getattr(bracket, "closed_at", 0.0) or 0.0
                ),
            )
            return dict(getattr(latest, "_completed_trade_outcome"))

    def attach_open_position_priority_hooks(
        self,
        on_position_open: Callable[[str], None] | None = None,
        on_position_closed: Callable[[str], None] | None = None,
    ) -> None:
        """Attach MDM open-position priority hooks for immediate tick prioritization."""
        self._on_position_open_priority_hook = on_position_open
        self._on_position_closed_priority_hook = on_position_closed

    def attach_active_bracket_symbols_hook(
        self, hook: Callable[[Iterable[str]], None] | None = None
    ) -> None:
        """Attach MDM active-bracket symbol sync hook."""
        self._active_bracket_symbols_hook = hook
        self._sync_active_bracket_symbols_to_mdm()

    def _sync_active_bracket_symbols_to_mdm(self) -> None:
        """Publish current bracket-owned symbols to MDM without adding a registry."""
        hook = self._active_bracket_symbols_hook
        if hook is None and self._market_data is not None:
            hook = getattr(self._market_data, "set_active_bracket_symbols", None)
        if not callable(hook):
            return
        with self._lock:
            symbols = [
                bracket.symbol
                for bracket in self._brackets.values()
                if getattr(bracket, "remaining_quantity", 0) > 0
            ]
        try:
            hook(symbols)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("active bracket symbol sync failed: %s", exc)

    def _notify_open_position_priority(self, action: str, symbol: str) -> None:
        hook = (
            self._on_position_open_priority_hook
            if action == "open"
            else self._on_position_closed_priority_hook
        )
        if hook is None:
            return
        try:
            hook(symbol)
            if action == "open":
                LOGGER.info(
                    "OPEN_POSITION_PRIORITY_REGISTERED symbol=%s",
                    symbol,
                    extra={
                        "event": "OPEN_POSITION_PRIORITY_REGISTERED",
                        "symbol": symbol,
                    },
                )
            else:
                LOGGER.info(
                    "OPEN_POSITION_PRIORITY_REMOVED symbol=%s",
                    symbol,
                    extra={"event": "OPEN_POSITION_PRIORITY_REMOVED", "symbol": symbol},
                )
        except Exception as exc:  # noqa: BLE001 - hook must not break bracket lifecycle
            LOGGER.exception(
                "OPEN_POSITION_PRIORITY_HOOK_FAILED action=%s symbol=%s error=%s",
                action,
                symbol,
                exc,
                extra={
                    "event": "OPEN_POSITION_PRIORITY_HOOK_FAILED",
                    "action": action,
                    "symbol": symbol,
                    "error": str(exc),
                },
            )

    def _watchdog_exit_loop(self) -> None:
        """Backstop hard SL and absolute Range VWAP deadlines with valid quotes."""
        while self._running:
            try:
                pending: list[tuple[BracketState, dict[str, Any]]] = []
                reconcile_candidates: list[BracketState] = []
                stop_verify_candidates: list[BracketState] = []
                with self._lock:
                    for bracket in self._brackets.values():
                        if bracket.exit_state == BracketExitLifecycle.CLOSED.value:
                            continue
                        reconcile_candidates.append(bracket)
                        stop_id = str(bracket.exchange_stop_order_id or "")
                        if (
                            stop_id
                            and bracket.active
                            and bracket.entry_confirmed
                            and bracket.remaining_quantity > 0
                            and not bracket.exit_pending
                            and not bracket.exit_executed
                            and bracket.exchange_stop_degraded_reason
                        ):
                            due = self._exchange_stop_verify_next_at.get(stop_id, 0.0)
                            if time.monotonic() >= due:
                                self._exchange_stop_verify_next_at[stop_id] = (
                                    time.monotonic() + 2.0
                                )
                                stop_verify_candidates.append(bracket)
                        ltp = float(bracket.last_ltp or 0.0)
                        if bracket.exit_pending and bracket.remaining_quantity > 0:
                            pending.append(
                                (
                                    bracket,
                                    {
                                        "type": "RECONCILE",
                                        "price": ltp,
                                        "qty": bracket.remaining_quantity,
                                        "reason": bracket.exit_reason or "EXIT_PENDING",
                                    },
                                )
                            )
                            continue
                        if (
                            not bracket.active
                            or not bracket.entry_confirmed
                            or bracket.entry_status
                            not in {"ACTIVE", BracketExitLifecycle.OPEN_ACTIVE.value}
                            or bracket.exit_executed
                            or bracket.exit_in_progress
                            or bracket.remaining_quantity <= 0
                            or bracket.sl_trigger_price <= 0
                            or ltp <= 0
                        ):
                            self._log_throttled(
                                "debug",
                                f"watchdog_skip_{bracket.entry_order_id}",
                                60.0,
                                "BRACKET_WATCHDOG_SKIP symbol=%s reason=pending_or_inactive",
                                bracket.symbol,
                            )
                            continue
                        if bracket.side not in {"BUY", "SELL"}:
                            continue
                        if self._sl_crossed(bracket, ltp):
                            exec_px, exec_src = self._executable_exit_price(
                                bracket, ltp
                            )
                            action = {
                                "type": "SL",
                                "price": ltp,
                                "qty": bracket.remaining_quantity,
                                "trigger_price": exec_px,
                                "trigger_price_source": exec_src,
                                "reason": (
                                    f"WATCHDOG_HARD_SL trigger={exec_px:.2f} "
                                    f"src={exec_src}"
                                ),
                            }
                            if exec_src in {"bid", "ask"}:
                                # Cached quote receipt time, not an exchange tick timestamp.
                                quote = self._exit_quotes.get(bracket.symbol)
                                if quote is not None:
                                    action["bid"] = quote[0]
                                    action["ask"] = quote[1]
                                    action["quote_received_at"] = quote[2]
                                    action["quote_age_ms"] = round(
                                        max(0.0, time.time() - quote[2]) * 1000, 1
                                    )
                            pending.append((bracket, action))
                        elif (
                            bracket.side == "BUY"
                            and (bracket.trade_provenance or {}).get("setup_name")
                            == "session_vwap_reentry_live"
                        ):
                            # The absolute Range deadline is independent of
                            # incoming option ticks, unlike progress-based
                            # time stops that need a current market observation.
                            action = self._time_stop_action(bracket, ltp)
                            if action is None or not str(
                                action.get("reason", "")
                            ).startswith("RANGE_VWAP_MAX_HOLD"):
                                continue
                            quote = self._exit_quotes.get(bracket.symbol)
                            now = time.time()
                            if quote is None or not (
                                all(math.isfinite(v) for v in quote)
                                and 0.0 < quote[0] <= quote[1]
                                and 0.0 <= now - quote[2] <= self._exit_quote_max_age
                            ):
                                # Do not manufacture a priced exit from a
                                # stale LTP. The existing protected-symbol
                                # recovery watchdog requests fresh data.
                                self._log_throttled(
                                    "warning",
                                    f"range_deadline_quote_{bracket.entry_order_id}",
                                    5.0,
                                    "RANGE_VWAP_DEADLINE_WAITING_FRESH_QUOTE symbol=%s",
                                    bracket.symbol,
                                )
                                continue
                            action.update(
                                price=quote[0],
                                bid=quote[0],
                                ask=quote[1],
                                quote_received_at=quote[2],
                                quote_age_ms=round((now - quote[2]) * 1000, 1),
                                trigger_price_source="bid",
                            )
                            pending.append((bracket, action))
                for bracket in reconcile_candidates:
                    self._reconcile_pending_entry(bracket)
                for bracket in stop_verify_candidates:
                    # The order may have become TRIGGER PENDING after the
                    # immediate post-modify read returned MODIFY PENDING.
                    # Reconcile through the one broker-stop mutex so ratchets
                    # and status proofs cannot cross in flight.
                    with self._exchange_stop_modify_mutex:
                        self._confirm_exchange_protective_stop(bracket)
                if pending:
                    self._log_throttled(
                        "critical",
                        "watchdog_exit_trigger",
                        3.0,
                        "WATCHDOG EXIT TRIGGER count=%s",
                        len(pending),
                    )
                    self._fire_exits_batch(pending)
                time.sleep(0.25)
            except Exception as e:
                LOGGER.error("Failure in _watchdog_exit_loop: %s", e)
                time.sleep(0.25)

    def _broker_entry_order_status(
        self, order_id: str
    ) -> tuple[Mapping[str, Any], bool]:
        """Return entry-order status and whether broker lookup was authoritative."""
        broker = getattr(self.order_manager, "_broker", None)
        if broker is None:
            return {}, False
        for attr in ("get_order_status", "order_status"):
            fn = getattr(broker, attr, None)
            if callable(fn):
                try:
                    status = fn(order_id)
                except Exception:
                    continue
                if isinstance(status, Mapping) and str(
                    status.get("status") or ""
                ).strip():
                    return status, True
        get_orders = getattr(broker, "get_orders", None)
        if not callable(get_orders):
            get_orders = getattr(broker, "orders", None)
        if callable(get_orders):
            try:
                orders = get_orders() or []
            except Exception:
                return {}, False
            for order in orders:
                if not isinstance(order, Mapping):
                    continue
                if str(order.get("order_id") or "") != str(order_id):
                    continue
                return order, True
            return {}, True
        return {}, False

    def _broker_order_filled(self, order_id: str) -> tuple[bool, float | None]:
        status, _known = self._broker_entry_order_status(order_id)
        status_text = str(status.get("status") or "").upper()
        if status_text not in _FILLED_STATUSES:
            return False, None
        avg_price = (
            status.get("average_price")
            or status.get("avg_price")
            or status.get("price")
        )
        try:
            return True, float(avg_price) if avg_price else None
        except (TypeError, ValueError):
            return True, None

    def _reconcile_pending_entry(self, bracket: BracketState) -> None:
        """Protect broker partial fills, including cancelled remainders.

        An active partial bracket continues polling the broker orderbook at
        most once per two seconds until the entry is complete or terminal.
        Repeated cumulative snapshots must not reactivate an unchanged fill.
        """
        if bracket.monitoring_only:
            return
        order_id = str(bracket.entry_order_id)
        requested = int(bracket.requested_entry_quantity or bracket.quantity or 0)
        active_partial = (
            bracket.entry_confirmed
            and bracket.active
            and int(bracket.quantity or 0) < requested
            and bracket.remaining_quantity > 0
            and order_id not in self._partial_entry_terminal_orders
        )
        if bracket.entry_confirmed and not active_partial:
            return
        age = time.time() - float(bracket.created_at or 0.0)
        if age < self._pending_entry_reconcile_after_sec:
            return
        if active_partial:
            now = time.monotonic()
            if now < self._partial_entry_probe_next_at.get(order_id, 0.0):
                return
            self._partial_entry_probe_next_at[order_id] = now + 2.0

        status, status_known = self._broker_entry_order_status(order_id)
        status_text = str(status.get("status") or "").strip().upper()
        if status_known and status_text in _ENTRY_WITH_FILL_EVIDENCE_STATUSES:
            filled_qty = self._extract_status_filled_quantity(status)
            fill_price = self._extract_status_fill_price(status)
            if filled_qty > requested > 0:
                self._recovery_degraded_reason = "entry_fill_exceeds_request"
                LOGGER.critical(
                    "ENTRY_FILL_EXCEEDS_REQUEST entry_order_id=%s symbol=%s "
                    "requested=%s broker_filled=%s",
                    order_id,
                    bracket.symbol,
                    requested,
                    filled_qty,
                )
                return
            if (
                filled_qty > 0
                and fill_price is not None
                and math.isfinite(float(fill_price))
                and fill_price > 0
            ):
                if (
                    not bracket.entry_confirmed
                    or filled_qty > int(bracket.quantity or 0)
                    or abs(fill_price - float(bracket.entry_price)) > 1e-8
                ):
                    self.confirm_entry_fill(order_id, fill_price, filled_qty)
                    LOGGER.info(
                        "BROKER_PARTIAL_ENTRY_RECONCILED entry_order_id=%s "
                        "symbol=%s status=%s broker_filled=%s avg_price=%.2f",
                        order_id,
                        bracket.symbol,
                        status_text,
                        filled_qty,
                        fill_price,
                    )
                if status_text in _CANCELLED_STATUSES:
                    self._partial_entry_terminal_orders.add(order_id)
                return
            if status_text in _FILLED_STATUSES:
                LOGGER.warning(
                    "PENDING_ENTRY_FILL_EVIDENCE_INCOMPLETE entry_order_id=%s "
                    "symbol=%s status=%s filled_qty=%s fill_price=%s",
                    order_id,
                    bracket.symbol,
                    status_text,
                    filled_qty,
                    fill_price,
                )
                return

        if bracket.entry_confirmed:
            if status_text in _CANCELLED_STATUSES:
                self._partial_entry_terminal_orders.add(order_id)
            return
        terminal_unfilled = status_text in _CANCELLED_STATUSES
        authoritatively_absent = (
            status_known
            and not status_text
            and age >= self._pending_entry_stale_after_sec
        )
        if not (terminal_unfilled or authoritatively_absent):
            return
        if not self._position_flat_for_symbol(
            bracket.symbol,
            product=bracket.product if self._is_live_execution() else None,
        ):
            return
        LOGGER.warning(
            "PENDING_ENTRY_RECONCILED_FLAT entry_order_id=%s symbol=%s "
            "order_status=%s age_s=%.1f",
            order_id,
            bracket.symbol,
            status_text or "ABSENT",
            age,
            extra={
                "event": "PENDING_ENTRY_RECONCILED_FLAT",
                "entry_order_id": order_id,
                "symbol": bracket.symbol,
                "order_status": status_text or "ABSENT",
                "age_seconds": age,
            },
        )
        self.unregister_bracket(order_id)

    def _log_throttled(
        self,
        level: str,
        key: str,
        interval_sec: float,
        message: str,
        *args: object,
    ) -> None:
        """Emit a throttled log event. Args: level,key,interval_sec,message,args; Returns: none; Raises: none."""
        level_value = getattr(logging, str(level).upper(), logging.INFO)
        event = key.split(":", 1)[0].upper() if key else "BRACKET_MANAGER_THROTTLED_LOG"
        if log_throttled_live(
            LOGGER, level_value, event, key, interval_sec, message, *args
        ):
            self._throttle_log_at[key] = time.monotonic()

    def shutdown(self) -> None:
        """Stop watchdog processing. Args: none; Returns: none; Raises: none."""
        self._running = False
        self._exit_dispatch_queue.put(None)

    # --------------------------------------------------------------------------
    # 1. CORE API (Backward Compatible & Enhanced)
    # --------------------------------------------------------------------------

    def set_notifier(
        self, notifier: Callable[[str, Mapping[str, object] | None], None] | None
    ) -> None:
        """Attach notifier callback for bracket lifecycle updates.

        Args:
            notifier: Callback accepting (event, payload) or ``None`` to clear.

        Returns:
            None.

        Raises:
            None.
        """
        LOGGER.debug(
            "Entered set_notifier",
            extra={"event": "bracket_manager_set_notifier_enter"},
        )
        try:
            self._notifier = notifier
            if notifier is None:
                LOGGER.info(
                    "Bracket notifier cleared",
                    extra={"event": "bracket_manager_notifier_cleared"},
                )
            else:
                LOGGER.info(
                    "Bracket notifier attached",
                    extra={"event": "bracket_manager_notifier_attached"},
                )
        except Exception as exc:
            LOGGER.error(
                "Failure in set_notifier: %s",
                exc,
                extra={"event": "bracket_manager_notifier_failed"},
                exc_info=exc,
            )

    def _notify_event(
        self, event: str, payload: Mapping[str, object] | None = None
    ) -> None:
        """Emit a bracket lifecycle notification when configured.

        Args:
            event: Event name describing the lifecycle action.
            payload: Optional metadata payload for the notifier.

        Returns:
            None.

        Raises:
            None.
        """
        LOGGER.debug(
            "Entered _notify_event",
            extra={"event": "bracket_manager_notify_enter", "notify_event": event},
        )
        if self._notifier is None:
            return
        try:
            self._notifier(event, payload)
        except Exception as exc:
            LOGGER.error(
                "Failure in _notify_event: %s",
                exc,
                extra={"event": "bracket_manager_notify_failed", "notify_event": event},
                exc_info=exc,
            )

    def _should_notify_trail(self, entry_id: str, new_sl: float, old_sl: float) -> bool:
        """Decide if a trailing update should be notified.

        Args:
            entry_id: Bracket entry identifier for tracking cooldowns.
            new_sl: Proposed updated stop-loss level.
            old_sl: Previous stop-loss level before the update.

        Returns:
            ``True`` when a notification should be emitted.

        Raises:
            None.
        """
        try:
            now = time.time()
            last_ts = self._trail_notify_at.get(entry_id, 0.0)
            last_sl = self._trail_notify_sl.get(entry_id, old_sl)
            price_delta = abs(new_sl - last_sl)
            pct_delta = (price_delta / last_sl * 100.0) if last_sl > 0 else 100.0
            min_seconds = parse_float_env(os.getenv("TRAIL_NOTIFY_COOLDOWN_SEC"), 60)
            min_pct = parse_float_env(os.getenv("TRAIL_NOTIFY_MIN_PCT"), 0.5)
            if (now - last_ts) >= min_seconds or pct_delta >= min_pct:
                self._trail_notify_at[entry_id] = now
                self._trail_notify_sl[entry_id] = new_sl
                return True
            return False
        except Exception as exc:
            LOGGER.error(
                "Failure in _should_notify_trail: %s",
                exc,
                extra={
                    "event": "bracket_manager_trail_notify_failed",
                    "entry_id": entry_id,
                },
                exc_info=exc,
            )
            return False

    def place_bracket_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        stop_loss: float,
        take_profit: float,
        tag: str = "auto_bracket",
        entry_order_id: str | None = None,
        # --- NEW OPTIONAL ARGUMENTS ---
        tp1_price: float | None = None,
        tp1_qty: int | None = None,
        trailing_atr_mult: float | None = None,
    ) -> str:
        """
        Legacy Bridge: Allows old code to call this method.
        Internally converts request to a Virtual Bracket.
        """
        if not entry_order_id:
            # Generate a synthetic ID if caller didn't provide one
            entry_order_id = f"virt_{int(time.time())}_{symbol}"

        self.register_virtual_bracket(
            order_id=entry_order_id,
            symbol=symbol,
            side=_normalize_bracket_side(side),
            qty=quantity,
            price=price,
            sl=stop_loss,
            tp=take_profit,
            tag=tag,
            tp1_price=tp1_price,
            tp1_qty=tp1_qty,
            trailing_atr_mult=trailing_atr_mult,
            activate_immediately=False,  # 🔒 Safety: Wait for fill or tick
        )

        LOGGER.info(f"🛡️ Bracket Registered: {entry_order_id} for {symbol}")
        return entry_order_id  # 🟢 FIX 2: Return the ID

    def register_virtual_bracket(
        self,
        order_id: str,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        sl: float,
        tp: float,
        tag: str = "virtual",
        # --- NEW OPTIONAL ARGUMENTS ---
        tp1_price: float | None = None,
        tp1_qty: int | None = None,
        trailing_atr_mult: float | None = None,
        activate_immediately: bool = False,
        intent: str | None = None,
        product: str = "MIS",
        resolved_lot_size: int | None = None,
        trade_provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a position for virtual bracket monitoring.

        Args:
            order_id: Entry order identifier for the bracket.
            symbol: Trading symbol for the bracket.
            side: Trade direction ("BUY" or "SELL").
            qty: Position size to monitor.
            price: Entry price used for bracket tracking.
            sl: Stop-loss trigger price.
            tp: Take-profit trigger price.
            tag: Optional strategy tag for auditing.
            tp1_price: Optional first profit target price.
            tp1_qty: Optional first profit target quantity.
            trailing_atr_mult: Optional ATR-based trailing multiplier.
            activate_immediately: Whether the bracket is active on registration.
            product: Broker product inherited from the entry order.
            resolved_lot_size: Authoritative instrument lot size for TP allocation.

        Returns:
            None.

        Raises:
            None.
        """
        symbol = normalize_symbol(symbol)
        with self._lock:
            owner = _existing_owner(self, symbol, str(order_id))
        if owner is not None:
            # The orphan guardian retries every few seconds while the real
            # bracket already owns the symbol. Keep blocking duplicate owners,
            # but aggregate repeat diagnostics for the same confirmed owner.
            owner_id = str(getattr(owner, "entry_order_id", "") or "")
            log_throttled_live(
                LOGGER,
                logging.WARNING,
                "BRACKET_OWNERSHIP_CONFLICT_SKIPPED",
                f"bracket_owner:{symbol}:{owner_id}",
                60.0,
                "BRACKET_OWNERSHIP_CONFLICT_SKIPPED symbol=%s existing=%s attempted=%s",
                symbol,
                owner_id,
                order_id,
                extra={
                    "symbol": symbol,
                    "existing_entry_order_id": owner_id,
                    "attempted_order_id": str(order_id),
                },
            )
            return
        normalized_intent = str(intent or "").strip().upper()
        if normalized_intent in {"EXIT", "REDUCE"}:
            LOGGER.error(
                "BRACKET_ENTRY_REJECTED_FOR_EXIT_ORDER order_id=%s symbol=%s intent=%s",
                order_id,
                symbol,
                normalized_intent,
                extra={
                    "event": "BRACKET_ENTRY_REJECTED_FOR_EXIT_ORDER",
                    "order_id": order_id,
                    "symbol": symbol,
                    "intent": normalized_intent,
                },
            )
            return
        side = _normalize_bracket_side(side)
        if symbol in self.active_brackets:
            LOGGER.info(
                "Condition met: bracket_symbol_already_active",
                extra={"event": "bracket_symbol_already_active", "symbol": symbol},
            )
            return
        with self._lock:
            # 1. Deduplication: Update existing if found
            if order_id in self._brackets:
                LOGGER.warning(f"Bracket {order_id} exists. Updating triggers.")
                existing = self._brackets[order_id]
                # Only update non-zero values to avoid overwriting with bad data
                if sl > 0:
                    existing.sl_trigger_price = sl
                if tp > 0:
                    existing.tp_trigger_price = tp
                # Reset quantity if re-registering (e.g. scale-in)
                existing.quantity = abs(qty)
                existing.requested_entry_quantity = abs(qty)
                existing.remaining_quantity = abs(qty)
                existing.exit_state = BracketExitLifecycle.OPEN_PENDING_FILL.value
                existing.exit_pending = False
                existing.product = str(product or "MIS").strip().upper()
                existing.trade_provenance.update(dict(trade_provenance or {}))
                self.save_state()  # Persist updates
                self._sync_active_bracket_symbols_to_mdm()
                return

            # 2. Setup Trailing Config
            t_config = {}
            if trailing_atr_mult:
                t_config = {"mode": "ATR", "mult": trailing_atr_mult}
            elif self._auto_reduce_sl:
                # Default logic if enabled but no explicit ATR
                t_config = {"mode": "STANDARD"}

            # 3. Setup TP Levels (Partial Exits)
            targets = []
            lot_size = self._resolve_bracket_lot_size(resolved_lot_size)
            if (
                lot_size is not None
                and abs(qty) > lot_size
                and tp1_price
                and tp1_qty
                and tp1_qty >= lot_size
                and tp1_qty < abs(qty)
                and int(tp1_qty) % lot_size == 0
            ):
                targets.append(
                    TargetLevel(price=tp1_price, quantity=tp1_qty, name="TP1")
                )
                LOGGER.info(
                    f"🔹 Configured TP1 for {symbol}: {tp1_price} (Qty: {tp1_qty})"
                )

            # 4. ORPHAN SAFETY CHECK (CRITICAL)
            # If SL or TP are 0.0 (invalid/missing), we MUST NOT enable active exiting.
            # This prevents the bot from seeing LTP > 0 as "Target Hit".
            status_mode = "ACTIVE" if activate_immediately else "PENDING_ENTRY"
            if sl <= 0 and tp <= 0:
                LOGGER.warning(
                    f"⚠️ Bracket {symbol} has zero SL/TP (SL={sl}, TP={tp}). "
                    "Setting MONITORING_ONLY mode to prevent suicide exit."
                )
                # Force inactive so it monitors but doesn't fire
                status_mode = "MONITORING_ONLY"
                activate_immediately = False

            # 5. Create State Object
            state = BracketState(
                entry_order_id=order_id,
                symbol=symbol,
                side=side,
                quantity=abs(qty),
                requested_entry_quantity=abs(qty),
                remaining_quantity=abs(qty),
                entry_price=price,
                sl_trigger_price=sl,
                tp_trigger_price=tp,  # This is effectively Final TP
                initial_sl_trigger_price=sl,
                tp_levels=targets,
                is_virtual=True,
                active=activate_immediately,
                entry_confirmed=activate_immediately,
                entry_status="ACTIVE" if activate_immediately else "PENDING_ENTRY",
                exit_state=(
                    BracketExitLifecycle.OPEN_ACTIVE.value
                    if activate_immediately
                    else BracketExitLifecycle.OPEN_PENDING_FILL.value
                ),
                entry_fill_price=price if activate_immediately else None,
                tag=tag,
                product=product,
                trade_provenance=dict(trade_provenance or {}),
                entry_order_intent=normalized_intent or "ENTRY",
                trade_lifecycle_id=order_id,
                trailing_config=t_config,
                virtual_sl_id=f"vsl_{order_id}",
            )
            state.monitoring_only = status_mode == "MONITORING_ONLY"

            self._brackets[order_id] = state

            # 6. Populate Indices
            self._order_to_entry[order_id] = order_id
            if symbol not in self._symbol_map:
                self._symbol_map[symbol] = []
            self._symbol_map[symbol].append(order_id)
            self._log_bracket_event(
                "BRACKET_REGISTERED",
                state,
                meta={"sl": sl, "tp": tp, "activate_immediately": activate_immediately},
            )
            LOGGER.info(
                "VIRTUAL_BRACKET_REGISTERED_PENDING entry_order_id=%s symbol=%s",
                order_id,
                symbol,
            )

            trail_msg = f"| Trail={t_config.get('mode', 'None')}"
            LOGGER.info(
                f"🛡️ Bracket Registered for {symbol} (Qty: {qty}): "
                f"Entry={price} | SL={sl} | TP={tp} {trail_msg} | Mode={status_mode}"
            )
            self._notify_event(
                "BRACKET_REGISTERED",
                {
                    "symbol": symbol,
                    "side": side,
                    "qty": abs(qty),
                    "entry": round(price, 2),
                    "sl": round(sl, 2) if sl else 0.0,
                    "tp": round(tp, 2) if tp else 0.0,
                    "mode": status_mode,
                },
            )

            # 8. Record metric & Persist
            if METRICS_AVAILABLE and METRICS:
                try:
                    METRICS.brackets_created.inc()
                except Exception as exc:
                    LOGGER.error(
                        "BRACKET_METRICS_INCREMENT_FAILED order_id=%s symbol=%s error=%s",
                        order_id,
                        symbol,
                        exc,
                        extra={
                            "event": "bracket_manager_metrics_increment_error",
                            "order_id": order_id,
                            "symbol": symbol,
                            "error_type": type(exc).__name__,
                        },
                    )

            # ✅ FIX: Persist immediately so we don't lose this if we crash now
            self.save_state()
            self._sync_active_bracket_symbols_to_mdm()

    def _reconcile_entry_fill_quantity(
        self, bracket: BracketState, filled_qty: int | None
    ) -> bool:
        """Match protection to cumulative broker fills within the entry request.

        Exits must never be sized above the held position: an oversized exit is
        either rejected or fills into a naked opposite exposure. Broker fill
        updates are cumulative, so a later 30 -> 65 sequence must also grow
        protection, but never above the immutable requested entry quantity.
        """
        if filled_qty is None:
            return False
        try:
            filled = int(filled_qty)
        except (TypeError, ValueError):
            return False
        registered = int(bracket.quantity or 0)
        requested = int(bracket.requested_entry_quantity or registered or 0)
        if filled <= 0 or registered <= 0 or requested <= 0:
            return False
        confirmed = int(bracket.broker_confirmed_entry_quantity or 0)
        if filled > requested or filled < confirmed:
            return False
        if filled == registered:
            bracket.broker_confirmed_entry_quantity = max(confirmed, filled)
            return False
        already_exited = max(0, registered - int(bracket.remaining_quantity or 0))
        if filled < already_exited:
            LOGGER.critical(
                "BRACKET_QTY_RECONCILE_REJECTED order_id=%s symbol=%s requested=%s current=%s filled=%s already_exited=%s",
                bracket.entry_order_id,
                bracket.symbol,
                requested,
                registered,
                filled,
                already_exited,
            )
            return False
        bracket.quantity = filled
        bracket.broker_confirmed_entry_quantity = max(confirmed, filled)
        bracket.remaining_quantity = max(0, filled - already_exited)
        LOGGER.warning(
            "BRACKET_QTY_RECONCILED order_id=%s symbol=%s requested=%s previous=%s filled=%s remaining=%s",
            bracket.entry_order_id,
            bracket.symbol,
            requested,
            registered,
            filled,
            bracket.remaining_quantity,
            extra={
                "event": "BRACKET_QTY_RECONCILED",
                "order_id": bracket.entry_order_id,
                "symbol": bracket.symbol,
                "requested_qty": requested,
                "previous_filled_qty": registered,
                "filled_qty": filled,
                "remaining_qty": bracket.remaining_quantity,
            },
        )
        return True

    def _reconcile_active_entry_vwap(
        self, order_id: str, fill_price: float, filled_qty: int | None
    ) -> bool:
        """Reconcile a later cumulative fill without a second activation.

        The broker may update the cumulative entry VWAP after a partial fill.
        Do not reset the original fill time, executable price extrema, stop
        ratchet, or a concurrent EXIT_PENDING state. Never loosen the existing
        virtual stop when the average-price correction moves its anchor.
        """
        with self._lock:
            bracket = self._brackets.get(order_id)
            if bracket is None or not bracket.entry_confirmed:
                return False
            qty_before = int(bracket.quantity or 0)
            try:
                reported = int(filled_qty) if filled_qty is not None else 0
            except (TypeError, ValueError, OverflowError):
                reported = 0
            if 0 < reported < bracket.broker_confirmed_entry_quantity:
                return True
            self._reconcile_entry_fill_quantity(bracket, filled_qty)
            old_price = float(bracket.entry_price or 0.0)
            try:
                new_price = float(fill_price)
            except (TypeError, ValueError, OverflowError):
                new_price = 0.0
            price_changed = (
                math.isfinite(new_price)
                and new_price > 0
                and abs(new_price - old_price) > 1e-9
            )
            if price_changed:
                old_stop = float(bracket.sl_trigger_price or 0.0)
                old_initial_stop = float(
                    bracket.initial_sl_trigger_price or old_stop
                )
                mode = str(
                    (bracket.trade_provenance or {}).get("bracket_anchor_mode")
                    or "distance"
                ).lower()
                delta = new_price - old_price
                if mode == "distance":
                    if old_initial_stop > 0:
                        bracket.initial_sl_trigger_price = _round_to_tick(
                            old_initial_stop + delta
                        )
                    if old_stop > 0:
                        proposed_stop = _round_to_tick(old_stop + delta)
                        bracket.sl_trigger_price = (
                            max(old_stop, proposed_stop)
                            if bracket.side == "BUY"
                            else min(old_stop, proposed_stop)
                        )
                    if bracket.tp_trigger_price > 0:
                        bracket.tp_trigger_price = _round_to_tick(
                            bracket.tp_trigger_price + delta
                        )
                    for level in bracket.tp_levels:
                        if not level.executed and level.price > 0:
                            level.price = _round_to_tick(level.price + delta)
                bracket.entry_price = new_price
                bracket.entry_fill_price = new_price
            if not price_changed and int(bracket.quantity or 0) == qty_before:
                return True
            bracket.updated_at = time.time()
            LOGGER.info(
                "BRACKET_CUMULATIVE_ENTRY_RECONCILED order_id=%s symbol=%s "
                "quantity=%s previous_quantity=%s entry_vwap=%s old_vwap=%s "
                "stop=%s exit_state=%s",
                order_id,
                bracket.symbol,
                bracket.quantity,
                qty_before,
                bracket.entry_price,
                old_price,
                bracket.sl_trigger_price,
                bracket.exit_state,
            )
            self._log_bracket_event(
                "BRACKET_CUMULATIVE_ENTRY_RECONCILED",
                bracket,
                meta={
                    "prior_qty": qty_before,
                    "current_qty": bracket.quantity,
                    "prior_vwap": old_price,
                    "current_vwap": bracket.entry_price,
                    "stop": bracket.sl_trigger_price,
                },
            )
            try:
                self.save_state()
            except Exception as exc:  # noqa: BLE001
                LOGGER.critical(
                    "BRACKET_CUMULATIVE_ENTRY_PERSIST_FAILED "
                    "order_id=%s symbol=%s error=%s",
                    order_id,
                    bracket.symbol,
                    exc,
                )
        # Outside the bracket lock, retain the existing exchange order ID
        # and resize it for an increased broker-confirmed position quantity.
        self._ensure_exchange_protective_stop(bracket)
        return True

    def confirm_entry_fill(
        self, order_id: str, fill_price: float, filled_qty: int | None = None
    ) -> None:
        """Activate a bracket once entry fill is confirmed.

        Args:
            order_id: Entry order identifier for the bracket.
            fill_price: Confirmed fill price from the broker.
            filled_qty: Confirmed filled quantity. Brackets are pre-registered
                with the *requested* size, so a partial entry fill (whose
                remainder is then cancelled) would otherwise leave protective
                exits sized larger than the position actually held.

        Returns:
            None.

        Raises:
            None.
        """
        if self._reconcile_active_entry_vwap(order_id, fill_price, filled_qty):
            return
        with self._lock:
            bracket = self._brackets.get(order_id)
            if not bracket:
                LOGGER.warning(f"⚠️ No bracket found for order {order_id}")
                return
            entry_intent = str(
                getattr(bracket, "entry_order_intent", "ENTRY") or "ENTRY"
            ).upper()
            if entry_intent not in {"ENTRY", "SCALE_IN", "REVERSAL"}:
                LOGGER.error(
                    "BRACKET_ENTRY_FILL_REJECTED_FOR_EXIT_ORDER order_id=%s symbol=%s intent=%s",
                    order_id,
                    bracket.symbol,
                    entry_intent,
                    extra={
                        "event": "BRACKET_ENTRY_FILL_REJECTED_FOR_EXIT_ORDER",
                        "order_id": order_id,
                        "symbol": bracket.symbol,
                        "intent": entry_intent,
                    },
                )
                return

            self._reconcile_entry_fill_quantity(bracket, filled_qty)

            # Update entry price with actual fill
            if fill_price and fill_price > 0:
                old_price = bracket.entry_price
                old_sl = float(bracket.sl_trigger_price or 0.0)
                was_confirmed = bool(bracket.entry_confirmed)
                existing_exchange_stop = (
                    float(bracket.exchange_stop_trigger_price or 0.0)
                    if bracket.exchange_stop_order_id
                    and bracket.exchange_stop_trigger_price
                    else 0.0
                )
                provenance = bracket.trade_provenance or {}
                anchor_mode = str(
                    provenance.get("bracket_anchor_mode") or "distance"
                ).lower()
                bracket.entry_price = fill_price

                # Distance-anchored plans preserve their absolute risk/reward
                # distances at the broker fill. Absolute technical levels do
                # not move. This is the sole post-fill geometry transform.
                raw_sl = old_sl
                if old_price > 0 and old_price != fill_price:
                    if anchor_mode == "distance":
                        delta = fill_price - old_price
                        if bracket.sl_trigger_price > 0:
                            raw_sl = _round_to_tick(bracket.sl_trigger_price + delta)
                            bracket.sl_trigger_price = raw_sl
                        if bracket.tp_trigger_price > 0:
                            bracket.tp_trigger_price = _round_to_tick(
                                bracket.tp_trigger_price + delta
                            )
                        for level in bracket.tp_levels:
                            if not level.executed and level.price > 0:
                                level.price = _round_to_tick(level.price + delta)

                # Post-fill stop geometry validation (T1-07a):
                # validate tick bounds, explicit approved risk budget, side
                # validity, and monotonic protection against loosening an
                # existing acknowledged exchange stop or trailed stop.
                tick_size = 0.05
                is_buy = str(bracket.side or "BUY").upper() == "BUY"
                qty_int = int(bracket.quantity or filled_qty or 0)
                approved_budget = 0.0
                for budget_key in (
                    "approved_risk_budget",
                    "max_loss_rupees",
                    "risk_budget_rupees",
                ):
                    raw_budget = provenance.get(budget_key)
                    if raw_budget is not None:
                        try:
                            parsed_budget = float(raw_budget)
                        except (TypeError, ValueError):
                            parsed_budget = 0.0
                        if math.isfinite(parsed_budget) and parsed_budget > 0.0:
                            approved_budget = parsed_budget
                            break

                candidate_sl = float(bracket.sl_trigger_price or 0.0)
                clamp_reasons: list[str] = []
                if old_sl > 0 or candidate_sl != 0.0:
                    if not math.isfinite(candidate_sl) or candidate_sl < tick_size:
                        candidate_sl = tick_size
                        clamp_reasons.append("tick_floor")
                    else:
                        candidate_sl = _round_to_tick(candidate_sl, tick_size=tick_size)

                    # Enforce approved risk budget without loosening protection.
                    if approved_budget > 0.0 and qty_int > 0:
                        max_unit_risk = approved_budget / float(qty_int)
                        if is_buy:
                            budget_sl = (
                                math.ceil(
                                    round((fill_price - max_unit_risk) / tick_size, 9)
                                )
                                * tick_size
                            )
                            budget_sl = round(budget_sl, 2)
                            if budget_sl > candidate_sl and budget_sl < fill_price:
                                candidate_sl = max(tick_size, budget_sl)
                                clamp_reasons.append("approved_risk_budget")
                        else:
                            budget_sl = (
                                math.floor(
                                    round((fill_price + max_unit_risk) / tick_size, 9)
                                )
                                * tick_size
                            )
                            budget_sl = round(budget_sl, 2)
                            if budget_sl < candidate_sl and budget_sl > fill_price:
                                candidate_sl = budget_sl
                                clamp_reasons.append("approved_risk_budget")

                    # Never loosen an acknowledged exchange stop or trailed stop.
                    if existing_exchange_stop > 0.0:
                        if is_buy and candidate_sl < existing_exchange_stop:
                            candidate_sl = existing_exchange_stop
                            clamp_reasons.append("preserve_exchange_stop")
                        elif not is_buy and candidate_sl > existing_exchange_stop:
                            candidate_sl = existing_exchange_stop
                            clamp_reasons.append("preserve_exchange_stop")
                    if was_confirmed and old_sl > 0.0:
                        if is_buy and candidate_sl < old_sl:
                            candidate_sl = old_sl
                            clamp_reasons.append("preserve_confirmed_stop")
                        elif not is_buy and candidate_sl > old_sl:
                            candidate_sl = old_sl
                            clamp_reasons.append("preserve_confirmed_stop")

                    bracket.sl_trigger_price = round(candidate_sl, 2)
                    max_loss = (
                        round(abs(fill_price - bracket.sl_trigger_price) * qty_int, 2)
                        if qty_int > 0
                        else 0.0
                    )
                    if (is_buy and bracket.sl_trigger_price >= fill_price) or (
                        not is_buy and bracket.sl_trigger_price <= fill_price
                    ):
                        LOGGER.critical(
                            "BRACKET_POST_FILL_STOP_BREACHED_AT_FILL symbol=%s side=%s "
                            "fill=%.2f sl=%.2f raw_sl=%.2f qty=%d mode=%s",
                            bracket.symbol,
                            bracket.side,
                            fill_price,
                            bracket.sl_trigger_price,
                            raw_sl,
                            qty_int,
                            anchor_mode,
                        )
                    elif clamp_reasons:
                        LOGGER.critical(
                            "BRACKET_POST_FILL_STOP_CLAMPED symbol=%s side=%s fill=%.2f "
                            "raw_sl=%.2f final_sl=%.2f qty=%d max_loss=%.2f "
                            "approved_budget=%.2f reasons=%s",
                            bracket.symbol,
                            bracket.side,
                            fill_price,
                            raw_sl,
                            bracket.sl_trigger_price,
                            qty_int,
                            max_loss,
                            approved_budget,
                            ",".join(clamp_reasons),
                        )

                    if approved_budget > 0.0 and qty_int > 0 and (
                        max_loss > approved_budget + 1e-6
                    ):
                        LOGGER.critical(
                            "BRACKET_POST_FILL_STOP_BUDGET_BREACH symbol=%s fill=%.2f "
                            "sl=%.2f qty=%d max_loss=%.2f approved_budget=%.2f",
                            bracket.symbol,
                            fill_price,
                            bracket.sl_trigger_price,
                            qty_int,
                            max_loss,
                            approved_budget,
                        )

                if not was_confirmed or bracket.initial_sl_trigger_price <= 0:
                    bracket.initial_sl_trigger_price = bracket.sl_trigger_price

                if old_price > 0 and old_price != fill_price:
                    LOGGER.info(
                        "BRACKET_FILL_GEOMETRY_APPLIED symbol=%s mode=%s old_entry=%.2f fill=%.2f sl=%.2f tp=%.2f",
                        bracket.symbol,
                        anchor_mode,
                        old_price,
                        fill_price,
                        bracket.sl_trigger_price,
                        bracket.tp_trigger_price,
                    )

            # ✅ Activate only after explicit fill confirmation
            # Post-fill reward:risk check. The real incident activated entry=223.90
            # SL=214.61 TP=227.76 -> risk 9.29, reward 3.86, RR 0.42 (reward < risk),
            # silently. Surface poor geometry loudly so it is auditable. We do NOT
            # reject here (the position is already filled; rejecting would leave it
            # unprotected) — but a sub-floor RR is logged CRITICAL for visibility.
            try:
                rr_risk = abs(fill_price - bracket.sl_trigger_price)
                rr_reward = abs(bracket.tp_trigger_price - fill_price)
                rr = (rr_reward / rr_risk) if rr_risk > 0 else 0.0
                rr_floor = (
                    minimum_net_reward_risk()
                    if minimum_net_reward_risk is not None
                    else 1.5
                )
                if rr_risk <= 0 or rr_reward <= 0 or rr < rr_floor:
                    LOGGER.critical(
                        "BRACKET_RR_BELOW_FLOOR symbol=%s entry=%.2f sl=%.2f tp=%.2f risk=%.2f reward=%.2f rr=%.2f floor=%.2f",
                        bracket.symbol,
                        fill_price,
                        bracket.sl_trigger_price,
                        bracket.tp_trigger_price,
                        rr_risk,
                        rr_reward,
                        rr,
                        rr_floor,
                    )
                    self._notify_event(
                        "BRACKET_RR_BELOW_FLOOR",
                        {
                            "symbol": bracket.symbol,
                            "entry": round(fill_price, 2),
                            "sl": round(bracket.sl_trigger_price, 2),
                            "tp": round(bracket.tp_trigger_price, 2),
                            "rr": round(rr, 2),
                            "floor": rr_floor,
                        },
                    )
            except Exception:  # noqa: BLE001 - never let RR check block protection
                pass
            bracket.active = True
            bracket.entry_confirmed = True
            bracket.entry_status = "ACTIVE"
            bracket.exit_state = BracketExitLifecycle.OPEN_ACTIVE.value
            bracket.entry_fill_price = fill_price
            bracket.entry_fill_ts = time.time()
            bracket.exit_pending = False
            bracket.updated_at = time.time()

            # Initialize water marks
            bracket.highest_ltp = fill_price
            bracket.lowest_ltp = fill_price
            bracket.last_ltp = fill_price

            LOGGER.info(
                "BRACKET_ACTIVATED entry_order_id=%s fill_price=%.2f sl=%.2f tp=%.2f",
                bracket.entry_order_id,
                fill_price,
                bracket.sl_trigger_price,
                bracket.tp_trigger_price,
            )
            self._notify_event(
                "BRACKET_ACTIVATED",
                {
                    "symbol": bracket.symbol,
                    "side": bracket.side,
                    "entry": round(fill_price, 2),
                    "sl": round(bracket.sl_trigger_price, 2),
                    "tp": round(bracket.tp_trigger_price, 2),
                },
            )
            self._log_bracket_event(
                "BRACKET_ARMED",
                bracket,
                meta={
                    "filled_qty": int(bracket.quantity or 0),
                    "fill_price": float(bracket.entry_fill_price or bracket.entry_price),
                    "stop_price": float(bracket.sl_trigger_price or 0.0),
                    "target_price": float(bracket.tp_trigger_price or 0.0),
                },
            )
            bracket_symbol = bracket.symbol

        # Perform cross-component notifications and disk fsync outside _lock
        # (save_state takes _lock solely to snapshot the JSON payload).
        self._notify_open_position_priority("open", bracket_symbol)
        self._sync_active_bracket_symbols_to_mdm()

        try:
            self.save_state()
        except Exception as exc:
            LOGGER.critical(
                "BRACKET_ACTIVATION_PERSIST_FAILED order_id=%s symbol=%s error=%s",
                order_id,
                bracket_symbol,
                exc,
                extra={
                    "event": "BRACKET_ACTIVATION_PERSIST_FAILED",
                    "order_id": order_id,
                    "symbol": bracket_symbol,
                    "error_type": type(exc).__name__,
                },
            )

        self._ensure_exchange_protective_stop(bracket)

    # --------------------------------------------------------------------------
    # 2. MARKET DATA INGESTION (NEW)
    # --------------------------------------------------------------------------

    def update_market_stats(
        self, symbol: str, atr: float = 0.0, volume: float = 0.0
    ) -> None:
        """Feed external calculations (ATR) into the manager."""
        try:
            atr_value = float(atr)
        except (TypeError, ValueError, OverflowError):
            return
        if math.isfinite(atr_value) and atr_value > 0:
            atr = atr_value
            # Update Legacy Cache
            self._current_atr[symbol] = atr
            # Feed Safe Provider if available
            if self._atr_provider and hasattr(self._atr_provider, "feed_manual"):
                self._atr_provider.feed_manual(symbol, atr)

    def feed_atr_updates(self, symbol: str, atr: float) -> None:
        """Alias for update_market_stats."""
        self.update_market_stats(symbol, atr=atr)

    def _resolve_bracket_lot_size(self, resolved_lot_size: int | None) -> int | None:
        """Return authoritative lot size for TP splits, or None when unsafe."""
        try:
            explicit = int(resolved_lot_size or 0)
        except (TypeError, ValueError):
            explicit = 0
        if explicit > 0:
            return explicit
        # Compatibility only: older paper/shadow call sites did not provide the
        # resolved instrument lot.  In live mode, absence of the authoritative
        # lot size must not silently create a stale or fractional TP1 split.
        if self._is_live_execution():
            return None
        return max(1, parse_int_env(os.getenv("NIFTY_LOT_SIZE"), 65))

    def _trail_activation_r(self, bracket: BracketState) -> float:
        try:
            activation = float(
                bracket.trailing_config.get(
                    "breakeven_activation_r",
                    os.getenv("TRAIL_BREAKEVEN_ACTIVATION_R", 0.60),
                )
            )
        except (TypeError, ValueError):
            return 0.60
        return activation if math.isfinite(activation) and activation > 0 else 0.60

    def _trailing_executable_state(
        self, bracket: BracketState, ltp: float
    ) -> tuple[float, float]:
        """Return executable trail price and a monotonic persisted watermark."""
        price, _source = self._executable_exit_price(bracket, ltp)
        entry = float(bracket.entry_price or price or ltp)
        config = bracket.trailing_config
        key = (
            "_highest_executable_exit_price"
            if bracket.side == "BUY"
            else "_lowest_executable_exit_price"
        )
        try:
            previous = float(config.get(key, entry) or entry)
        except (TypeError, ValueError):
            previous = entry
        if not math.isfinite(previous) or previous <= 0:
            previous = entry
        if bracket.side == "BUY":
            watermark = max(entry, previous, float(price))
        else:
            watermark = min(entry, previous, float(price))
        config[key] = _round_to_tick(watermark)
        return float(price), float(config[key])

    def _is_trail_candidate_allowed(
        self, bracket: BracketState, candidate_sl: float, ltp: float
    ) -> bool:
        """Validate one trailing candidate for both controller and fallback paths."""
        if ltp <= 0 or bracket.entry_price <= 0:
            return False
        candidate = _round_to_tick(candidate_sl)
        current_sl = float(bracket.sl_trigger_price or 0.0)
        entry = float(bracket.entry_price)
        initial_sl = float(bracket.initial_sl_trigger_price or current_sl or 0.0)
        initial_risk = abs(entry - initial_sl)
        activation_r = self._trail_activation_r(bracket)
        ltp, trail_watermark = self._trailing_executable_state(bracket, ltp)

        if bracket.side == "BUY":
            if candidate <= current_sl or candidate >= ltp:
                return False
            if candidate >= entry:
                mfe = max(float(trail_watermark or entry), ltp) - entry
                return initial_risk > 0 and mfe >= (initial_risk * activation_r)
            return True

        if candidate >= current_sl or candidate <= ltp:
            return False
        if candidate <= entry:
            low_water = float(trail_watermark or entry)
            mfe = entry - min(low_water, ltp)
            return initial_risk > 0 and mfe >= (initial_risk * activation_r)
        return True

    def _virtual_modify_sl(self, order_id: str, price: float) -> bool:
        """Callback for AdaptiveController to update Virtual SL."""
        target_bracket: BracketState | None = None
        with self._lock:
            for candidate in self._brackets.values():
                if candidate.virtual_sl_id == order_id:
                    target_bracket = candidate
                    break

            if target_bracket is None:
                return False

            old_sl = target_bracket.sl_trigger_price
            rounded = _round_to_tick(price)
            ltp = float(target_bracket.last_ltp or 0.0)
            if not self._is_trail_candidate_allowed(target_bracket, rounded, ltp):
                return False
            target_bracket.sl_trigger_price = rounded
            target_bracket.updated_at = time.time()
            target_bracket.last_trail_price = ltp or None
            target_bracket.trail_revision += 1
            LOGGER.info(
                "BRACKET_TRAIL_UPDATED symbol=%s old_sl=%s new_sl=%s",
                target_bracket.symbol,
                round(old_sl, 2),
                round(rounded, 2),
                extra={
                    "event": "BRACKET_TRAIL_UPDATED",
                    "trade_lifecycle_id": target_bracket.trade_lifecycle_id,
                    "entry_order_id": target_bracket.entry_order_id,
                    "symbol": target_bracket.symbol,
                    "old_sl": old_sl,
                    "new_sl": rounded,
                    "ltp": ltp,
                    "trail_revision": target_bracket.trail_revision,
                },
            )
            self._log_bracket_event(
                "TRAIL_UPDATED",
                target_bracket,
                meta={
                    "old_sl": old_sl,
                    "new_sl": rounded,
                    "ltp": ltp,
                    "trail_revision": target_bracket.trail_revision,
                    "source": "virtual_modify_sl",
                },
            )
            self.save_state()

        self._sync_exchange_protective_stop(target_bracket)
        return True

    def _record_trade_quality_shadow(
        self,
        bracket: BracketState,
        ltp: float,
        *,
        tick: Mapping[str, Any] | None = None,
        exchange_ts: float | None = None,
    ) -> None:
        """Store read-only bids; separately attest FULL, fresh, whole-lot depth.

        This uses only the SAME tick already entering the stop owner. A cached
        bid or favorable LTP without attested depth remains observational only.
        The method cannot block hard stops, submit orders or upgrade readiness.
        """
        try:
            price, source = self._executable_exit_price(bracket, ltp)
            now = time.time()
            config = bracket.trailing_config
            path = config.setdefault("_research_executable_path", [])
            if not isinstance(path, list):
                return
            previous = path[-1] if path else None
            must_keep = bool(
                price <= float(bracket.sl_trigger_price or 0.0)
                if bracket.side == "BUY"
                else price >= float(bracket.sl_trigger_price or 0.0)
            )
            if (
                previous is not None
                and now - float(previous["ts"]) < 0.20
                and not must_keep
            ):
                return
            if len(path) >= 2048:
                config["_research_executable_path_truncated"] = True
                del path[:256]
            quote = self._exit_quotes.get(bracket.symbol)
            observed_bid = (
                float(quote[0])
                if source == "bid" and quote is not None
                else None
            )
            observed_ask = (
                float(quote[1])
                if source == "bid" and quote is not None
                else None
            )
            captured_at = (
                float(quote[2])
                if source == "bid" and quote is not None
                else None
            )
            required_qty = int(bracket.remaining_quantity or 0)
            top_bid_qty = None
            full_lot_proven = False
            market_age_ms = None
            # A genuine exchange event must carry the canonical aware clock;
            # wall-clock receive time or a naive broker datetime cannot prove
            # when the bid was available. Retain uncertainty as uncertainty.
            if (
                source == "bid"
                and bracket.side == "BUY"
                and isinstance(tick, Mapping)
                and exchange_ts is not None
                and tick.get("source_timestamp_valid") is True
                and str(tick.get("timestamp_source") or "") in {
                    "exchange_timestamp", "last_trade_time",
                    "last_traded_time", "last_trade_timestamp",
                    "exchange_update_time", "last_price_time",
                }
                and str(tick.get("source") or "").lower() in {
                    "ws", "ws_full", "websocket", "websocket_full",
                }
                and normalize_symbol(str(tick.get("symbol") or ""))
                == bracket.symbol
            ):
                stamp = tick.get("timestamp")
                if isinstance(stamp, str):
                    stamp = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if isinstance(stamp, datetime) and stamp.tzinfo is not None:
                    event_epoch = stamp.timestamp()
                    market_age_ms = round((now - event_epoch) * 1000.0, 2)
                    depth = tick.get("depth")
                    buy = depth.get("buy") if isinstance(depth, Mapping) else None
                    level = (
                        buy[0]
                        if isinstance(buy, list) and buy
                        and isinstance(buy[0], Mapping)
                        else None
                    )
                    if level is not None:
                        try:
                            top_bid_qty = float(level.get("quantity"))
                            depth_bid = float(level.get("price"))
                            tick_ltp = float(
                                tick.get("ltp") or tick.get("last_price")
                            )
                            resolved_bid, resolved_ask, _, _ = (
                                resolve_quote_bid_ask_spread(tick)
                            )
                            full_lot_proven = bool(
                                required_qty > 0
                                and top_bid_qty >= required_qty
                                and math.isfinite(top_bid_qty)
                                and depth_bid > 0
                                and math.isfinite(depth_bid)
                                and observed_bid is not None
                                and observed_ask is not None
                                and abs(depth_bid - observed_bid) < 0.001
                                and resolved_bid is not None
                                and resolved_ask is not None
                                and abs(resolved_bid - observed_bid) < 0.001
                                and abs(resolved_ask - observed_ask) < 0.001
                                and abs(tick_ltp - ltp) < 0.001
                                and abs(event_epoch - float(exchange_ts)) <= 0.001
                                and 0 <= market_age_ms <= 2000.0
                            )
                        except (TypeError, ValueError, OverflowError):
                            full_lot_proven = False
            observation = {
                "ts": round(now, 4),
                "bid": observed_bid,
                "ask": observed_ask,
                "source": source,
                "quote_age_ms": (
                    round(max(0.0, (now - captured_at) * 1000.0), 2)
                    if captured_at is not None
                    else None
                ),
                "market_age_ms": market_age_ms,
                "full_lot_bid_proven": full_lot_proven,
                "top_bid_qty": top_bid_qty,
                "required_qty": required_qty,
                "ltp": round(float(ltp), 4),
                "virtual_stop": round(float(bracket.sl_trigger_price or 0.0), 4),
                "exchange_stop": getattr(bracket, "exchange_stop_trigger_price", None),
            }
            path.append(observation)
            config["_research_last_quote"] = observation
        except Exception:  # noqa: BLE001 - telemetry cannot prevent an exit
            LOGGER.debug(
                "TRADE_QUALITY_SHADOW_CAPTURE_UNAVAILABLE symbol=%s",
                bracket.symbol, exc_info=True,
            )

    # --------------------------------------------------------------------------
    # 3. EXECUTION LOGIC (The "Sniper")
    # --------------------------------------------------------------------------

    def on_tick(
        self,
        symbol: str,
        ltp: float,
        exchange_ts: float | None = None,
        *,
        defer_submission: bool = False,
        tick: Mapping[str, Any] | None = None,
    ) -> None:
        """Process one tick through trailing and hard SL/TP evaluation.

        Args:
            symbol: Instrument symbol for the tick.
            ltp: Last traded price.
            exchange_ts: Optional exchange timestamp (epoch seconds). When
                provided, ticks older than a freshly activated bracket's fill
                time are not evaluated against it — a replayed pre-fill signal
                tick must not trigger an immediate false exit right after entry.
            defer_submission: Latch the trigger synchronously, then dispatch
                broker submission on the dedicated single-worker exit path.
        """
        symbol = normalize_symbol(symbol)
        # ═══════════════════════════════════════════════════════════
        # FAST PATH: Early exit checks (no lock needed)
        # ═══════════════════════════════════════════════════════════
        if not self._brackets:
            return

        # Fast symbol lookup (dict access is atomic in Python)
        relevant_ids = self._symbol_map.get(symbol)
        if not relevant_ids:
            return

        # Reject NaN/Inf before they can mutate last_ltp, extrema,
        # stop-cross checks or trailing watermarks. The broker-resident
        # protective SL and independent watchdog remain active.
        try:
            ltp = float(ltp)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(ltp) or ltp <= 0:
            return

        # ═══════════════════════════════════════════════════════════
        # SNAPSHOT: Minimal lock scope - just get bracket references
        # ═══════════════════════════════════════════════════════════
        candidates = []
        now_ts = time.time()
        with self._lock:
            for eid in relevant_ids:
                b = self._brackets.get(eid)
                # Stale-tick guard: within the arming window after entry fill,
                # a tick whose exchange timestamp predates the fill is the
                # pre-fill/replayed signal tick — never evaluate it against
                # this bracket. Bounded window so clock skew cannot suppress
                # genuine SL/TP evaluation beyond the first seconds.
                if b is not None and self._is_replayed_protection_tick(
                    b, exchange_ts, now_ts
                ):
                    self._log_throttled(
                        "debug",
                        f"stale_prefill_tick_skip_{eid}",
                        5.0,
                        "BRACKET_STALE_TICK_SKIP symbol=%s tick_ts=%.3f fill_ts=%.3f",
                        b.symbol,
                        exchange_ts,
                        b.entry_fill_ts,
                    )
                    continue
                # 🟢 FIX: Remove 'b.active' check so we can catch inactive ones
                if (
                    b
                    and b.entry_confirmed
                    and b.remaining_quantity > 0
                    and not b.exit_executed
                    and not b.exit_in_progress
                    and (b.active or b.exit_pending)
                ):
                    candidates.append(b)
                elif b and not b.entry_confirmed:
                    self._log_throttled(
                        "debug",
                        f"pending_entry_skip_{b.entry_order_id}",
                        5.0,
                        "BRACKET_NOT_ACTIVE_SKIP symbol=%s reason=pending_entry",
                        b.symbol,
                    )

        if not candidates:
            return

        # ═══════════════════════════════════════════════════════════
        # TRACK TICK HISTORY (for momentum, outside lock)
        # ═══════════════════════════════════════════════════════════
        if not hasattr(self, "_recent_ticks"):
            self._recent_ticks = {}

        if symbol not in self._recent_ticks:
            from collections import deque

            self._recent_ticks[symbol] = deque(maxlen=20)
        self._recent_ticks[symbol].append(ltp)

        # ═══════════════════════════════════════════════════════════
        # EVALUATE: Check all brackets WITHOUT lock
        # ═══════════════════════════════════════════════════════════
        exits_to_fire = []

        for bracket in candidates:
            tick_id = f"{symbol}:{exchange_ts:.6f}" if exchange_ts is not None else None
            time_stop_progress_crossed = False
            # Keep all bracket field mutations atomic against watchdog reads.
            with self._lock:
                # Kite FULL exchange timestamps are second-resolution: a
                # changed price or depth update within the same second is a
                # new protective event, not a duplicate. Existing exit latches
                # and monotonic broker ratchets own idempotency.
                if tick_id is not None:
                    bracket.last_processed_tick_id = tick_id
                    bracket.trailing_config["_last_protection_exchange_ts"] = (
                        float(exchange_ts)
                    )
                # Track previous tick for jump/cross stop-loss detection.
                bracket.previous_ltp = float(
                    bracket.last_ltp or bracket.entry_price or ltp
                )
                bracket.last_ltp = ltp
                old_committed_sl = float(bracket.sl_trigger_price or 0.0)
                # Hot-path shadow capture is O(1), cache-only, and never
                # feeds back into the broker/stop/target decision.
                self._record_trade_quality_shadow(
                    bracket, ltp, tick=tick, exchange_ts=exchange_ts
                )

                # Update high/low water marks (atomic operations)
                if bracket.side == "BUY":
                    old_watermark = float(bracket.highest_ltp or bracket.entry_price)
                    if ltp > bracket.highest_ltp:
                        bracket.highest_ltp = ltp
                else:
                    old_watermark = float(bracket.lowest_ltp or bracket.entry_price)
                    if ltp < bracket.lowest_ltp:
                        bracket.lowest_ltp = ltp
                initial_risk = abs(
                    float(bracket.entry_price)
                    - float(bracket.initial_sl_trigger_price or old_committed_sl)
                )
                if initial_risk > 0:
                    threshold = initial_risk * self._time_stop_min_progress_r
                    if bracket.side == "BUY":
                        time_stop_progress_crossed = (
                            old_watermark - bracket.entry_price < threshold
                            <= bracket.highest_ltp - bracket.entry_price
                        )
                    else:
                        time_stop_progress_crossed = (
                            bracket.entry_price - old_watermark < threshold
                            <= bracket.entry_price - bracket.lowest_ltp
                        )

            if bracket.exit_pending:
                exits_to_fire.append(
                    (
                        bracket,
                        {
                            "type": "RECONCILE",
                            "qty": bracket.remaining_quantity,
                            "reason": bracket.exit_reason or "EXIT_PENDING",
                            "price": ltp,
                        },
                    )
                )
                continue

            exit_action = self._evaluate_exit_fast(
                bracket, ltp, committed_sl=old_committed_sl
            )
            if exit_action:
                exits_to_fire.append((bracket, exit_action))
                continue

            # Check trailing controller (if attached)
            # Wrapped in try/except so trailing failures cannot block SL/TP eval
            trail_updated = False
            try:
                trail_updated = self._apply_trailing_math(bracket)
            except Exception as _trail_exc:
                LOGGER.debug(
                    "Trailing logic failed for %s: %s (SL/TP eval continues)",
                    bracket.symbol,
                    _trail_exc,
                    extra={"event": "trailing_error", "symbol": bracket.symbol},
                )
                trail_updated = False

            if trail_updated:
                continue
            if time_stop_progress_crossed:
                try:
                    self.save_state()
                except Exception as exc:  # noqa: BLE001 - exit checks must continue
                    LOGGER.error(
                        "BRACKET_PROGRESS_PERSIST_FAILED symbol=%s error=%s",
                        bracket.symbol,
                        exc,
                    )

        # ═══════════════════════════════════════════════════════════
        # FIRE EXITS: Batch processing (takes lock once)
        # ═══════════════════════════════════════════════════════════
        if exits_to_fire:
            self._fire_exits_batch(
                exits_to_fire,
                defer_submission=defer_submission,
            )

    def process_exit_checks(self, symbol: str, ltp: float) -> None:
        """Route tick to the single on-tick exit authority. Args: symbol, ltp; Returns: None; Raises: None."""
        LOGGER.debug("Entered process_exit_checks")
        try:
            self.on_tick(symbol, ltp)
        except Exception as e:
            LOGGER.error("Failure in process_exit_checks: %s", e)

    def _force_exit(self, bracket: BracketState) -> None:
        """Force bracket exit with confirmation and fallback. Args: bracket; Returns: None; Raises: None."""
        symbol = normalize_symbol(bracket.symbol)
        qty = bracket.remaining_quantity
        if not symbol or qty <= 0:
            return
        self._fire_exits_batch(
            [
                (
                    bracket,
                    {
                        "type": "SL",
                        "price": bracket.last_ltp,
                        "qty": qty,
                        "reason": "FORCED_SL_EXIT",
                    },
                )
            ]
        )

    def linked_portfolio_exit_convergence(self, parent_id: str) -> dict[str, Any]:
        """Determine broker-confirmed group exit blockers without placing orders.

        Group short legs must be reduced before the protective long wings.
        No individual bracket is allowed to infer group flatness from an order
        acknowledgement, a pending cancellation, or a stale local position.
        """
        result: dict[str, Any] = {
            "parent_id": str(parent_id or ""),
            "exit_converged": False,
            "reason": "linked_bracket_position_owner_missing",
            "cancel_order_ids": [],
            "exit_intents": [],
            "live_exit_dispatch_allowed": False,
        }
        owner = getattr(self.order_manager, "_positions", None)
        planner = getattr(owner, "linked_portfolio_recovery_plan", None)
        if not callable(planner):
            return result
        try:
            plan = planner(parent_id)
        except Exception:  # noqa: BLE001 - broker truth is uncertain
            result["reason"] = "linked_bracket_broker_reconciliation_failed"
            return result
        state = str(plan.get("state") or "")
        result["reason"] = str(plan.get("reason") or "linked_bracket_unverified")
        result["cancel_order_ids"] = list(plan.get("cancel_order_ids") or ())
        intents = list(plan.get("group_exit_intents") or ())
        result["exit_intents"] = intents
        if state in {"RECONCILIATION_REQUIRED", "CANCEL_THEN_RECONCILE"}:
            result["exit_intents"] = []
            return result
        # 'all flat' is only observed from the authoritative complete broker
        # snapshot and is not enough to certify exit order ownership.
        if not intents and state == "BROKER_PORTFOLIO_OBSERVED":
            result["reason"] = "linked_bracket_fills_not_exit_reconciled"
        return result

    def eod_flatten_all(
        self,
        reason: str = "EOD_FLATTEN_1524",
        *_: object,
        **__: object,
    ) -> None:
        """Force-exit all active brackets for EOD risk control. Args: reason. Returns: none. Raises: none."""
        exits_to_fire: list[tuple[BracketState, dict[str, object]]] = []
        with self._lock:
            for bracket in self._brackets.values():
                if (
                    bracket.remaining_quantity <= 0
                    or bracket.exit_executed
                    or bracket.exit_in_progress
                ):
                    continue
                exits_to_fire.append(
                    (
                        bracket,
                        {
                            "type": "SL",
                            "price": bracket.last_ltp or bracket.entry_price,
                            "qty": bracket.remaining_quantity,
                            "reason": reason,
                        },
                    )
                )
        if exits_to_fire:
            LOGGER.info(
                "EOD flatten triggered for %s active brackets", len(exits_to_fire)
            )
            self._fire_exits_batch(exits_to_fire)

    @staticmethod
    def _is_replayed_protection_tick(
        bracket: BracketState, exchange_ts: float | None, now_ts: float
    ) -> bool:
        """Reject pre-fill and older exchange events without losing same-second ticks."""
        if exchange_ts is None:
            return False
        try:
            event_epoch = float(exchange_ts)
        except (TypeError, ValueError, OverflowError):
            return True
        if not math.isfinite(event_epoch):
            return True
        config = bracket.trailing_config
        try:
            previous = float(config.get("_last_protection_exchange_ts") or 0.0)
        except (TypeError, ValueError, OverflowError):
            previous = 0.0
        if math.isfinite(previous) and previous > 0 and event_epoch < previous - 0.001:
            return True
        if bracket.entry_fill_ts is None:
            return False
        try:
            fill_epoch = float(bracket.entry_fill_ts)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(fill_epoch) or event_epoch >= fill_epoch:
            return False
        # A tick from an earlier exchange second is definitely pre-fill even
        # if queued for more than the short startup grace period. Fractional
        # exchange timestamps can likewise prove the event preceded the fill.
        if event_epoch < math.floor(fill_epoch) or not event_epoch.is_integer():
            return True
        # Kite often stamps several updates with the same whole second.
        # During initial arming keep the existing conservative pre-fill veto;
        # afterwards allow updates that cannot be ordered within that second.
        return now_ts - fill_epoch <= STALE_TICK_ARM_WINDOW_SEC

    def _capture_exit_quote(self, symbol: str, tick: Mapping[str, Any]) -> bool:
        """Cache executable bid/ask only from an eligible post-fill event."""
        # Cache receipt time alone cannot make an old exchange event safe:
        # the watchdog consumes this quote even when core.on_tick rejects it.
        live = self._is_live_execution()
        event_epoch = tick_exchange_epoch(tick, allow_receipt=not live)
        now_ts = time.time()
        if live:
            # Receipt-only clocks cannot attest an executable live book.
            if event_epoch is None or not (
                0.0 <= now_ts - event_epoch <= self._exit_quote_max_age
            ):
                return False
            captured_at = event_epoch
        else:
            # Preserve broker-free replay's virtual exchange clock.
            captured_at = now_ts
        if event_epoch is not None:
            with self._lock:
                for entry_id in self._symbol_map.get(symbol, ()):
                    bracket = self._brackets.get(entry_id)
                    if (
                        bracket is not None
                        and bracket.entry_confirmed
                        and bracket.remaining_quantity > 0
                        and self._is_replayed_protection_tick(
                            bracket, event_epoch, now_ts
                        )
                    ):
                        return False
        try:
            bid, ask, _spread, source = resolve_quote_bid_ask_spread(tick)
        except Exception:  # noqa: BLE001 - a malformed tick must not stop exits
            return False
        if (
            source == "missing"
            or bid is None
            or ask is None
            or not math.isfinite(float(bid))
            or not math.isfinite(float(ask))
            or bid <= 0
            or ask < bid
        ):
            return False
        self._exit_quotes[symbol] = (float(bid), float(ask), captured_at)
        return True

    def _executable_exit_price(
        self, bracket: BracketState, ltp: float
    ) -> tuple[float, str]:
        """Return the price this position would actually be liquidated at.

        A long option is sold into the bid, a short is bought back at the ask.
        When LTP still reads above the stop but the bid has already crossed it,
        the position is executable below the stop and protection must fire.
        LTP remains the fallback while depth is momentarily absent.
        """
        quote = self._exit_quotes.get(bracket.symbol)
        if quote is None:
            return float(ltp), "ltp"
        bid, ask, captured_at = quote
        if (
            not math.isfinite(float(bid))
            or not math.isfinite(float(ask))
            or not math.isfinite(float(captured_at))
            or (time.time() - captured_at) > self._exit_quote_max_age
        ):
            return float(ltp), "ltp_stale_quote"
        price = bid if bracket.side == "BUY" else ask
        if price <= 0:
            return float(ltp), "ltp"
        return float(price), "bid" if bracket.side == "BUY" else "ask"

    def _sl_crossed(self, bracket: BracketState, ltp: float) -> bool:
        """Return True when the stop is breached on the executable side.

        The watchdog is the independent protection path used when normal tick
        evaluation is delayed or blocked, so it must not carry weaker stop
        semantics than `_evaluate_exit_fast`. A long is sold into the bid and a
        short bought back at the ask; an already-breached executable price is
        sufficient, since requiring a freshly observed crossing would let a
        position that is already liquidatable below its stop keep running.
        """
        exit_px, _source = self._executable_exit_price(bracket, ltp)
        stop = float(bracket.sl_trigger_price or 0.0)
        if stop <= 0:
            return False
        prev_ltp = float(bracket.previous_ltp or bracket.last_ltp or ltp)
        if bracket.side == "BUY":
            return exit_px <= stop or (prev_ltp > stop and exit_px <= stop)
        return exit_px >= stop or (prev_ltp < stop and exit_px >= stop)

    def _evaluate_exit_fast(
        self,
        bracket: BracketState,
        ltp: float,
        *,
        committed_sl: float | None = None,
    ) -> dict | None:
        """
        Pure function to evaluate exit conditions.
        Returns exit action dict or None.

        ✅ NO LOCKS, NO SIDE EFFECTS - Just logic
        """
        sl_to_check = float(
            bracket.sl_trigger_price if committed_sl is None else committed_sl
        )
        # Check SL first against the committed stop that existed before any
        # current-tick trailing calculation.
        if sl_to_check > 0:
            prev_ltp = float(bracket.previous_ltp or bracket.entry_price or ltp)
            exit_px, exit_src = self._executable_exit_price(bracket, ltp)
            triggered = False
            if bracket.side == "BUY":
                crossed = prev_ltp > sl_to_check and exit_px <= sl_to_check
                breached = exit_px <= sl_to_check
                triggered = crossed or breached
            elif bracket.side == "SELL":
                crossed = prev_ltp < sl_to_check and exit_px >= sl_to_check
                breached = exit_px >= sl_to_check
                triggered = crossed or breached

            if triggered:
                return {
                    "decision": BracketTickDecision.EXIT_STOP.value,
                    "type": "SL",
                    "price": ltp,
                    "qty": bracket.remaining_quantity,
                    "old_sl": sl_to_check,
                    "new_sl": bracket.sl_trigger_price,
                    "trigger_price_source": exit_src,
                    "reason": (
                        f"HARD_SL_BREACH prev={prev_ltp:.2f} curr={exit_px:.2f} "
                        f"src={exit_src} sl={sl_to_check:.2f}"
                    ),
                }

        # Profit targets use the same executable liquidation price as hard SL.
        # For a long/BUY bracket that is the bid; for a short/SELL bracket it is
        # the ask. Missing/stale depth retains the existing LTP fallback.
        target_exit_px, target_exit_src = self._executable_exit_price(bracket, ltp)

        # Check partial targets (TP1, TP2, etc.)
        for target in bracket.tp_levels:
            if target.executed:
                continue
            if int(target.quantity) >= int(bracket.remaining_quantity):
                continue

            triggered = False
            if bracket.side == "BUY" and target_exit_px >= target.price:
                triggered = True
            elif bracket.side == "SELL" and target_exit_px <= target.price:
                triggered = True

            if triggered:
                return {
                    "decision": BracketTickDecision.EXIT_TARGET.value,
                    "type": "PARTIAL_TP",
                    "target": target,
                    "price": ltp,
                    "qty": min(target.quantity, bracket.remaining_quantity),
                    "trigger_price_source": target_exit_src,
                    "reason": f"{target.name} Hit ({ltp:.2f})",
                }

        # Hard TP breach must take precedence to guarantee immediate exit.
        if bracket.tp_trigger_price > 0:
            triggered = False
            if bracket.side == "BUY" and target_exit_px >= bracket.tp_trigger_price:
                triggered = True
            elif bracket.side == "SELL" and target_exit_px <= bracket.tp_trigger_price:
                triggered = True

            if triggered:
                return {
                    "decision": BracketTickDecision.EXIT_TARGET.value,
                    "type": "FINAL_TP",
                    "price": ltp,
                    "qty": bracket.remaining_quantity,
                    "trigger_price_source": target_exit_src,
                    "reason": "HARD_TP_BREACH",
                }

        range_exit = self._range_vwap_underlying_exit_action(bracket, ltp)
        if range_exit is not None:
            return range_exit

        time_stop = self._time_stop_action(bracket, ltp)
        if time_stop is not None:
            return time_stop

        return None

    def _fire_exits_batch(
        self,
        exits: list,
        *,
        defer_submission: bool = False,
    ) -> None:
        """Latch exit triggers and submit at most one controlled exit order per bracket."""
        now = time.time()
        approved: list[tuple[BracketState, dict[str, Any]]] = []

        with self._lock:
            for bracket, action in exits:
                if bracket.bracket_id in self._exit_dispatch_scheduled:
                    continue
                if not self._exit_can_submit_or_reconcile_locked(bracket, now):
                    LOGGER.info(
                        "BRACKET_EXIT_SKIPPED_DUPLICATE bracket_id=%s symbol=%s exit_state=%s pending_exit_order_id=%s",
                        bracket.bracket_id,
                        bracket.symbol,
                        bracket.exit_state,
                        bracket.pending_exit_order_id,
                        extra={
                            "event": "BRACKET_EXIT_SKIPPED_DUPLICATE",
                            "trade_lifecycle_id": bracket.trade_lifecycle_id,
                            "entry_order_id": bracket.entry_order_id,
                            "symbol": bracket.symbol,
                            "exit_state": bracket.exit_state,
                            "pending_exit_order_id": bracket.pending_exit_order_id,
                        },
                    )
                    continue

                if not bracket.exit_pending:
                    reason = str(action.get("reason", "EXIT"))
                    bracket.exit_pending = True
                    bracket.exit_reason = reason
                    bracket.exit_triggered_at = now
                    bracket.exit_state = BracketExitLifecycle.EXIT_TRIGGERED.value
                    bracket.entry_status = BracketExitLifecycle.EXIT_TRIGGERED.value
                    bracket.updated_at = now
                    # Entry/exit state transitions must remain auditable even
                    # when a production process logs only WARNING and above.
                    LOGGER.warning(
                        "EXIT_TRIGGERED bracket_id=%s symbol=%s reason=%s qty=%s",
                        bracket.bracket_id,
                        bracket.symbol,
                        reason,
                        int(action.get("qty") or bracket.remaining_quantity),
                        extra={
                            "event": "EXIT_TRIGGERED",
                            "bypass_filters": True,
                            "bracket_id": bracket.bracket_id,
                            "symbol": bracket.symbol,
                            "reason": reason,
                            "quantity": int(
                                action.get("qty") or bracket.remaining_quantity
                            ),
                        },
                    )
                    self._log_bracket_event(
                        "EXIT_TRIGGERED",
                        bracket,
                        meta={
                            "reason": reason,
                            "qty": int(action.get("qty") or bracket.remaining_quantity),
                        },
                    )
                    event = (
                        "BRACKET_EXIT_TARGET"
                        if str(action.get("decision"))
                        == BracketTickDecision.EXIT_TARGET.value
                        else (
                            "BRACKET_EXIT_RISK"
                            if str(action.get("decision"))
                            == BracketTickDecision.EXIT_RISK.value
                            else "BRACKET_EXIT_STOP"
                        )
                    )
                    LOGGER.warning(
                        "%s trade_lifecycle_id=%s entry_order_id=%s symbol=%s quantity=%s entry_price=%s ltp=%s bid=%s ask=%s old_sl=%s new_sl=%s tp=%s exit_reason=%s exit_state=%s tick_timestamp=%s quote_received_at=%s quote_age_ms=%s",
                        event,
                        bracket.trade_lifecycle_id,
                        bracket.entry_order_id,
                        bracket.symbol,
                        int(action.get("qty") or bracket.remaining_quantity),
                        bracket.entry_price,
                        action.get("price"),
                        action.get("bid"),
                        action.get("ask"),
                        action.get("old_sl", bracket.sl_trigger_price),
                        action.get("new_sl", bracket.sl_trigger_price),
                        bracket.tp_trigger_price,
                        reason,
                        (
                            "TRIGGERED"
                            if bracket.exit_state
                            == BracketExitLifecycle.EXIT_TRIGGERED.value
                            else bracket.exit_state
                        ),
                        action.get("tick_timestamp"),
                        action.get("quote_received_at"),
                        action.get("quote_age_ms"),
                        extra={
                            "event": event,
                            "trade_lifecycle_id": bracket.trade_lifecycle_id,
                            "entry_order_id": bracket.entry_order_id,
                            "symbol": bracket.symbol,
                            "quantity": int(
                                action.get("qty") or bracket.remaining_quantity
                            ),
                            "entry_price": bracket.entry_price,
                            "ltp": action.get("price"),
                            "bid": action.get("bid"),
                            "ask": action.get("ask"),
                            "old_sl": action.get("old_sl", bracket.sl_trigger_price),
                            "new_sl": action.get("new_sl", bracket.sl_trigger_price),
                            "tp": bracket.tp_trigger_price,
                            "exit_reason": reason,
                            "exit_state": (
                                "TRIGGERED"
                                if bracket.exit_state
                                == BracketExitLifecycle.EXIT_TRIGGERED.value
                                else bracket.exit_state
                            ),
                            "tick_timestamp": action.get("tick_timestamp"),
                            "quote_received_at": action.get("quote_received_at"),
                            "quote_age_ms": action.get("quote_age_ms"),
                        },
                    )

                approved.append((bracket, action))
                if defer_submission:
                    self._exit_dispatch_scheduled.add(bracket.bracket_id)

        for bracket, action in approved:
            if not defer_submission:
                self._process_exit_state(bracket, action, now=time.time())
                continue
            self._exit_dispatch_queue.put((bracket, action))

    def _exit_dispatch_loop(self) -> None:
        """Persist and submit latched exits serially outside tick ingestion."""
        while True:
            item = self._exit_dispatch_queue.get()
            try:
                if item is None:
                    return
                bracket, action = item
                try:
                    self.save_state()
                except Exception as exc:  # noqa: BLE001 - exits remain mandatory
                    self._mark_persistence_degraded("exit_trigger_persist_failed", exc)
                self._process_exit_state(bracket, action, now=time.time())
            except Exception as exc:  # noqa: BLE001 - preserve exit worker liveness
                # A broker lookup can raise before or after an order request.
                # Keep its intent unresolved; never assume flat or retry an
                # uncertain broker submission merely because a callback failed.
                if item is not None:
                    failed_bracket = item[0]
                    with self._lock:
                        failed_bracket.exit_pending = True
                        failed_bracket.last_exit_error = (
                            f"exit_dispatch_exception:{type(exc).__name__}"
                        )
                        failed_bracket.updated_at = time.time()
                    self._log_throttled(
                        "error",
                        f"exit_dispatch_exception:{failed_bracket.bracket_id}",
                        5.0,
                        "BRACKET_EXIT_DISPATCH_FAILED bracket_id=%s symbol=%s "
                        "error_type=%s unresolved=True",
                        failed_bracket.bracket_id,
                        failed_bracket.symbol,
                        type(exc).__name__,
                    )
            finally:
                if item is not None:
                    with self._lock:
                        self._exit_dispatch_scheduled.discard(
                            item[0].bracket_id
                        )
                self._exit_dispatch_queue.task_done()

    def _exit_can_submit_or_reconcile_locked(
        self, bracket: BracketState, now: float
    ) -> bool:
        if bracket.remaining_quantity <= 0:
            return False
        if bracket.exit_state in {
            BracketExitLifecycle.CLOSED.value,
            BracketExitLifecycle.EXIT_FILLED.value,
            BracketExitLifecycle.EXIT_RECONCILED_FLAT.value,
        }:
            return False
        if not bracket.exit_pending and (
            not bracket.active
            or not bracket.entry_confirmed
            or bracket.entry_status
            not in {"ACTIVE", BracketExitLifecycle.OPEN_ACTIVE.value}
            or bracket.exit_executed
        ):
            self._log_throttled(
                "debug",
                f"bracket_exit_skipped_{bracket.entry_order_id}",
                60.0,
                "BRACKET_EXIT_SKIPPED symbol=%s reason=inactive_or_unconfirmed",
                bracket.symbol,
            )
            return False
        if bracket.exit_in_progress:
            self._log_exit_pending_summary_locked(bracket, now)
            return False
        if not bracket.exit_pending and (
            bracket.exit_state != BracketExitLifecycle.OPEN_ACTIVE.value
            or bracket.pending_exit_order_id is not None
        ):
            return False
        return True

    def _process_exit_state(
        self, bracket: BracketState, action: Mapping[str, Any], *, now: float
    ) -> None:
        symbol = normalize_symbol(bracket.symbol)
        reason = str(action.get("reason") or bracket.exit_reason or "EXIT")
        qty = max(
            0,
            min(
                int(action.get("qty") or bracket.remaining_quantity),
                int(bracket.remaining_quantity),
            ),
        )
        if not symbol or qty <= 0:
            return

        if self._prepare_exchange_stop_for_exit(
            bracket,
            reason=reason,
            now=now,
        ):
            return

        if self._reconcile_exit_state(bracket, requested_by="pre_submit"):
            return

        escalation_plan: dict[str, Any] | None = None
        escalated_return = False
        with self._lock:
            if bracket.exit_in_progress:
                self._log_exit_pending_summary_locked(bracket, now)
                return
            if bracket.exit_order_id or bracket.pending_exit_order_id:
                bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
                self._log_exit_pending_summary_locked(bracket, now)
                return
            if (
                bracket.exit_state == BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
                and not self._exit_continue_retry_after_escalation
            ):
                self._log_exit_pending_summary_locked(bracket, now)
                return
            if bracket.next_exit_attempt_at and now < float(
                bracket.next_exit_attempt_at
            ):
                self._log_exit_pending_summary_locked(bracket, now)
                return
            if bracket.exit_attempt_count >= self._exit_max_retry_attempts:
                escalation_plan = self._reserve_exit_escalation_locked(
                    bracket, "max_attempts_exceeded"
                )
                escalated_return = True
            else:
                next_attempt = bracket.exit_attempt_count + 1
                correlation_id = _build_exit_correlation_id(
                    bracket_id=bracket.bracket_id,
                    attempt=next_attempt,
                )
                exit_side = "SELL" if bracket.side == "BUY" else "BUY"
                bracket.exit_in_progress = True
                bracket.exit_submission_inflight = True
                bracket.exit_intent = "EXIT"
                bracket.expected_exit_side = exit_side
                bracket.expected_exit_qty = qty
                bracket.exit_correlation_id = correlation_id
                bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_PENDING.value
                bracket.entry_status = BracketExitLifecycle.EXIT_ORDER_PENDING.value
                bracket.exit_attempt_count = next_attempt
                bracket.last_exit_attempt_at = now
                attempt = bracket.exit_attempt_count
                self._exit_cooldowns[bracket.entry_order_id] = now

        if escalated_return:
            if escalation_plan is not None:
                self._dispatch_reserved_exit_escalation(escalation_plan)
            return

        positions = getattr(self.order_manager, "_positions", None)
        registrar = getattr(positions, "add_pending_order", None)
        if not callable(registrar):
            exc_type = "MissingRegistrar"
            exc_message = "PositionManager.add_pending_order unavailable"
            with self._lock:
                bracket.exit_in_progress = False
                bracket.exit_submission_inflight = False
                bracket.exit_intent = None
                bracket.expected_exit_side = None
                bracket.expected_exit_qty = 0
                bracket.exit_correlation_id = None
                bracket.last_exit_error = exc_message
                bracket.exit_state = BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                bracket.entry_status = BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                bracket.next_exit_attempt_at = time.time() + self._retry_delay_for_attempt(attempt)
            LOGGER.error(
                "EXIT_PROVISIONAL_REGISTRATION_FAILED bracket_id=%s symbol=%s correlation_id=%s attempt=%s exception_type=%s exception_message=%s",
                bracket.bracket_id,
                symbol,
                correlation_id,
                attempt,
                exc_type,
                exc_message,
                extra={
                    "event": "EXIT_PROVISIONAL_REGISTRATION_FAILED",
                    "bracket_id": bracket.bracket_id,
                    "symbol": symbol,
                    "correlation_id": correlation_id,
                    "attempt": attempt,
                    "exception_type": exc_type,
                    "exception_message": exc_message,
                },
            )
            return
        try:
            registrar(
                correlation_id,
                symbol,
                bracket.expected_exit_side or ("SELL" if bracket.side == "BUY" else "BUY"),
                qty,
                float(bracket.last_ltp or bracket.entry_price or 0.0),
                "LIMIT",
                intent="EXIT",
                bracket_id=bracket.bracket_id,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed before broker submit
            with self._lock:
                bracket.exit_in_progress = False
                bracket.exit_submission_inflight = False
                bracket.exit_intent = None
                bracket.expected_exit_side = None
                bracket.expected_exit_qty = 0
                bracket.exit_correlation_id = None
                bracket.last_exit_error = str(exc)
                bracket.exit_state = BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                bracket.entry_status = BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                bracket.next_exit_attempt_at = time.time() + self._retry_delay_for_attempt(attempt)
            LOGGER.error(
                "EXIT_PROVISIONAL_REGISTRATION_FAILED bracket_id=%s symbol=%s correlation_id=%s attempt=%s exception_type=%s exception_message=%s",
                bracket.bracket_id,
                symbol,
                correlation_id,
                attempt,
                type(exc).__name__,
                str(exc),
                extra={
                    "event": "EXIT_PROVISIONAL_REGISTRATION_FAILED",
                    "bracket_id": bracket.bracket_id,
                    "symbol": symbol,
                    "correlation_id": correlation_id,
                    "attempt": attempt,
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                },
            )
            return

        LOGGER.warning(
            "EXIT_ORDER_SUBMIT_ATTEMPT bracket_id=%s symbol=%s attempt=%s side=%s qty=%s reason=%s",
            bracket.bracket_id,
            symbol,
            attempt,
            bracket.expected_exit_side or ("SELL" if bracket.side == "BUY" else "BUY"),
            qty,
            reason,
        )
        decision_before = getattr(self.order_manager, "_last_order_decision", None)
        submit = self.submit_exit_order(
            symbol=symbol,
            qty=qty,
            reason=reason,
            bracket_id=bracket.bracket_id,
            preferred_order_type="LIMIT",
            correlation_tag=correlation_id,
        )

        with self._lock:
            bracket.exit_in_progress = False
            bracket.exit_submission_inflight = False
            bracket.updated_at = time.time()
            if submit.accepted and submit.order_id:
                returned_order_id = str(submit.order_id)
                binder = getattr(
                    getattr(self.order_manager, "_positions", None),
                    "bind_pending_order_id",
                    None,
                )
                bind_failed = False
                if callable(binder) and bracket.exit_correlation_id:
                    try:
                        binder(bracket.exit_correlation_id, returned_order_id)
                    except Exception as exc:  # noqa: BLE001 - broker order exists; fail closed
                        bind_failed = True
                        bracket.last_exit_attempt_at = time.time()
                        bracket.last_exit_error = f"exit_order_id_bind_failed: {exc}"
                        LOGGER.error(
                            "EXIT_ORDER_ID_BIND_FAILED bracket_id=%s symbol=%s correlation_id=%s returned_order_id=%s exception_type=%s exception_message=%s",
                            bracket.bracket_id,
                            symbol,
                            bracket.exit_correlation_id,
                            returned_order_id,
                            type(exc).__name__,
                            str(exc),
                            extra={
                                "event": "EXIT_ORDER_ID_BIND_FAILED",
                                "bracket_id": bracket.bracket_id,
                                "symbol": symbol,
                                "correlation_id": bracket.exit_correlation_id,
                                "returned_order_id": returned_order_id,
                                "exception_type": type(exc).__name__,
                                "exception_message": str(exc),
                            },
                        )
                elif bracket.exit_correlation_id:
                    bind_failed = True
                    bracket.last_exit_attempt_at = time.time()
                    bracket.last_exit_error = "exit_order_id_bind_failed: binder_unavailable"
                    LOGGER.error(
                        "EXIT_ORDER_ID_BIND_FAILED bracket_id=%s symbol=%s correlation_id=%s returned_order_id=%s exception_type=%s exception_message=%s",
                        bracket.bracket_id,
                        symbol,
                        bracket.exit_correlation_id,
                        returned_order_id,
                        "MissingBinder",
                        "PositionManager.bind_pending_order_id unavailable",
                        extra={
                            "event": "EXIT_ORDER_ID_BIND_FAILED",
                            "bracket_id": bracket.bracket_id,
                            "symbol": symbol,
                            "correlation_id": bracket.exit_correlation_id,
                            "returned_order_id": returned_order_id,
                            "exception_type": "MissingBinder",
                            "exception_message": "PositionManager.bind_pending_order_id unavailable",
                        },
                    )
                bracket.exit_order_id = returned_order_id
                bracket.pending_exit_order_id = returned_order_id
                bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
                bracket.entry_status = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
                if not bind_failed:
                    bracket.last_exit_error = None
                bracket.next_exit_attempt_at = None
                LOGGER.info(
                    "EXIT_ORDER_SUBMITTED bracket_id=%s order_id=%s symbol=%s attempt=%s",
                    bracket.bracket_id,
                    submit.order_id,
                    symbol,
                    attempt,
                )
            else:
                bracket.last_exit_error = submit.error_message or submit.status
                bracket.pending_exit_order_id = None
                bracket.exit_order_id = None
                bracket.exit_submission_inflight = False
                bracket.exit_intent = None
                bracket.expected_exit_side = None
                bracket.expected_exit_qty = 0
                remover = getattr(
                    getattr(self.order_manager, "_positions", None),
                    "remove_pending_order",
                    None,
                )
                if callable(remover) and bracket.exit_correlation_id:
                    with suppress(Exception):
                        remover(bracket.exit_correlation_id)
                bracket.exit_correlation_id = None
                raw_decision = (
                    getattr(self.order_manager, "_last_order_decision", {}) or {}
                )
                decision = (
                    dict(raw_decision) if isinstance(raw_decision, Mapping) else {}
                )
                LOGGER.error(
                    "BRACKET_EXIT_ORDER_FAILED symbol=%s bracket_id=%s remaining_qty=%s attempt=%s error_type=%s error_message=%s retryable=%s order_manager_reason=%s broker_attempted=%s kill_switch_active=%s broker_rejection=%s",
                    symbol,
                    bracket.bracket_id,
                    bracket.remaining_quantity,
                    attempt,
                    submit.error_type,
                    submit.error_message,
                    submit.retryable,
                    decision.get("block_reason"),
                    decision.get("broker_attempted"),
                    bool(getattr(self.order_manager, "_kill_switch_engaged_at", None)),
                    submit.broker_payload,
                    extra={
                        "event": "BRACKET_EXIT_ORDER_FAILED",
                        "bypass_filters": True,
                        "symbol": symbol,
                        "bracket_id": bracket.bracket_id,
                        "remaining_qty": bracket.remaining_quantity,
                        "attempt": attempt,
                        "error_type": submit.error_type,
                        "error_message": submit.error_message,
                        "retryable": submit.retryable,
                        "order_manager_reason": decision.get("block_reason"),
                        "broker_attempted": decision.get("broker_attempted"),
                        "kill_switch_active": bool(
                            getattr(self.order_manager, "_kill_switch_engaged_at", None)
                        ),
                        "broker_rejection": submit.broker_payload,
                    },
                )
                if (
                    submit.retryable
                    and self._exit_retry_enabled
                    and attempt < self._exit_max_retry_attempts
                ):
                    bracket.exit_state = (
                        BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                    )
                    bracket.entry_status = (
                        BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                    )
                    delay = self._retry_delay_for_attempt(attempt)
                    bracket.next_exit_attempt_at = time.time() + delay
                    LOGGER.warning(
                        "EXIT_ORDER_REJECTED bracket_id=%s attempt=%s retryable=True error_type=%s error_message=%s",
                        bracket.bracket_id,
                        attempt,
                        submit.error_type,
                        submit.error_message,
                    )
                    LOGGER.warning(
                        "EXIT_RETRY_SCHEDULED bracket_id=%s next_attempt_in_s=%s attempt=%s",
                        bracket.bracket_id,
                        delay,
                        attempt + 1,
                    )
                else:
                    bracket.exit_state = BracketExitLifecycle.EXIT_REJECTED_FATAL.value
                    bracket.entry_status = (
                        BracketExitLifecycle.EXIT_REJECTED_FATAL.value
                    )
                    LOGGER.critical(
                        "EXIT_ORDER_REJECTED bracket_id=%s attempt=%s retryable=False error_type=%s error_message=%s",
                        bracket.bracket_id,
                        attempt,
                        submit.error_type,
                        submit.error_message,
                    )
                    escalation_plan = self._reserve_exit_escalation_locked(
                        bracket, "fatal_or_retry_exhausted"
                    )

        if escalation_plan is not None:
            self._dispatch_reserved_exit_escalation(escalation_plan)

        # The old exchange stop was retired before this alternative exit.
        # Only a proven *pre-broker* rejection permits restoring protection:
        # an attempted/uncertain broker exit may still execute, so rearming
        # then could create a second SELL and reverse the position.
        decision_raw = getattr(self.order_manager, "_last_order_decision", None)
        decision = decision_raw if isinstance(decision_raw, Mapping) else {}
        if (
            not submit.accepted
            and decision_raw is not decision_before
            and decision.get("broker_attempted") is False
            and self._is_live_execution()
            and self._exchange_protective_stop_enabled
            and not bracket.exchange_stop_order_id
            and bracket.exit_state
            != BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
            and not getattr(bracket, "_market_escalation_fired", False)
        ):
            try:
                signed_qty = self._authoritative_position_snapshot().quantity_for(
                    bracket.symbol, product=bracket.product
                )
                expected_qty = int(bracket.remaining_quantity) * (
                    1 if bracket.side == "BUY" else -1
                )
                if signed_qty != expected_qty or expected_qty == 0:
                    raise PositionSnapshotError("residual_quantity_or_side_unverified")
                broker = getattr(self.order_manager, "_broker", None)
                fetch_orders = getattr(broker, "get_orders", None)
                orders = fetch_orders() if callable(fetch_orders) else None
                if not isinstance(orders, list) or any(
                    not isinstance(order, Mapping) for order in orders
                ):
                    raise ValueError("broker_orderbook_unavailable_for_rearm")
                reducing_side = "SELL" if bracket.side == "BUY" else "BUY"
                for order in orders:
                    order_symbol = normalize_symbol(
                        str(order.get("tradingsymbol") or order.get("symbol") or "")
                    )
                    order_product = str(order.get("product") or "").upper()
                    order_side = str(
                        order.get("transaction_type") or order.get("side") or ""
                    ).upper()
                    status = str(order.get("status") or "").upper()
                    if (
                        order_symbol == normalize_symbol(bracket.symbol)
                        and order_product in {"", str(bracket.product).upper()}
                        and order_side == reducing_side
                        and status not in {
                            "COMPLETE", "CANCELLED", "CANCELED", "REJECTED"
                        }
                    ):
                        raise ValueError("competing_reducing_order_prevents_rearm")
                rearmed = bool(self._ensure_exchange_protective_stop(bracket))
                if not rearmed:
                    LOGGER.critical(
                        "EXIT_PREBROKER_REARM_UNVERIFIED bracket_id=%s symbol=%s",
                        bracket.bracket_id,
                        bracket.symbol,
                    )
            except Exception as exc:  # noqa: BLE001 - never infer protection
                LOGGER.critical(
                    "EXIT_PREBROKER_REARM_BLOCKED bracket_id=%s symbol=%s error_type=%s",
                    bracket.bracket_id,
                    bracket.symbol,
                    type(exc).__name__,
                )
        self._reconcile_exit_state(bracket, requested_by="post_submit")

    def _retry_delay_for_attempt(self, attempt: int) -> float:
        idx = max(0, attempt - 1)
        if idx < len(self._exit_retry_backoffs):
            return float(self._exit_retry_backoffs[idx])
        return float(self._exit_retry_backoffs[-1])

    def _log_exit_pending_summary_locked(
        self, bracket: BracketState, now: float
    ) -> None:
        last = float(bracket.last_exit_summary_at or 0.0)
        if now - last < 5.0:
            return
        bracket.last_exit_summary_at = now
        age = now - float(bracket.exit_triggered_at or now)
        display_state = (
            "TRIGGERED"
            if bracket.exit_state == BracketExitLifecycle.EXIT_TRIGGERED.value
            else bracket.exit_state
        )
        LOGGER.warning(
            "EXIT_PENDING_SUMMARY bracket_id=%s symbol=%s age_s=%.1f attempts=%s remaining_qty=%s last_error=%s exit_order_id=%s state=%s",
            bracket.bracket_id,
            bracket.symbol,
            age,
            bracket.exit_attempt_count,
            bracket.remaining_quantity,
            bracket.last_exit_error,
            bracket.exit_order_id or bracket.pending_exit_order_id,
            display_state,
        )

    def _reserve_exit_escalation_locked(
        self, bracket: BracketState, reason: str
    ) -> dict[str, Any] | None:
        """Atomically mark escalation and reserve one market-flatten attempt."""
        if getattr(bracket, "_market_escalation_fired", False):
            return None
        if getattr(bracket, "_market_escalation_in_flight", False):
            return None
        first_escalation = (
            bracket.exit_state != BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
        )
        bracket.exit_pending = True
        bracket.exit_state = BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
        bracket.entry_status = BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
        if first_escalation or bracket.escalated_at is None:
            bracket.escalated_at = time.time()
            LOGGER.critical(
                "EXIT_ESCALATED bracket_id=%s symbol=%s remaining_qty=%s attempts=%s last_error=%s reason=%s",
                bracket.bracket_id,
                bracket.symbol,
                bracket.remaining_quantity,
                bracket.exit_attempt_count,
                bracket.last_exit_error,
                reason,
            )
            self._notify_event(
                "EXIT_ESCALATED",
                {
                    "symbol": bracket.symbol,
                    "bracket_id": bracket.bracket_id,
                    "remaining_qty": bracket.remaining_quantity,
                    "attempts": bracket.exit_attempt_count,
                    "last_error": bracket.last_exit_error,
                    "message": "⚠️ Exit unresolved. Forcing MARKET exit.",
                },
            )
        if not self._exit_force_market_on_escalation:
            return None
        escalation_gen = int(getattr(bracket, "_escalation_generation", 0) or 0) + 1
        bracket._escalation_generation = escalation_gen
        bracket._market_escalation_in_flight = True
        return {
            "bracket": bracket,
            "bracket_id": bracket.bracket_id,
            "entry_order_id": bracket.entry_order_id,
            "trade_lifecycle_id": bracket.trade_lifecycle_id or bracket.entry_order_id,
            "symbol": normalize_symbol(bracket.symbol),
            "side": "SELL" if bracket.side == "BUY" else "BUY",
            "bracket_side": bracket.side,
            "product": str(getattr(bracket, "product", "MIS") or "MIS").strip().upper(),
            "qty": int(bracket.remaining_quantity or 0),
            "stuck_order_id": bracket.exit_order_id or bracket.pending_exit_order_id,
            "escalation_gen": escalation_gen,
        }

    def _dispatch_reserved_exit_escalation(self, plan: Mapping[str, Any]) -> None:
        """Execute reserved cancel/verify/flatten sequence strictly outside _lock."""
        bracket: BracketState = plan["bracket"]
        bracket_id = str(plan["bracket_id"])
        symbol = str(plan["symbol"])
        side = str(plan["side"])
        bracket_side = str(plan["bracket_side"])
        product = str(plan["product"])
        qty = int(plan["qty"])
        stuck_order_id = plan["stuck_order_id"]
        escalation_gen = int(plan["escalation_gen"])
        submitted_order_id: str | None = None
        mark_fired = False

        try:
            if stuck_order_id:
                try:
                    self.order_manager.cancel_order(str(stuck_order_id))
                except Exception as exc:  # noqa: BLE001 - retain existing stop identity
                    LOGGER.error(
                        "EXIT_ESCALATION_CANCEL_FAILED bracket_id=%s order_id=%s error=%s",
                        bracket_id,
                        stuck_order_id,
                        exc,
                    )
                try:
                    status = self._get_broker_order_status(str(stuck_order_id))
                    status_text = str((status or {}).get("status") or "").strip().upper()
                except Exception as exc:  # noqa: BLE001 - unknown is not cancellation
                    LOGGER.error(
                        "EXIT_ESCALATION_CANCEL_STATUS_UNKNOWN bracket_id=%s order_id=%s error=%s",
                        bracket_id,
                        stuck_order_id,
                        exc,
                    )
                    status_text = "UNKNOWN"
                if status_text not in _CANCELLED_STATUSES:
                    LOGGER.critical(
                        "EXIT_ESCALATION_REPLACEMENT_BLOCKED bracket_id=%s order_id=%s status=%s reason=cancel_unconfirmed",
                        bracket_id,
                        stuck_order_id,
                        status_text or "UNKNOWN",
                    )
                    return
                LOGGER.warning(
                    "EXIT_ESCALATION_CANCELLED_STUCK_ORDER bracket_id=%s order_id=%s",
                    bracket_id,
                    stuck_order_id,
                )

            try:
                snapshot = self._authoritative_position_snapshot()
                target_rows = [row for row in snapshot.rows if row.symbol == symbol]
                has_product_labels = bool(target_rows) and all(
                    str(row.raw.get("product") or "").strip() for row in target_rows
                )
                snapshot_product = (
                    product
                    if (self._is_live_execution() or has_product_labels)
                    else None
                )
                signed_qty = int(
                    snapshot.quantity_for(symbol, product=snapshot_product)
                )
            except Exception as exc:  # noqa: BLE001 - unknown is not a quantity
                LOGGER.critical(
                    "EXIT_ESCALATION_RESIDUAL_UNVERIFIED bracket_id=%s symbol=%s "
                    "reason=broker_positions_unavailable error_type=%s",
                    bracket_id,
                    symbol,
                    type(exc).__name__,
                )
                return
            if signed_qty == 0:
                mark_fired = True
                self._reconcile_exit_state(
                    bracket, requested_by="escalation_cancelled_flat"
                )
                return
            direction_matches = (
                signed_qty > 0 if bracket_side == "BUY" else signed_qty < 0
            )
            residual_qty = abs(signed_qty)
            if not direction_matches or residual_qty > qty:
                LOGGER.critical(
                    "EXIT_ESCALATION_RESIDUAL_MISMATCH bracket_id=%s symbol=%s "
                    "broker_signed_qty=%s bracket_qty=%s expected_side=%s",
                    bracket_id,
                    symbol,
                    signed_qty,
                    qty,
                    side,
                )
                return
            with self._lock:
                current_gen = int(getattr(bracket, "_escalation_generation", 0) or 0)
                if current_gen != escalation_gen:
                    current_exit_id = (
                        bracket.exit_order_id or bracket.pending_exit_order_id
                    )
                    if current_exit_id and current_exit_id != stuck_order_id:
                        LOGGER.warning(
                            "EXIT_ESCALATION_SUPERSEDED_BEFORE_SUBMIT bracket_id=%s "
                            "reserved_gen=%s current_gen=%s active_exit=%s",
                            bracket_id,
                            escalation_gen,
                            current_gen,
                            current_exit_id,
                        )
                        return
                bracket.remaining_quantity = residual_qty
                bracket.exit_order_id = None
                bracket.pending_exit_order_id = None
            if not symbol or residual_qty <= 0:
                return
            try:
                order_id = self.order_manager.place_order(
                    symbol=symbol,
                    side=side,
                    quantity=residual_qty,
                    order_type="MARKET",
                    tag=f"EXIT_MKT_{bracket_id[:8]}",
                    check_risk=False,
                    product=product,
                    intent="EXIT",
                    linked_entry_order_id=plan["entry_order_id"],
                    trade_lifecycle_id=plan["trade_lifecycle_id"],
                    bracket_id=bracket_id,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.critical(
                    "EXIT_ESCALATION_MARKET_EXIT_FAILED bracket_id=%s symbol=%s error=%s",
                    bracket_id,
                    symbol,
                    exc,
                )
                return
            if order_id:
                submitted_order_id = str(order_id)
                mark_fired = True
                LOGGER.critical(
                    "EXIT_ESCALATION_MARKET_EXIT_SENT bracket_id=%s symbol=%s order_id=%s qty=%s",
                    bracket_id,
                    symbol,
                    submitted_order_id,
                    residual_qty,
                )
            else:
                LOGGER.critical(
                    "EXIT_ESCALATION_MARKET_EXIT_NO_ORDER_ID bracket_id=%s symbol=%s",
                    bracket_id,
                    symbol,
                )
        except Exception as exc:  # noqa: BLE001 - never let escalation raise
            LOGGER.error(
                "EXIT_ESCALATION_DISPATCH_FAILED bracket_id=%s error=%s",
                bracket_id,
                exc,
            )
        finally:
            with self._lock:
                # Always persist broker-acknowledged execution ID even if the
                # local generation moved while broker I/O was in flight.
                if submitted_order_id:
                    bracket.exit_order_id = submitted_order_id
                    bracket.pending_exit_order_id = submitted_order_id
                if mark_fired:
                    bracket._market_escalation_fired = True
                if (
                    int(getattr(bracket, "_escalation_generation", 0) or 0)
                    == escalation_gen
                    or submitted_order_id
                ):
                    bracket._market_escalation_in_flight = False

    def _escalate_exit_locked(self, bracket: BracketState, reason: str) -> None:
        with self._lock:
            plan = self._reserve_exit_escalation_locked(bracket, reason)
        if plan is not None:
            self._dispatch_reserved_exit_escalation(plan)

    def on_tick_event(self, tick: dict[str, Any]) -> None:
        """Args: tick; Returns: none; Raises: none."""
        try:
            symbol = str(tick.get("symbol") or "")
            ltp = tick.get("last_price") or tick.get("ltp")
            if (
                not symbol
                or not isinstance(ltp, (int, float))
                or isinstance(ltp, bool)
                or not math.isfinite(float(ltp))
                or ltp <= 0
            ):
                return
            exchange_ts = tick_exchange_epoch(tick)
            self._capture_exit_quote(normalize_symbol(symbol), tick)
            self.on_tick(symbol, float(ltp), exchange_ts, tick=tick)
        except Exception as e:
            LOGGER.error("Failure in BracketManager.on_tick_event: %s", e)

    @property
    def active_brackets(self) -> Dict[str, BracketState]:
        """Return symbol-indexed active bracket map for recovery hooks."""
        with self._lock:
            return {b.symbol: b for b in self._brackets.values() if b.active}

    def _process_trailing_logic(self, bracket: BracketState, ltp: float) -> None:
        """Updates High/Low marks and adjusts SL if Trailing is enabled."""

        # A. Update Water Marks
        if bracket.side == "BUY":
            if ltp > bracket.highest_ltp:
                bracket.highest_ltp = ltp
        else:  # SELL
            if ltp < bracket.lowest_ltp:
                bracket.lowest_ltp = ltp

        # B. Single trailing authority.
        self._apply_trailing_math(bracket)

    def _apply_trailing_math(self, bracket: BracketState) -> bool:
        """Apply adaptive trailing rules for the bracket.

        SYNC CONTRACT: this is the FALLBACK trailing path (runs only when the
        the single trailing authority for virtual brackets. It must uphold
        the invariants of the canonical authority
        HardenedBracketManager._virtual_modify_sl — under-lock compare-and-set,
        monotonic per side (BUY only raises, SELL only lowers), tick rounding,
        and BRACKET_TRAIL_UPDATE notify. Any change to either implementation
        must be mirrored in the other. Verified end-to-end by
        test_bracket_lifecycle_trailing_and_exits_on_live_class.

        Args:
            bracket: Active bracket state with the latest LTP snapshot.

        Returns:
            True when one committed trailing state mutation occurred.

        Raises:
            None.
        """
        if not bracket.trailing_enabled:
            return False
        if (
            not bracket.active
            or not bracket.entry_confirmed
            or bracket.entry_status != "ACTIVE"
        ):
            return False

        ltp = bracket.last_ltp
        if not ltp or ltp <= 0:
            return False

        entry = bracket.entry_price
        if entry <= 0:
            return False
        ltp, high_water = self._trailing_executable_state(bracket, float(ltp))

        current_sl = bracket.sl_trigger_price

        # Get ATR for trailing calculations.
        atr = self._get_current_atr(bracket.symbol)
        if atr <= 0:
            if not bracket._atr_warning_logged:
                LOGGER.warning(
                    "ATR unavailable — trailing fallback for %s",
                    bracket.symbol,
                    extra={"event": "trailing_atr_missing", "symbol": bracket.symbol},
                )
                bracket._atr_warning_logged = True
            # CRITICAL FIX: Use 2% of entry_price as ATR fallback.
            # NEVER use stop_loss_price (e.g. ₹120) as ATR — that causes
            # Tier 3/4 to compute: high_water - (120 * 1.5) = negative SL,
            # which disables the stop-loss entirely → unlimited loss exposure.
            atr = bracket.entry_price * 0.02 if bracket.entry_price > 0 else 1.0

        # Calculate profit metrics from executable price; LTP watermarks remain
        # informational and are not allowed to tighten live protection.
        if bracket.side == "BUY":
            profit_pct = ((ltp - entry) / entry) * 100
            profit_points = ltp - entry
        else:
            profit_pct = ((entry - ltp) / entry) * 100
            profit_points = entry - ltp

        # Calculate new SL based on tiered system
        new_sl = self._calculate_tiered_trailing_sl(
            bracket=bracket,
            ltp=ltp,
            profit_pct=profit_pct,
            high_water=high_water,
            atr=atr,
        )

        if new_sl is None:
            return False

        new_sl = self._apply_min_profit_floor(
            bracket,
            new_sl,
            ltp,
            high_water=high_water,
        )
        if new_sl is None:
            return False

        # Apply the new SL (only if it improves protection).
        # FIX: re-read current_sl INSIDE the lock — the watchdog thread can modify
        # sl_trigger_price between our stale read above and this write. Using the
        # stale value could write a LOWER SL than what the watchdog already set,
        # making protection WORSE on a trailing update.
        trail_changed = False
        with self._lock:
            if bracket.side == "BUY":
                current_sl = bracket.sl_trigger_price  # authoritative read under lock
                rounded_sl = _round_to_tick(new_sl)
                if self._is_trail_candidate_allowed(bracket, rounded_sl, ltp):
                    old_sl = bracket.sl_trigger_price
                    bracket.sl_trigger_price = rounded_sl
                    bracket.updated_at = time.time()
                    bracket.last_trail_price = ltp
                    bracket.trail_revision += 1

                    LOGGER.debug(
                        f"📈 TRAIL UPDATE {bracket.symbol}: "
                        f"SL {old_sl:.2f} → {new_sl:.2f} | "
                        f"Profit: {profit_pct:.1f}% | LTP: {ltp:.2f}"
                    )
                    LOGGER.debug(
                        "TRAILING_SL_UPDATED symbol=%s old_sl=%s new_sl=%s reason=protective_move",
                        bracket.symbol,
                        round(old_sl, 2),
                        round(bracket.sl_trigger_price, 2),
                    )
                    if self._should_notify_trail(
                        bracket.entry_order_id, bracket.sl_trigger_price, old_sl
                    ):
                        self._notify_event(
                            "BRACKET_TRAIL_UPDATED",
                            {
                                "symbol": bracket.symbol,
                                "side": bracket.side,
                                "sl": round(bracket.sl_trigger_price, 2),
                                "ltp": round(ltp, 2),
                                "profit_pct": round(profit_pct, 2),
                            },
                        )
                    self._log_bracket_event(
                        "TRAIL_UPDATED",
                        bracket,
                        meta={
                            "old_sl": old_sl,
                            "new_sl": bracket.sl_trigger_price,
                            "ltp": ltp,
                            "trail_revision": bracket.trail_revision,
                            "source": "fallback_trailing",
                        },
                    )
                    self.save_state()
                    trail_changed = True
            else:  # SELL
                current_sl = bracket.sl_trigger_price  # authoritative read under lock
                rounded_sl = _round_to_tick(new_sl)
                if self._is_trail_candidate_allowed(bracket, rounded_sl, ltp):
                    old_sl = bracket.sl_trigger_price
                    bracket.sl_trigger_price = rounded_sl
                    bracket.updated_at = time.time()
                    bracket.last_trail_price = ltp
                    bracket.trail_revision += 1

                    LOGGER.debug(
                        f"📉 TRAIL UPDATE {bracket.symbol}: "
                        f"SL {old_sl:.2f} → {new_sl:.2f} | "
                        f"Profit: {profit_pct:.1f}% | LTP: {ltp:.2f}"
                    )
                    LOGGER.debug(
                        "TRAILING_SL_UPDATED symbol=%s old_sl=%s new_sl=%s reason=protective_move",
                        bracket.symbol,
                        round(old_sl, 2),
                        round(bracket.sl_trigger_price, 2),
                    )
                    if self._should_notify_trail(
                        bracket.entry_order_id, bracket.sl_trigger_price, old_sl
                    ):
                        self._notify_event(
                            "BRACKET_TRAIL_UPDATED",
                            {
                                "symbol": bracket.symbol,
                                "side": bracket.side,
                                "sl": round(bracket.sl_trigger_price, 2),
                                "ltp": round(ltp, 2),
                                "profit_pct": round(profit_pct, 2),
                            },
                        )
                    self._log_bracket_event(
                        "TRAIL_UPDATED",
                        bracket,
                        meta={
                            "old_sl": old_sl,
                            "new_sl": bracket.sl_trigger_price,
                            "ltp": ltp,
                            "trail_revision": bracket.trail_revision,
                            "source": "fallback_trailing",
                        },
                    )
                    self.save_state()
                    trail_changed = True
        if trail_changed:
            self._sync_exchange_protective_stop(bracket)
        return trail_changed

    def _breakeven_cost_per_unit(self, bracket: BracketState) -> float:
        """Round-trip cost of this position expressed in premium points/unit."""
        entry = float(bracket.entry_price or 0.0)
        qty = int(bracket.quantity or 0)
        if entry <= 0 or qty <= 0 or estimate_round_trip_cost is None:
            return 0.0
        try:
            costs = estimate_round_trip_cost(
                entry_price=entry, exit_price=entry, quantity=abs(qty)
            )
            cost = float(costs.cost_per_unit)
        except Exception:  # noqa: BLE001 - cost model must never break trailing
            return 0.0
        if not math.isfinite(cost) or cost <= 0:
            return 0.0
        # Never let an implausible cost estimate swallow the whole stop band.
        return min(cost, entry * 0.02)

    def _range_vwap_underlying_exit_action(
        self, bracket: BracketState, ltp: float
    ) -> dict[str, Any] | None:
        """Exit a verified VWAP pilot when its frozen futures thesis resolves.

        Read only the existing active-futures cache; never query the broker
        synchronously on the protective exit path. An absent, rotated or stale
        futures quote cannot veto the ordinary option stop/target/time stop.
        """
        proof = bracket.trade_provenance or {}
        if (
            proof.get("setup_name") != "session_vwap_reentry_live"
            or bracket.side != "BUY"
            or bracket.remaining_quantity <= 0
        ):
            return None
        source = self._market_data
        # DataHub is the runtime facade; its existing cached-only resolver
        # is named get_active_futures_symbol. Keep direct-MDM compatibility.
        active = getattr(source, "get_active_futures_symbol", None)
        if not callable(active):
            active = getattr(source, "get_active_nifty_future_symbol_cached", None)
        if not callable(active):
            active = getattr(
                getattr(source, "_mdm", None),
                "get_active_nifty_future_symbol_cached",
                None,
            )
        cached_ltp = getattr(source, "get_cached_ltp", None)
        if not callable(active) or not callable(cached_ltp):
            return None
        # This independent age signal is optional; the canonical cached_ltp
        # max_age_seconds check below is mandatory even when it is absent.
        age_getter = getattr(source, "time_since_last_tick", None)
        if not callable(age_getter):
            age_getter = getattr(
                getattr(source, "_mdm", None), "time_since_last_tick", None
            )
        symbol = str(proof.get("range_futures_contract") or "")
        side = str(proof.get("range_futures_side") or "").upper()
        if not symbol or side not in {"CE", "PE"}:
            return None
        try:
            if normalize_symbol(active()) != normalize_symbol(symbol):
                return None
            target = float(proof["range_futures_target"])
            invalidation = float(proof["range_futures_invalidation"])
            if callable(age_getter):
                age = float(age_getter(symbol))
                if not math.isfinite(age) or not 0 <= age <= 2.0:
                    return None
            future_price = cached_ltp(
                symbol, max_age_seconds=2.0, require_ws=False
            )
            current = float(future_price)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            return None
        if (
            not all(math.isfinite(v) and v > 0 for v in (target, invalidation, current))
            or (side == "CE" and invalidation >= target)
            or (side == "PE" and target >= invalidation)
        ):
            return None
        at_target = current >= target if side == "CE" else current <= target
        at_stop = current <= invalidation if side == "CE" else current >= invalidation
        if not at_target and not at_stop:
            return None
        return {
            "decision": (
                BracketTickDecision.EXIT_STOP.value
                if at_stop else BracketTickDecision.EXIT_TARGET.value
            ),
            "type": "SL" if at_stop else "FINAL_TP",
            "price": ltp,
            "qty": bracket.remaining_quantity,
            "reason": (
                "HARD_SL_BREACH RANGE_VWAP_FUTURES_INVALIDATION"
                if at_stop else "RANGE_VWAP_FUTURES_TARGET"
            ),
            "trigger_price_source": "active_future_cached_ltp",
        }

    def _time_stop_action(
        self, bracket: BracketState, ltp: float
    ) -> dict[str, Any] | None:
        """Flatten a stalled position before theta erodes it.

        A long option that reaches neither stop nor target still loses extrinsic
        value every minute, so "wait and see" is a negative-expectancy default.
        The trade is closed once it has been held past LIFECYCLE_TIME_STOP_MIN
        without ever reaching TIME_STOP_MIN_PROGRESS_R of its initial risk.
        """
        if bracket.remaining_quantity <= 0:
            return None
        opened_at = float(bracket.entry_fill_ts or 0.0)
        if opened_at <= 0:
            return None
        held = time.time() - opened_at
        # The explicit Range VWAP maximum is independent of the shared
        # stalled-position time-stop, which operators may disable or lengthen.
        # A VWAP mean-reversion trade is a time-limited thesis. Reuse this
        # canonical reduce-only exit path even when it briefly reached +0.5R,
        # instead of holding past the decay window used to price its entry.
        provenance = bracket.trade_provenance or {}
        if provenance.get("setup_name") == "session_vwap_reentry_live":
            try:
                max_minutes = float(provenance["range_option_hold_minutes"])
            except (KeyError, TypeError, ValueError, OverflowError):
                max_minutes = 0.0
            if math.isfinite(max_minutes) and 5.0 <= max_minutes <= 30.0:
                if held >= max_minutes * 60.0:
                    return {
                        "decision": BracketTickDecision.EXIT_STOP.value,
                        "type": "TIME_STOP",
                        "price": ltp,
                        "qty": bracket.remaining_quantity,
                        "reason": f"RANGE_VWAP_MAX_HOLD held={int(held)}s",
                    }
        if self._time_stop_seconds <= 0 or held < self._time_stop_seconds:
            return None
        entry = float(bracket.entry_price or 0.0)
        initial_sl = float(bracket.initial_sl_trigger_price or bracket.sl_trigger_price or 0.0)
        initial_risk = abs(entry - initial_sl)
        if entry <= 0 or initial_risk <= 0:
            return None
        if bracket.side == "BUY":
            mfe = float(bracket.highest_ltp or entry) - entry
        else:
            mfe = entry - float(bracket.lowest_ltp or entry)
        if (mfe / initial_risk) >= self._time_stop_min_progress_r:
            return None
        return {
            "decision": BracketTickDecision.EXIT_STOP.value,
            "type": "TIME_STOP",
            "price": ltp,
            "qty": bracket.remaining_quantity,
            "reason": (
                f"TIME_STOP held={int(held)}s progress={mfe / initial_risk:.2f}R"
            ),
        }

    def _min_locked_profit_r(self) -> float:
        """Post-activation net-profit floor, in units of initial risk."""
        cached = getattr(self, "_trail_min_locked_profit_r", None)
        if cached is None:
            cached = max(
                0.0, parse_float_env(os.getenv("TRAIL_MIN_LOCKED_PROFIT_R"), 0.10)
            )
            self._trail_min_locked_profit_r = cached
        return float(cached)

    def _apply_min_profit_floor(
        self,
        bracket: BracketState,
        candidate: float,
        ltp: float,
        *,
        high_water: float | None = None,
    ) -> float | None:
        """Raise a trail candidate to clear costs plus a minimum locked profit.

        Activation is owned by the best executable excursion already achieved,
        not by the current retraced price. Once executable MFE crosses the
        activation threshold, later pullbacks must not make the lifecycle
        "forget" that trailing was activated. Returns None when the floor cannot
        be placed with room below price (it would be a hair-trigger).
        """
        entry = float(bracket.entry_price or 0.0)
        initial_sl = float(
            bracket.initial_sl_trigger_price or bracket.sl_trigger_price or 0.0
        )
        initial_risk = abs(entry - initial_sl)
        if entry <= 0 or initial_risk <= 0:
            return candidate

        watermark = float(high_water) if high_water is not None else float(ltp)
        if bracket.side == "BUY":
            mfe_points = max(0.0, watermark - entry)
        else:
            mfe_points = max(0.0, entry - watermark)
        mfe_r = mfe_points / initial_risk
        if mfe_r < self._trail_activation_r(bracket):
            return candidate

        cost = self._breakeven_cost_per_unit(bracket)
        # The activation threshold owns the first positive-profit lock as well:
        # keeping a second hard-coded 0.75R threshold makes a configured 0.60R
        # activation silently behave like cost-only breakeven until 0.75R.
        locked_r = self._min_locked_profit_r()
        locked = cost + (initial_risk * locked_r)
        room = max(cost, 0.05)
        if bracket.side == "BUY":
            proposed = max(float(candidate), entry + locked)
            if proposed < (ltp - room):
                return proposed
            breakeven = max(float(candidate), entry + cost)
            return None if breakeven >= (ltp - room) else breakeven
        proposed = min(float(candidate), entry - locked)
        if proposed > (ltp + room):
            return proposed
        breakeven = min(float(candidate), entry - cost)
        return None if breakeven <= (ltp + room) else breakeven

    def _calculate_tiered_trailing_sl(
        self,
        bracket: BracketState,
        ltp: float,
        profit_pct: float,
        high_water: float,
        atr: float,
    ) -> float | None:
        """
        Calculate trailing SL using tiered protection system.

        TIERS:
        - Tier 0 (< 1%): No trailing, use original SL
        - Tier 1 (1-2%): Lock breakeven
        - Tier 2 (2-4%): Protect 40% of profit
        - Tier 3 (4-6%): Protect 50% of profit + ATR trail
        - Tier 4 (> 6%): Protect 60% of profit + tight ATR trail
        """
        entry = bracket.entry_price
        current_sl = bracket.sl_trigger_price
        initial_sl = float(bracket.initial_sl_trigger_price or current_sl or 0.0)
        initial_risk = abs(entry - initial_sl)
        if bracket.side == "BUY":
            mfe = float(high_water or ltp or entry) - entry
        else:
            mfe = entry - float(high_water or ltp or entry)
        activation_r = self._trail_activation_r(bracket)

        # Use instance-cached thresholds (set at __init__) — not os.getenv on every tick.
        # Canonical metric is achieved executable MFE in R. Using current open
        # profit here made trailing activation/tier selection regress after a
        # pullback even though the executable watermark had already advanced.
        if initial_risk > 0:
            tier_metric = max(0.0, mfe) / initial_risk
            tier1_threshold = activation_r
            tier2_threshold = self._trail_tier2_r
            tier3_threshold = self._trail_tier3_r
            tier4_threshold = self._trail_tier4_r
        else:
            tier_metric = profit_pct
            tier1_threshold = self._trail_tier1_pct
            tier2_threshold = self._trail_tier2_pct
            tier3_threshold = self._trail_tier3_pct
            tier4_threshold = self._trail_tier4_pct

        # ═══════════════════════════════════════════════════════════
        # TIER 0: NO PROFIT (< 1%) - Use original SL
        # ═══════════════════════════════════════════════════════════
        if tier_metric < tier1_threshold:
            return None  # No change

        # ═══════════════════════════════════════════════════════════
        # TIER 1: SMALL PROFIT (1-2%) - BREAKEVEN LOCK
        # ═══════════════════════════════════════════════════════════
        if tier1_threshold <= tier_metric < tier2_threshold:
            # Lock at TRUE breakeven: exiting at the entry premium is a loss of
            # the full round-trip cost, so the stop is offset by that cost.
            cost = self._breakeven_cost_per_unit(bracket)
            if bracket.side == "BUY":
                level = entry + cost
                if level > current_sl and level <= ltp - cost:
                    LOGGER.debug(f"🔒 Tier 1: Cost-adjusted breakeven at {level:.2f}")
                    return level
            else:
                level = entry - cost
                if level < current_sl and level >= ltp + cost:
                    LOGGER.debug(f"🔒 Tier 1: Cost-adjusted breakeven at {level:.2f}")
                    return level
            return None

        # ═══════════════════════════════════════════════════════════
        # TIER 2: MODERATE PROFIT (2-4%) - PROTECT 40%
        # ═══════════════════════════════════════════════════════════
        if tier2_threshold <= tier_metric < tier3_threshold:
            protection_pct = 0.40

            if bracket.side == "BUY":
                profit_amount = high_water - entry
                protected_sl = entry + (profit_amount * protection_pct)
                LOGGER.debug(f"🛡️ Tier 2: 40% protection at {protected_sl:.2f}")
                return protected_sl
            else:
                profit_amount = entry - high_water
                protected_sl = entry - (profit_amount * protection_pct)
                LOGGER.debug(f"🛡️ Tier 2: 40% protection at {protected_sl:.2f}")
                return protected_sl

        # ═══════════════════════════════════════════════════════════
        # TIER 3: GOOD PROFIT (4-6%) - PROTECT 50% + ATR TRAIL
        # ═══════════════════════════════════════════════════════════
        if tier3_threshold <= tier_metric < tier4_threshold:
            protection_pct = 0.50

            # Calculate momentum-adjusted ATR multiplier
            momentum = self._calculate_momentum(bracket.symbol)
            atr_mult = self._get_momentum_adjusted_atr_mult(momentum, base_mult=1.5)

            if bracket.side == "BUY":
                # Minimum: 50% profit protection
                profit_amount = high_water - entry
                min_sl = entry + (profit_amount * protection_pct)

                # ATR trail from high water
                if atr > 0:
                    atr_sl = high_water - (atr * atr_mult)
                    # Use whichever is HIGHER (more protective)
                    protected_sl = max(min_sl, atr_sl)
                else:
                    protected_sl = min_sl

                LOGGER.debug(f"📊 Tier 3: 50% + ATR trail at {protected_sl:.2f}")
                return protected_sl
            else:
                profit_amount = entry - high_water
                min_sl = entry - (profit_amount * protection_pct)

                if atr > 0:
                    atr_sl = high_water + (atr * atr_mult)
                    protected_sl = min(min_sl, atr_sl)
                else:
                    protected_sl = min_sl

                LOGGER.debug(f"📊 Tier 3: 50% + ATR trail at {protected_sl:.2f}")
                return protected_sl

        # ═══════════════════════════════════════════════════════════
        # TIER 4: EXCELLENT PROFIT (> 6%) - PROTECT 60% + TIGHT TRAIL
        # ═══════════════════════════════════════════════════════════
        if tier_metric >= tier4_threshold:
            protection_pct = 0.60

            # Tighter ATR multiplier for big winners
            momentum = self._calculate_momentum(bracket.symbol)
            atr_mult = self._get_momentum_adjusted_atr_mult(momentum, base_mult=1.0)

            if bracket.side == "BUY":
                profit_amount = high_water - entry
                min_sl = entry + (profit_amount * protection_pct)

                if atr > 0:
                    atr_sl = high_water - (atr * atr_mult)
                    protected_sl = max(min_sl, atr_sl)
                else:
                    protected_sl = min_sl

                LOGGER.info(f"🏆 Tier 4: 60% + tight trail at {protected_sl:.2f}")
                return protected_sl
            else:
                profit_amount = entry - high_water
                min_sl = entry - (profit_amount * protection_pct)

                if atr > 0:
                    atr_sl = high_water + (atr * atr_mult)
                    protected_sl = min(min_sl, atr_sl)
                else:
                    protected_sl = min_sl

                LOGGER.info(f"🏆 Tier 4: 60% + tight trail at {protected_sl:.2f}")
                return protected_sl

        return None

    def _get_current_atr(self, symbol: str) -> float:
        """Return current ATR, falling back to the validated local cache."""
        if self._atr_provider:
            try:
                atr_value = None
                if hasattr(self._atr_provider, "get_current_atr"):
                    atr_value = self._atr_provider.get_current_atr(symbol)
                elif hasattr(self._atr_provider, "get_atr"):
                    snapshot = self._atr_provider.get_atr(symbol)
                    atr_value = getattr(snapshot, "value", snapshot)
                if atr_value is not None:
                    candidate = float(atr_value)
                    if math.isfinite(candidate) and candidate > 0:
                        return candidate
            except Exception as exc:  # noqa: BLE001 - hot path must retain SL/TP checks
                self._log_throttled(
                    "warning",
                    f"atr_provider_failure_{symbol}",
                    30.0,
                    "ATR_PROVIDER_FAILED_USING_CACHE symbol=%s error_type=%s error=%s",
                    symbol,
                    type(exc).__name__,
                    exc,
                )

        atr_raw = self._current_atr.get(symbol, 0.0)
        if isinstance(atr_raw, Mapping):
            atr_raw = atr_raw.get("value", 0.0)
        try:
            atr_value = float(atr_raw or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return atr_value if math.isfinite(atr_value) and atr_value > 0 else 0.0

    def _calculate_momentum(self, symbol: str) -> float:
        """
        Calculate price momentum from recent ticks.
        Returns: Momentum as percentage change (positive = up, negative = down)
        """
        # Use last_ltp changes if available
        # This is a simplified momentum calculation
        # For production, you might want to track a deque of recent prices

        # Check if we have historical tick data
        if hasattr(self, "_recent_ticks") and symbol in self._recent_ticks:
            ticks = self._recent_ticks[symbol]
            if len(ticks) >= 5:
                first = ticks[-5]
                last = ticks[-1]
                if first > 0:
                    return ((last - first) / first) * 100

        # Fallback: use bracket's high/low water marks
        bracket = None
        with self._lock:
            for b in self._brackets.values():
                if b.symbol == symbol and b.active:
                    bracket = b
                    break

        if bracket:
            ltp = bracket.last_ltp
            entry = bracket.entry_price
            if entry > 0 and ltp > 0:
                # Simple momentum: current move from entry
                return ((ltp - entry) / entry) * 100

        return 0.0

    def _get_momentum_adjusted_atr_mult(
        self, momentum: float, base_mult: float
    ) -> float:
        """
        Adjust ATR multiplier based on momentum.

        Strong momentum = wider trail (avoid whipsaws in fast breakouts)
        Weak momentum = tighter trail (lock profits in chop)
        """
        abs_momentum = abs(momentum)

        if abs_momentum > 1.0:
            # Very strong momentum: give it room to breathe
            return base_mult * 1.3
        elif abs_momentum > 0.5:
            # Strong momentum: slightly wider
            return base_mult * 1.1
        elif abs_momentum > 0.2:
            # Moderate momentum: standard
            return base_mult
        else:
            # Weak/choppy: tighten the trail to lock in whatever profit exists
            return base_mult * 0.8

    def _check_stop_loss(self, bracket: BracketState, ltp: float) -> bool:
        """Returns True if SL hit and exit fired (Safe against 0.0)."""
        triggered = False
        reason = ""

        # 🛑 SAFETY: Ignore if SL is 0.0 (Disabled/Unset)
        if bracket.sl_trigger_price <= 0:
            return False

        if bracket.side == "BUY":
            if ltp <= bracket.sl_trigger_price:
                triggered = True
                reason = f"SL Hit ({ltp} <= {bracket.sl_trigger_price:.2f})"
        else:  # SELL
            if ltp >= bracket.sl_trigger_price:
                triggered = True
                reason = f"SL Hit ({ltp} >= {bracket.sl_trigger_price:.2f})"

        if triggered:
            LOGGER.warning(f"🛑 STOP LOSS TRIGGERED for {bracket.symbol} | {reason}")
            # Exit full remaining quantity
            result = self._execute_exit(
                bracket, bracket.remaining_quantity, reason, is_partial=False
            )
            return result.confirmed
        return False

    def _check_partial_targets(self, bracket: BracketState, ltp: float) -> None:
        """Checks TP1/Intermediate levels."""
        for target in bracket.tp_levels:
            if target.executed:
                continue

            triggered = False
            if bracket.side == "BUY":
                if ltp >= target.price:
                    triggered = True
            else:  # SELL
                if ltp <= target.price:
                    triggered = True

            if triggered:
                reason = f"{target.name} Hit ({ltp})"
                qty_to_close = min(target.quantity, bracket.remaining_quantity)

                # Execute Partial
                success = self._execute_exit(
                    bracket, qty_to_close, reason, is_partial=True
                ).confirmed

                if success:
                    target.executed = True
                    # AUTO-ADJUST: Move SL to Breakeven after TP1
                    if target.name == "TP1":
                        self._move_sl_to_breakeven(bracket)

    def _check_final_target(self, bracket: BracketState, ltp: float) -> None:
        """Checks Final TP (Safe against 0.0)."""
        # 🛑 SAFETY: Ignore if TP is 0.0 (Disabled/Unset)
        if bracket.tp_trigger_price <= 0:
            return

        triggered = False
        if bracket.side == "BUY":
            if ltp >= bracket.tp_trigger_price:
                triggered = True
        else:  # SELL
            if ltp <= bracket.tp_trigger_price:
                triggered = True

        if triggered:
            reason = f"FINAL TP Hit ({ltp})"
            self._execute_exit(
                bracket, bracket.remaining_quantity, reason, is_partial=False
            )

    def _move_sl_to_breakeven(self, bracket: BracketState) -> None:
        """Move the protective stop to entry and journal only a real ratchet."""
        old_sl = float(bracket.sl_trigger_price or 0.0)
        with self._lock:
            if bracket.side == "BUY":
                if bracket.entry_price > bracket.sl_trigger_price:
                    bracket.sl_trigger_price = bracket.entry_price
                    LOGGER.info(
                        f"🔒 {bracket.symbol}: SL Moved to Breakeven ({bracket.entry_price})"
                    )
            elif bracket.entry_price < bracket.sl_trigger_price:
                bracket.sl_trigger_price = bracket.entry_price
                LOGGER.info(
                    f"🔒 {bracket.symbol}: SL Moved to Breakeven ({bracket.entry_price})"
                )
        if float(bracket.sl_trigger_price or 0.0) != old_sl:
            bracket.trail_revision += 1
            self._log_bracket_event(
                "TRAIL_UPDATED",
                bracket,
                meta={
                    "old_sl": old_sl,
                    "new_sl": float(bracket.sl_trigger_price or 0.0),
                    "ltp": float(bracket.last_ltp or 0.0),
                    "trail_revision": int(bracket.trail_revision or 0),
                    "source": "breakeven",
                },
            )
            self.save_state()
            self._sync_exchange_protective_stop(bracket)

    def _extract_exit_quote(
        self, symbol: str
    ) -> tuple[float | None, float | None, float | None]:
        source = self._market_data
        quote: Any = None
        for name in ("get_quote", "get_latest_tick", "get_tick", "get_ltp_snapshot"):
            getter = getattr(source, name, None) if source is not None else None
            if not callable(getter):
                continue
            try:
                quote = getter(symbol)
                if quote:
                    break
            except TypeError:
                try:
                    quote = getter(symbol, allow_pull=False)
                    if quote:
                        break
                except Exception:
                    continue
            except Exception:
                continue
        if quote is None:
            return None, None, None
        if not isinstance(quote, Mapping):
            quote = getattr(quote, "__dict__", {}) or {}

        def _num(*keys: str) -> float | None:
            for key in keys:
                try:
                    value = float(quote.get(key) or 0.0)
                except (TypeError, ValueError, AttributeError):
                    continue
                if value > 0:
                    return value
            return None

        return (
            _num("bid", "best_bid"),
            _num("ask", "best_ask"),
            _num("ltp", "last_price", "last_traded_price"),
        )

    def _is_protective_exit_reason(self, reason: str) -> bool:
        upper = str(reason or "").upper()
        return any(token in upper for token in _PROTECTIVE_EXIT_REASON_TOKENS)

    def _price_exit_order(
        self,
        *,
        bracket: BracketState | None,
        symbol: str,
        side: str,
        reason: str,
        preferred_order_type: str,
        qty: int,
    ) -> tuple[str, float | None, dict[str, Any]]:
        mode = str(preferred_order_type or "LIMIT").upper()
        protective = self._is_protective_exit_reason(reason)
        bid: float | None = None
        ask: float | None = None
        ltp: float | None = None
        fallback = False
        quote_age_ms: float | None = None
        if protective:
            configured = self._exit_protective_order_mode
            mode = (
                "MARKET" if configured not in {"AGGRESSIVE_LIMIT", "LIMIT"} else "LIMIT"
            )
            if mode == "MARKET":
                # Use only an already-captured, fresh WS book for execution
                # evidence. Never make a broker/data call in a hard-stop exit.
                cached = getattr(self, "_exit_quotes", {}).get(symbol)
                if cached is not None:
                    cached_bid, cached_ask, captured_at = cached
                    age_s = time.time() - captured_at
                    if (
                        0.0 <= age_s <= self._exit_quote_max_age
                        and math.isfinite(cached_bid)
                        and math.isfinite(cached_ask)
                        and 0.0 < cached_bid <= cached_ask
                    ):
                        bid, ask = float(cached_bid), float(cached_ask)
                        quote_age_ms = round(age_s * 1000.0, 3)
            if configured == "AGGRESSIVE_LIMIT":
                bid, ask, ltp = self._extract_exit_quote(symbol)
                tick_size = 0.05
                reference = bid if side == "SELL" else ask
                if reference is None and ltp is not None:
                    reference = ltp
                if reference is None:
                    if self._exit_fallback_to_market_on_quote_missing:
                        mode = "MARKET"
                        fallback = True
                    else:
                        return (
                            "LIMIT",
                            None,
                            {
                                "quote_missing": True,
                                "mode": "AGGRESSIVE_LIMIT",
                                "bid": bid,
                                "ask": ask,
                                "ltp": ltp,
                                "fallback": False,
                            },
                        )
                else:
                    tick_buffer = self._exit_marketable_limit_slippage_ticks * tick_size
                    pct_buffer = reference * (
                        self._exit_marketable_limit_max_slippage_pct / 100.0
                    )
                    buffer = min(
                        max(tick_buffer, tick_size),
                        pct_buffer if pct_buffer > 0 else tick_buffer,
                    )
                    raw = reference - buffer if side == "SELL" else reference + buffer
                    return (
                        "LIMIT",
                        _round_to_tick(max(raw, tick_size), tick_size=tick_size),
                        {
                            "mode": "AGGRESSIVE_LIMIT",
                            "bid": bid,
                            "ask": ask,
                            "ltp": ltp,
                            "fallback": False,
                        },
                    )
        elif mode == "LIMIT" and bracket is not None:
            # Profit-target exits (TP/TP1/TP2/trailing-profit) must NOT take the 2%
            # downward concession used for generic limits — that converts a winning
            # TP into a loss (real incident: TP latched, SELL LIMIT priced at
            # ltp*0.98 = 224.35, cancelled, replacement filled at 222.30 => -₹104).
            # Price profit exits at the executable bid (SELL) / ask (BUY) with only a
            # small tick buffer; fall back to LTP minus a tick, never minus 2%.
            reason_upper = str(reason or "").upper()
            is_profit_exit = any(
                tok in reason_upper
                for tok in ("TP", "TAKE_PROFIT", "TRAILING_PROFIT", "TARGET")
            )
            is_time_exit = any(
                tok in reason_upper for tok in ("TIME_STOP", "RANGE_VWAP_MAX_HOLD")
            )
            if is_profit_exit:
                bid, ask, ltp = self._extract_exit_quote(symbol)
                tick_size = 0.05
                reference = bid if side == "SELL" else ask
                if reference is None or reference <= 0:
                    reference = (
                        ltp if (ltp and ltp > 0) else float(bracket.last_ltp or 0.0)
                    )
                if reference and reference > 0:
                    tick_buffer = self._exit_marketable_limit_slippage_ticks * tick_size
                    raw = (
                        reference - tick_buffer
                        if side == "SELL"
                        else reference + tick_buffer
                    )
                    return (
                        "LIMIT",
                        _round_to_tick(max(raw, tick_size), tick_size=tick_size),
                        {
                            "mode": "PROFIT_LIMIT",
                            "bid": bid,
                            "ask": ask,
                            "ltp": ltp,
                            "fallback": False,
                        },
                    )
                # no usable quote -> fall through to MARKET (do not give 2% away)
                mode = "MARKET"
                fallback = True
            elif is_time_exit:
                bid, ask, ltp = self._extract_exit_quote(symbol)
                tick_size = 0.05
                reference = bid if side == "SELL" else ask
                if reference is None or reference <= 0:
                    reference = (
                        ltp if (ltp and ltp > 0) else float(bracket.last_ltp or 0.0)
                    )
                if reference and reference > 0:
                    tick_buffer = self._exit_marketable_limit_slippage_ticks * tick_size
                    pct_buffer = reference * (
                        self._exit_marketable_limit_max_slippage_pct / 100.0
                    )
                    buffer = min(
                        max(tick_buffer, tick_size),
                        pct_buffer if pct_buffer > 0 else tick_buffer,
                    )
                    raw = reference - buffer if side == "SELL" else reference + buffer
                    return (
                        "LIMIT",
                        _round_to_tick(max(raw, tick_size), tick_size=tick_size),
                        {
                            "mode": "TIME_STOP_LIMIT",
                            "bid": bid,
                            "ask": ask,
                            "ltp": ltp,
                            "fallback": False,
                        },
                    )
                # Mandatory time-stop must not stall indefinitely without a quote.
                mode = "MARKET"
                fallback = True
            else:
                current_ltp = float(bracket.last_ltp or bracket.entry_price or 0.0)
                if current_ltp > 0:
                    max_slippage_pct = parse_float_env(
                        os.getenv("EXIT_MAX_SLIPPAGE_PCT"), 2.0
                    )
                    raw = (
                        current_ltp * (1 - max_slippage_pct / 100)
                        if side == "SELL"
                        else current_ltp * (1 + max_slippage_pct / 100)
                    )
                    return (
                        "LIMIT",
                        _round_to_tick(max(raw, 0.05), tick_size=0.05),
                        {
                            "mode": "LIMIT",
                            "bid": bid,
                            "ask": ask,
                            "ltp": current_ltp,
                            "fallback": False,
                        },
                    )
                mode = "MARKET"
                fallback = True
        return (
            mode,
            None,
            {
                "mode": "MARKET" if mode == "MARKET" else mode,
                "bid": bid,
                "ask": ask,
                "ltp": ltp,
                "quote_age_ms": quote_age_ms,
                "fallback": fallback,
            },
        )

    def submit_exit_order(
        self,
        symbol: str,
        qty: int,
        reason: str,
        bracket_id: str,
        preferred_order_type: str = "LIMIT",
        correlation_tag: str | None = None,
    ) -> SubmitExitOrderResult:
        """Submit one broker exit order and return a sanitized structured result."""
        normalized_symbol = normalize_symbol(symbol)
        bracket = self.get_bracket(bracket_id)
        # An exchange SL can fill while a deferred virtual exit is queued.
        # A closed/flat bracket must never submit a second reducing order.
        if bracket is not None:
            with self._lock:
                already_closed = (
                    bracket.exit_executed
                    or bracket.remaining_quantity <= 0
                    or bracket.exit_state == BracketExitLifecycle.CLOSED.value
                )
            if already_closed:
                LOGGER.info(
                    "EXIT_SUBMISSION_SKIPPED_CLOSED bracket_id=%s symbol=%s",
                    bracket_id,
                    normalized_symbol,
                )
                return SubmitExitOrderResult(
                    False, None, "already_closed", "already_closed",
                    "broker position already closed", False, {},
                )
        side = "SELL" if (bracket and bracket.side == "BUY") else "BUY"
        order_type, price, pricing_meta = self._price_exit_order(
            bracket=bracket,
            symbol=normalized_symbol,
            side=side,
            reason=reason,
            preferred_order_type=preferred_order_type,
            qty=qty,
        )
        if bracket is not None:
            bid = pricing_meta.get("bid")
            ask = pricing_meta.get("ask")
            ltp = pricing_meta.get("ltp")
            executable = bid if side == "SELL" else ask
            bracket.exit_arrival_price = float(executable or ltp or 0.0) or None
            bracket.exit_quote_bid = float(bid or 0.0) or None
            bracket.exit_quote_ask = float(ask or 0.0) or None
            bracket.exit_quote_age_ms = pricing_meta.get("quote_age_ms")
            bracket.exit_order_type = str(order_type or "").upper() or None
            bracket.exit_market_fallback = bool(pricing_meta.get("fallback"))
        if pricing_meta.get("quote_missing"):
            LOGGER.warning(
                "EXIT_ORDER_PRICING_DECISION bracket_id=%s reason=%s mode=aggressive_limit side=%s qty=%s bid=%s ask=%s ltp=%s price=%s fallback=%s",
                bracket_id,
                reason,
                side,
                qty,
                pricing_meta.get("bid"),
                pricing_meta.get("ask"),
                pricing_meta.get("ltp"),
                price,
                pricing_meta.get("fallback"),
                extra={
                    "event": "EXIT_ORDER_PRICING_DECISION",
                    "bracket_id": bracket_id,
                    "reason": reason,
                    "mode": "aggressive_limit",
                    "side": side,
                    "qty": qty,
                    "bid": pricing_meta.get("bid"),
                    "ask": pricing_meta.get("ask"),
                    "ltp": pricing_meta.get("ltp"),
                    "price": price,
                    "fallback": pricing_meta.get("fallback"),
                },
            )
            return SubmitExitOrderResult(
                False,
                None,
                "quote_missing",
                "quote_missing",
                "protective aggressive limit quote missing",
                True,
                {},
            )
        LOGGER.info(
            "EXIT_ORDER_PRICING_DECISION bracket_id=%s reason=%s mode=%s side=%s qty=%s bid=%s ask=%s ltp=%s price=%s fallback=%s",
            bracket_id,
            reason,
            str(pricing_meta.get("mode") or order_type).lower(),
            side,
            qty,
            pricing_meta.get("bid"),
            pricing_meta.get("ask"),
            pricing_meta.get("ltp"),
            price,
            pricing_meta.get("fallback"),
            extra={
                "event": "EXIT_ORDER_PRICING_DECISION",
                "bracket_id": bracket_id,
                "reason": reason,
                "mode": str(pricing_meta.get("mode") or order_type).lower(),
                "side": side,
                "qty": qty,
                "bid": pricing_meta.get("bid"),
                "ask": pricing_meta.get("ask"),
                "ltp": pricing_meta.get("ltp"),
                "price": price,
                "fallback": pricing_meta.get("fallback"),
            },
        )
        try:
            kwargs: dict[str, Any] = {
                "symbol": normalized_symbol,
                "side": side,
                "quantity": int(qty),
                "order_type": order_type,
                "tag": correlation_tag or f"exit_{reason[:3]}_{bracket_id[:8]}",
                "check_risk": False,
                "product": bracket.product if bracket is not None else "MIS",
                "intent": "EXIT",
                "bracket_id": bracket_id,
                "linked_entry_order_id": (
                    bracket.entry_order_id if bracket is not None else None
                ),
                "trade_lifecycle_id": (
                    bracket.trade_lifecycle_id or bracket.entry_order_id
                    if bracket is not None
                    else None
                ),
            }
            if price is not None:
                kwargs["price"] = price
            order_id = self.order_manager.place_order(**kwargs)
            if order_id:
                if bracket is not None:
                    self._log_bracket_event(
                        "EXIT_SUBMITTED",
                        bracket,
                        meta={
                            "exit_order_id": str(order_id),
                            "reason": str(reason or ""),
                            "qty": int(qty or 0),
                            "preferred_order_type": str(preferred_order_type or ""),
                        },
                    )
                return SubmitExitOrderResult(
                    accepted=True,
                    order_id=str(order_id),
                    status="submitted",
                    retryable=False,
                    broker_payload={
                        "order_id": str(order_id),
                        "order_type": order_type,
                        "side": side,
                    },
                )
            decision = dict(
                getattr(self.order_manager, "_last_order_decision", {}) or {}
            )
            details = dict(decision.get("details") or {})
            broker_payload = dict(details.get("broker_payload") or details)
            error_type = str(
                decision.get("failure_class")
                or decision.get("block_reason")
                or "missing_order_id"
            )
            error_message = str(
                decision.get("error_message")
                or details.get("error_message")
                or details.get("broker_rejection")
                or broker_payload.get("message")
                or broker_payload.get("error")
                or decision.get("block_reason")
                or "place_order returned no order_id"
            )
            return SubmitExitOrderResult(
                accepted=False,
                order_id=None,
                status="rejected",
                error_type=error_type,
                error_message=error_message,
                retryable=bool(
                    decision.get(
                        "retryable",
                        error_type not in {"broker_config_error", "fatal_order_error"},
                    )
                ),
                broker_payload={
                    "order_manager_decision": decision,
                    "broker_payload": broker_payload,
                    "kill_switch_active": bool(
                        getattr(self.order_manager, "_kill_switch_engaged_at", None)
                    ),
                },
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 - process boundary; result is structured and safe
            message = str(exc)
            retryable = not self._is_fatal_exit_error(message)
            return SubmitExitOrderResult(
                accepted=False,
                order_id=None,
                status="error",
                error_type=type(exc).__name__,
                error_message=message,
                retryable=retryable,
                broker_payload={},
            )

    def _is_fatal_exit_error(self, message: str) -> bool:
        lower = str(message or "").lower()
        if any(pattern in lower for pattern in self._exit_fatal_error_patterns):
            return True
        fatal_defaults = (
            "invalid symbol",
            "invalid instrument",
            "invalid quantity",
            "permission",
            "auth",
            "token",
        )
        return any(pattern in lower for pattern in fatal_defaults)

    def _reconcile_exit_state(
        self, bracket: BracketState, *, requested_by: str
    ) -> bool:
        """Reconcile broker order/position state. Returns True when bracket is closed."""
        now = time.time()
        with self._lock:
            if bracket.exit_state == BracketExitLifecycle.CLOSED.value:
                return True
            if requested_by not in {"pre_submit", "post_submit"}:
                last = float(getattr(bracket, "_last_exit_reconcile_at", 0.0) or 0.0)
                if now - last < self._exit_reconcile_interval_seconds:
                    return False
            setattr(bracket, "_last_exit_reconcile_at", now)
            order_id = bracket.exit_order_id or bracket.pending_exit_order_id
            exit_pending = bool(bracket.exit_pending or order_id)
        LOGGER.info(
            "EXIT_RECONCILE_REQUESTED bracket_id=%s symbol=%s requested_by=%s exit_order_id=%s",
            bracket.bracket_id,
            bracket.symbol,
            requested_by,
            order_id,
        )

        filled = False
        filled_qty = 0
        fill_price: float | None = None
        order_status = ""
        try:
            if order_id:
                status = self._get_broker_order_status(str(order_id))
                order_status = str((status or {}).get("status", "")).upper()
                fill_price = self._extract_status_fill_price(status)
                filled_qty = self._extract_status_filled_quantity(status)
                if order_status in _FILLED_STATUSES:
                    filled = filled_qty > 0 and fill_price is not None
                    if not filled:
                        LOGGER.warning(
                            "EXIT_FILL_EVIDENCE_INCOMPLETE order_id=%s "
                            "status=%s filled_qty=%s fill_price=%s",
                            order_id,
                            order_status,
                            filled_qty,
                            fill_price,
                        )
                elif not order_status:
                    waiter = getattr(self.order_manager, "wait_for_fill", None)
                    if callable(waiter):
                        try:
                            filled = bool(waiter(str(order_id), timeout_sec=0.0))
                        except TypeError:
                            filled = bool(waiter(str(order_id)))
                elif order_status in _CANCELLED_STATUSES:
                    escalation_plan = None
                    with self._lock:
                        bracket.last_exit_error = f"exit_order_{order_status.lower()}"
                        bracket.exit_order_id = None
                        bracket.pending_exit_order_id = None
                        if (
                            self._exit_retry_enabled
                            and bracket.exit_attempt_count
                            < self._exit_max_retry_attempts
                        ):
                            bracket.exit_state = (
                                BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                            )
                            bracket.next_exit_attempt_at = (
                                time.time()
                                + self._retry_delay_for_attempt(
                                    max(bracket.exit_attempt_count, 1)
                                )
                            )
                        else:
                            escalation_plan = self._reserve_exit_escalation_locked(
                                bracket, "broker_order_rejected_or_cancelled"
                            )
                    if escalation_plan is not None:
                        self._dispatch_reserved_exit_escalation(escalation_plan)
            flat = self._position_flat_for_symbol(
                bracket.symbol,
                product=bracket.product if self._is_live_execution() else None,
            )
        except Exception as exc:  # noqa: BLE001 - broker reconciliation boundary
            escalation_plan = None
            with self._lock:
                bracket.last_exit_error = f"reconcile_failed:{type(exc).__name__}:{exc}"
                age_basis = float(
                    bracket.last_exit_attempt_at or bracket.exit_triggered_at or now
                )
                age = now - age_basis
                if age >= self._exit_unresolved_escalation_seconds:
                    escalation_plan = self._reserve_exit_escalation_locked(
                        bracket, "reconcile_failed_timeout"
                    )
            if escalation_plan is not None:
                self._dispatch_reserved_exit_escalation(escalation_plan)
            LOGGER.error(
                "EXIT_RECONCILE_RESULT bracket_id=%s symbol=%s flat=False error_type=%s error_message=%s",
                bracket.bracket_id,
                bracket.symbol,
                type(exc).__name__,
                exc,
            )
            return False

        LOGGER.info(
            "EXIT_RECONCILE_RESULT bracket_id=%s symbol=%s flat=%s order_status=%s filled=%s",
            bracket.bracket_id,
            bracket.symbol,
            flat,
            order_status,
            filled,
        )
        if filled:
            if self._is_live_execution() and not flat:
                # An exchange order can be COMPLETE while the position still
                # carries residual exposure, or the broker net snapshot is
                # temporarily unavailable. Order fill is not flatness proof.
                with self._lock:
                    bracket.exit_pending = True
                    bracket.position_flat_confirmed = False
                    bracket.last_exit_error = "filled_order_position_not_proven_flat"
                LOGGER.critical(
                    "EXIT_FILLED_POSITION_UNRESOLVED bracket_id=%s symbol=%s "
                    "order_id=%s filled_qty=%s reason=broker_not_proven_flat",
                    bracket.bracket_id,
                    bracket.symbol,
                    order_id,
                    filled_qty,
                    extra={
                        "event": "EXIT_FILLED_POSITION_UNRESOLVED",
                        "bracket_id": bracket.bracket_id,
                        "symbol": bracket.symbol,
                        "order_id": order_id,
                        "filled_qty": filled_qty,
                    },
                )
                return False
            self._log_bracket_event(
                "EXIT_FILLED",
                bracket,
                meta={
                    "exit_order_id": str(order_id or ""),
                    "filled_qty": filled_qty,
                    "fill_price": fill_price,
                    "reason": str(bracket.exit_reason or ""),
                },
            )
            self._close_bracket(
                bracket, close_source="broker_fill", exit_price=fill_price
            )
            LOGGER.info(
                "EXIT_FILLED_CONFIRMED bracket_id=%s order_id=%s",
                bracket.bracket_id,
                order_id,
            )
            return True
        if flat and not order_id:
            if requested_by != "direct_pre_submit":
                prospective_order_id = str(
                    getattr(self.order_manager, "order_id", "") or ""
                )
                if prospective_order_id:
                    with suppress(Exception):
                        prospective_status = str(
                            (
                                self._get_broker_order_status(prospective_order_id)
                                or {}
                            ).get("status", "")
                        ).upper()
                        if prospective_status in _FILLED_STATUSES:
                            return False
                self._close_bracket(
                    bracket,
                    close_source="reconciled_flat",
                    exit_price=fill_price,
                )
                LOGGER.info(
                    "EXIT_RECONCILED_FLAT bracket_id=%s symbol=%s",
                    bracket.bracket_id,
                    bracket.symbol,
                )
                return True
            LOGGER.info(
                "EXIT_RECONCILED_FLAT_IGNORED_WITHOUT_ORDER bracket_id=%s symbol=%s requested_by=%s",
                bracket.bracket_id,
                bracket.symbol,
                requested_by,
            )
            return False
        if flat:
            self._close_bracket(
                bracket, close_source="reconciled_flat", exit_price=fill_price
            )
            LOGGER.info(
                "EXIT_RECONCILED_FLAT bracket_id=%s symbol=%s",
                bracket.bracket_id,
                bracket.symbol,
            )
            return True

        escalation_plan = None
        with self._lock:
            age_basis = float(
                bracket.last_exit_attempt_at or bracket.exit_triggered_at or now
            )
            age = now - age_basis
            if age >= self._exit_unresolved_escalation_seconds:
                escalation_plan = self._reserve_exit_escalation_locked(
                    bracket, "unresolved_timeout"
                )
            else:
                self._log_exit_pending_summary_locked(bracket, now)
        if escalation_plan is not None:
            self._dispatch_reserved_exit_escalation(escalation_plan)
        return False

    def _get_broker_order_status(self, order_id: str) -> Mapping[str, Any]:
        """Prefer order history; recover missing terminal states from the broker orderbook.

        Kite's order-history lookup may temporarily return no usable status after
        an exchange-side stop was filled. Do not treat UNKNOWN as an order state:
        use the exact order ID in the broker's day orderbook before attempting a
        cancellation or submitting any competing exit.
        """
        broker = getattr(self.order_manager, "_broker", None)
        getter = (
            getattr(broker, "get_order_status", None) if broker is not None else None
        )
        result: Mapping[str, Any] = {}
        if callable(getter):
            try:
                history = getter(order_id)
            except Exception as exc:  # noqa: BLE001 - orderbook may still prove state
                LOGGER.warning(
                    "BROKER_ORDER_HISTORY_UNAVAILABLE order_id=%s error_type=%s",
                    order_id,
                    type(exc).__name__,
                )
                history = None
            if isinstance(history, Mapping):
                result = history
                state = str(history.get("status") or "").strip().upper()
                if state not in {"", "UNKNOWN"}:
                    # Nonterminal history can omit stop identity and geometry.
                    # Only a complete broker record counts as protective proof.
                    # Terminal states remain authoritative: never override a
                    # cancellation or fill with an earlier OPEN orderbook row.
                    required = (
                        "order_id",
                        "exchange",
                        "tradingsymbol",
                        "transaction_type",
                        "product",
                        "order_type",
                        "quantity",
                        "trigger_price",
                    )
                    complete = all(
                        history.get(name) not in (None, "") for name in required
                    ) and (
                        str(history.get("order_type") or "").upper() != "SL"
                        or history.get("price") not in (None, "")
                    )
                    if state not in {"OPEN", "TRIGGER PENDING"} or complete:
                        return history
        getter = getattr(broker, "get_orders", None) if broker is not None else None
        if callable(getter):
            try:
                orders = getter()
            except Exception as exc:  # noqa: BLE001 - unknown is not terminal
                LOGGER.warning(
                    "BROKER_ORDERBOOK_UNAVAILABLE order_id=%s error_type=%s",
                    order_id,
                    type(exc).__name__,
                )
                return result
            # Broker orderbooks are lists; a missing/malformed response is not
            # proof of cancellation or of a fill (also protects mock adapters).
            if not isinstance(orders, (list, tuple)):
                return result
            for order in orders:
                if not isinstance(order, Mapping):
                    continue
                if str(order.get("order_id") or order.get("id") or "") != str(order_id):
                    continue
                if str(order.get("status") or "").strip().upper() not in {
                    "", "UNKNOWN"
                }:
                    return order
        return result

    @staticmethod
    def _extract_status_price(status: Mapping[str, Any] | None) -> float | None:
        if not status:
            return None
        for key in ("average_price", "avg_price", "price", "fill_price"):
            try:
                value = float(status.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    @staticmethod
    def _extract_status_fill_price(
        status: Mapping[str, Any] | None,
    ) -> float | None:
        if not status:
            return None
        for key in ("average_price", "avg_price", "fill_price"):
            try:
                value = float(status.get(key) or 0.0)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                return value
        return None

    @staticmethod
    def _extract_status_filled_quantity(
        status: Mapping[str, Any] | None,
    ) -> int:
        if not status:
            return 0
        try:
            return max(
                0,
                int(
                    float(
                        status.get("filled_quantity")
                        or status.get("filled")
                        or 0
                    )
                ),
            )
        except (TypeError, ValueError, OverflowError):
            return 0

    def _position_flat_for_symbol(
        self, symbol: str, *, product: str | None = None
    ) -> bool:
        """Return flatness only from the canonical authoritative snapshot."""
        try:
            return self._authoritative_position_quantity(symbol, product=product) == 0
        except Exception as exc:  # noqa: BLE001
            LOGGER.error(
                "EXIT_POSITION_SNAPSHOT_INVALID symbol=%s error=%s",
                normalize_symbol(symbol),
                exc,
                extra={
                    "event": "EXIT_POSITION_SNAPSHOT_INVALID",
                    "symbol": normalize_symbol(symbol),
                    "error_type": type(exc).__name__,
                },
            )
            return False

    def _close_bracket(
        self,
        bracket: BracketState,
        *,
        close_source: str,
        exit_price: float | None = None,
    ) -> None:
        with self._lock:
            bracket.remaining_quantity = 0
            bracket.exit_executed = True
            bracket.exit_pending = False
            bracket.exit_in_progress = False
            bracket.active = False
            bracket.position_flat_confirmed = True
            bracket.flat_nonterminal_since_monotonic = None
            bracket.flat_nonterminal_since_utc = None
            bracket.exit_state = BracketExitLifecycle.CLOSED.value
            bracket.entry_status = "CLOSED"
            bracket.pending_exit_order_id = None
            positions = getattr(self.order_manager, "_positions", None)
            position_zero = True
            unresolved_exit = False
            if positions is not None:
                getter = getattr(positions, "get_position", None)
                if callable(getter):
                    with suppress(Exception):
                        position_zero = getter(bracket.symbol) is None
                checker = getattr(positions, "is_exit_converging", None)
                if callable(checker):
                    with suppress(Exception):
                        unresolved_exit = bool(checker(bracket.symbol))
            if position_zero and not unresolved_exit:
                bracket.exit_submission_inflight = False
                bracket.exit_intent = None
                bracket.expected_exit_side = None
                bracket.expected_exit_qty = 0
                bracket.exit_correlation_id = None
            bracket.close_source = close_source
            bracket.closed_at = time.time()
            if exit_price is not None:
                bracket.exit_price = exit_price
            bracket.updated_at = bracket.closed_at
            self._exit_cooldowns.pop(bracket.entry_order_id, None)
        # Compute realized P&L so the log/event carries it (lets the dashboard and
        # Streamlit terminal show daily P&L without re-deriving from the broker).
        # Long option (BUY): (exit-entry)*qty; short: (entry-exit)*qty.
        entry_px = (
            bracket.entry_fill_price
            if bracket.entry_fill_price is not None
            else bracket.entry_price
        )
        exit_px = bracket.exit_price
        filled_qty = int(bracket.quantity or 0)
        realized_pnl: float | None = None
        try:
            if entry_px is not None and exit_px is not None and filled_qty > 0:
                if bracket.side == "BUY":
                    realized_pnl = round(
                        (float(exit_px) - float(entry_px)) * filled_qty, 2
                    )
                else:
                    realized_pnl = round(
                        (float(entry_px) - float(exit_px)) * filled_qty, 2
                    )
        except Exception:  # noqa: BLE001 - never let P&L math break a close
            realized_pnl = None
        LOGGER.info(
            "BRACKET_CLOSED bracket_id=%s symbol=%s close_source=%s side=%s qty=%s entry=%s exit=%s pnl=%s",
            bracket.bracket_id,
            bracket.symbol,
            close_source,
            bracket.side,
            filled_qty,
            entry_px,
            exit_px,
            realized_pnl,
        )
        self._log_bracket_event(
            "BRACKET_CLOSED",
            bracket,
            meta={
                "close_source": close_source,
                "exit_order_id": bracket.exit_order_id,
                "side": bracket.side,
                "qty": filled_qty,
                "entry": entry_px,
                "exit": exit_px,
                "pnl": realized_pnl,
            },
        )
        self._notify_open_position_priority("close", bracket.symbol)
        hook = self._on_exit_complete_hook
        if hook is not None:
            try:
                hook(bracket.symbol)
            except Exception:
                LOGGER.exception(
                    "BRACKET_EXIT_COMPLETE_HOOK_FAILED symbol=%s", bracket.symbol
                )
        try:
            self.save_state()
        except Exception as exc:  # noqa: BLE001
            LOGGER.error(
                "BRACKET_CLOSE_PERSIST_FAILED bracket_id=%s error=%s",
                bracket.bracket_id,
                exc,
            )

    def _execute_exit(
        self,
        bracket: BracketState,
        qty: int,
        reason: str,
        is_partial: bool,
    ) -> ExitExecutionResult:
        """Compatibility wrapper around the exit state-machine submit/reconcile path."""
        if qty <= 0:
            return ExitExecutionResult(
                False, False, None, 0, reason, status="INVALID_QTY"
            )
        if self._prepare_exchange_stop_for_exit(
            bracket,
            reason=reason,
            now=time.time(),
        ):
            return ExitExecutionResult(
                True,
                False,
                bracket.exchange_stop_order_id,
                0,
                reason,
                status="EXCHANGE_STOP_PENDING",
            )
        if self._reconcile_exit_state(bracket, requested_by="direct_pre_submit"):
            return ExitExecutionResult(
                True,
                True,
                bracket.exit_order_id,
                int(qty),
                reason,
                status="RECONCILED_FLAT",
            )
        with self._lock:
            if not bracket.exit_pending:
                bracket.exit_pending = True
                bracket.exit_reason = reason
                bracket.exit_triggered_at = time.time()
                bracket.exit_state = BracketExitLifecycle.EXIT_TRIGGERED.value
            if bracket.exit_order_id or bracket.pending_exit_order_id:
                return ExitExecutionResult(
                    True,
                    False,
                    bracket.exit_order_id or bracket.pending_exit_order_id,
                    0,
                    reason,
                    status="PENDING",
                )
        result = self.submit_exit_order(
            symbol=bracket.symbol,
            qty=int(qty),
            reason=reason,
            bracket_id=bracket.bracket_id,
            preferred_order_type="LIMIT",
        )
        with self._lock:
            if result.accepted and result.order_id:
                bracket.exit_order_id = result.order_id
                bracket.pending_exit_order_id = result.order_id
                bracket.exit_attempt_count += 1
                bracket.last_exit_attempt_at = time.time()
                bracket.exit_submitted_at = bracket.last_exit_attempt_at
                bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
                submitted = True
            else:
                bracket.exit_rejected_attempts += 1
                bracket.last_exit_error = result.error_message or result.status
                bracket.exit_state = (
                    BracketExitLifecycle.EXIT_REJECTED_RETRYABLE.value
                    if result.retryable
                    else BracketExitLifecycle.EXIT_REJECTED_FATAL.value
                )
                submitted = False
        closed = self._reconcile_exit_state(bracket, requested_by="direct_post_submit")
        return ExitExecutionResult(
            submitted=submitted,
            confirmed=closed,
            order_id=result.order_id,
            filled_qty=int(qty) if closed else 0,
            reason=reason,
            status="FILLED" if closed else result.status.upper(),
        )

    def _verify_position_closed(
        self, symbol: str, *, product: str | None = None
    ) -> bool:
        """Return true only when a complete authoritative snapshot proves flatness."""
        normalized = normalize_symbol(symbol)
        try:
            return self._authoritative_position_quantity(normalized, product=product) == 0
        except Exception as exc:  # noqa: BLE001
            LOGGER.error(
                "POSITION_FLAT_VERIFY_FAILED symbol=%s error=%s",
                normalized,
                exc,
                extra={
                    "event": "POSITION_FLAT_VERIFY_FAILED",
                    "symbol": normalized,
                    "error_type": type(exc).__name__,
                },
            )
            return False

    def _market_fallback_exit(
        self,
        bracket: BracketState,
        qty: int,
        exit_side: str,
        reason: str,
    ) -> ExitExecutionResult:
        """Force market exit after retries. Args: bracket,qty,exit_side,reason; Returns: bool; Raises: None."""
        try:
            LOGGER.warning(
                "EMERGENCY_EXIT_SUBMITTED symbol=%s side=%s qty=%s",
                bracket.symbol,
                exit_side,
                qty,
            )
            if hasattr(self.order_manager, "cancel_orders_for_symbol"):
                try:
                    self.order_manager.cancel_orders_for_symbol(bracket.symbol)
                except Exception as e:
                    LOGGER.error("Failure in _market_fallback_exit: %s", e)

            order_id = self.order_manager.place_order(
                symbol=bracket.symbol,
                side=exit_side,
                quantity=qty,
                order_type="MARKET",
                tag=f"mkt_exit_{reason[:3]}",
                check_risk=False,
                product=bracket.product,
                intent="EXIT",
                linked_entry_order_id=bracket.entry_order_id,
                trade_lifecycle_id=(
                    bracket.trade_lifecycle_id or bracket.entry_order_id
                ),
                bracket_id=bracket.bracket_id,
            )
            if not order_id:
                LOGGER.critical(
                    "MARKET_FALLBACK_REJECTED symbol=%s qty=%s", bracket.symbol, qty
                )
                return ExitExecutionResult(
                    True, False, None, 0, reason, status="REJECTED"
                )

            if hasattr(self.order_manager, "wait_for_fill"):
                filled = bool(
                    self.order_manager.wait_for_fill(order_id, timeout_sec=3.0)
                )
                if not filled:
                    LOGGER.critical(
                        "MARKET_FALLBACK_UNFILLED symbol=%s order_id=%s",
                        bracket.symbol,
                        order_id,
                    )
                    return ExitExecutionResult(
                        True, False, str(order_id), 0, reason, status="UNFILLED"
                    )

            position_closed = self._verify_position_closed(
                bracket.symbol,
                product=bracket.product if self._is_live_execution() else None,
            )
            if not position_closed:
                LOGGER.critical(
                    "MARKET_FALLBACK_POSITION_OPEN symbol=%s order_id=%s",
                    bracket.symbol,
                    order_id,
                )
                return ExitExecutionResult(
                    True, False, str(order_id), 0, reason, status="POSITION_OPEN"
                )

            LOGGER.info(
                "MARKET_FALLBACK_EXECUTED symbol=%s order_id=%s",
                bracket.symbol,
                order_id,
            )
            return ExitExecutionResult(
                True, True, str(order_id), int(qty), reason, status="FILLED"
            )
        except Exception as e:
            LOGGER.critical("Failure in _market_fallback_exit: %s", e)
            return ExitExecutionResult(False, False, None, 0, reason, status="ERROR")

    # --------------------------------------------------------------------------
    # 4. SYNC & MANUAL INTERVENTION (World Class)
    # --------------------------------------------------------------------------

    def sync_manual_exit(self, symbol: str, quantity_left: int) -> None:
        """
        Called by OrderManager/PositionManager when position size changes externally.
        ORPHAN HANDLING: If qty goes to 0, kill all brackets for symbol.
        """
        if quantity_left <= 0:
            self.manual_override_close(symbol, reason="External/Manual Exit Detected")
        else:
            # Logic for partial manual exit can be added here
            # For now, we assume if some qty remains, we keep brackets active
            pass

    def manual_override_close(
        self, symbol: str, reason: str = "Manual Override"
    ) -> None:
        """Force close/remove all brackets for a symbol."""
        with self._lock:
            relevant_ids = self._symbol_map.get(symbol, [])
            if not relevant_ids:
                return

            count = 0
            for eid in list(relevant_ids):
                if eid in self._brackets:
                    # We strictly unregister, assuming the position is already gone/closing
                    self.unregister_bracket(eid)
                    count += 1

            if count > 0:
                LOGGER.info(
                    f"🧹 Cleaned up {count} brackets for {symbol} due to: {reason}"
                )

    def reconcile_with_broker(self, callback: Callable[[], Any]) -> Any:
        """Args: callback. Returns: callback result. Raises: Exception from callback."""
        with self._reconcile_lock:
            return callback()

    def sync_order_status(
        self, broker_order_id: str, status: str, filled_qty: int
    ) -> None:
        """
        Detects if an Exit order initiated externally has filled.
        Used to keep internal state consistent.
        """
        if status not in _FILLED_STATUSES:
            return

        # This is a hook for future expansion where we map every broker order back to a bracket.
        # Currently handled via sync_manual_exit based on net position.
        pass

    # --------------------------------------------------------------------------
    # 5. DYNAMIC UPDATES (Trailing & Utils)
    # --------------------------------------------------------------------------

    def update_trailing_sl(self, symbol: str, new_sl: float) -> None:
        """Update SL monotonically for all active brackets on a symbol. Args: symbol,new_sl; Returns: None; Raises: None."""
        rounded_sl = _round_to_tick(new_sl)
        changed_brackets: list[BracketState] = []
        with self._lock:
            relevant_ids = self._symbol_map.get(symbol, [])
            if not relevant_ids:
                return

            for eid in relevant_ids:
                bracket = self._brackets.get(eid)
                if not bracket or not bracket.active or bracket.exit_in_progress:
                    continue

                old_sl = bracket.sl_trigger_price
                if bracket.side == "BUY":
                    bracket.sl_trigger_price = max(old_sl, rounded_sl)
                else:
                    bracket.sl_trigger_price = min(old_sl, rounded_sl)

                if bracket.sl_trigger_price != old_sl:
                    bracket.trail_revision += 1
                    changed_brackets.append(bracket)
                    bracket.updated_at = time.time()
                    LOGGER.debug(
                        "TRAILING_SL_UPDATED symbol=%s old=%s new=%s",
                        symbol,
                        round(old_sl, 2),
                        round(bracket.sl_trigger_price, 2),
                    )
                    self._log_bracket_event(
                        "TRAIL_UPDATED",
                        bracket,
                        meta={
                            "old_sl": old_sl,
                            "new_sl": bracket.sl_trigger_price,
                            "ltp": float(bracket.last_ltp or 0.0),
                            "trail_revision": int(bracket.trail_revision or 0),
                            "source": "update_trailing_sl",
                        },
                    )

        if changed_brackets:
            self.save_state()
            for bracket in changed_brackets:
                self._sync_exchange_protective_stop(bracket)

    # --------------------------------------------------------------------------
    # 6. HOUSEKEEPING & UTILS
    # --------------------------------------------------------------------------

    def is_symbol_managed(self, symbol: str) -> bool:
        """Return whether a non-terminal protective lifecycle owns ``symbol``.

        Pending-entry brackets are deliberately included. They are not active yet,
        but they prove that the position belongs to the bot and prevent orphan
        recovery from installing a second exit authority during fill latency.
        """

        symbol_key = normalize_symbol(symbol)
        terminal_states = {
            BracketExitLifecycle.CLOSED.value,
            BracketExitLifecycle.EXIT_FILLED.value,
            BracketExitLifecycle.EXIT_RECONCILED_FLAT.value,
        }
        with self._lock:
            # The bracket dictionary is authoritative. A delayed/failed reverse
            # index update must never classify a live protected trade as an orphan.
            for bracket in self._brackets.values():
                if normalize_symbol(str(bracket.symbol or "")) != symbol_key:
                    continue
                if bracket.remaining_quantity <= 0:
                    continue
                if bracket.monitoring_only or bracket.position_flat_confirmed:
                    continue
                if str(bracket.exit_state or "").upper() in terminal_states:
                    continue
                return True
        return False

    def get_symbol_lifecycle_snapshot(self, symbol: str) -> dict[str, object]:
        """Return read-only bracket lifecycle facts for reconciliation callers."""

        symbol_key = normalize_symbol(symbol)
        terminal_states = {
            BracketExitLifecycle.CLOSED.value,
            BracketExitLifecycle.EXIT_FILLED.value,
            BracketExitLifecycle.EXIT_RECONCILED_FLAT.value,
        }
        bracket_ids: list[str] = []
        active_bracket_ids: list[str] = []
        pending_entry = False
        orphan_origin = False
        protected_quantity = 0
        has_valid_stop = False
        all_closed = True
        with self._lock:
            # Use the same authoritative owners as is_symbol_managed().
            # _symbol_map is an optimization, never the source of safety truth.
            for entry_id, bracket in self._brackets.items():
                bracket_symbol = normalize_symbol(getattr(bracket, "symbol", ""))
                if bracket_symbol != symbol_key:
                    continue
                bracket_ids.append(entry_id)
                remaining = int(getattr(bracket, "remaining_quantity", 0) or 0)
                quantity = int(getattr(bracket, "quantity", 0) or 0)
                qty = remaining if remaining > 0 else quantity
                status = str(getattr(bracket, "status", "") or "").upper()
                exit_state = str(getattr(bracket, "exit_state", "") or "").upper()
                closed = (
                    status == "CLOSED"
                    or exit_state in terminal_states
                    or bool(getattr(bracket, "position_flat_confirmed", False))
                    or qty <= 0
                )
                if not closed:
                    all_closed = False
                    active_bracket_ids.append(entry_id)
                    protected_quantity += max(qty, 0)
                entry_order_id = str(getattr(bracket, "entry_order_id", "") or "")
                tag = str(getattr(bracket, "tag", "") or "")
                is_orphan = entry_order_id.startswith("orphan_") or tag == "orphan_recovery"
                orphan_origin = orphan_origin or is_orphan
                if not bool(getattr(bracket, "entry_confirmed", False)) and not is_orphan:
                    pending_entry = True
                stop_value = getattr(bracket, "stop_loss", None)
                if stop_value is None:
                    stop_value = getattr(bracket, "sl", None)
                if stop_value is None:
                    stop_value = getattr(bracket, "sl_trigger_price", None)
                try:
                    has_valid_stop = has_valid_stop or float(stop_value) > 0.0
                except (TypeError, ValueError):
                    pass
        managed = bool(active_bracket_ids)
        return {
            "normalized_symbol": symbol_key,
            "managed": managed,
            "bracket_ids": tuple(bracket_ids),
            "active_bracket_ids": tuple(active_bracket_ids),
            "pending_entry": pending_entry,
            "exit_converging": self.is_exit_converging(symbol_key),
            "orphan_origin": orphan_origin,
            "protected_quantity": protected_quantity,
            "has_valid_stop": has_valid_stop,
            "all_closed": all_closed,
        }


    def is_exit_converging(self, symbol: str) -> bool:
        """Return True while a managed exit for ``symbol`` is not fully converged."""

        symbol_key = normalize_symbol(symbol)
        converging_states = {
            BracketExitLifecycle.EXIT_TRIGGERED.value,
            BracketExitLifecycle.EXIT_ORDER_PENDING.value,
            BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value,
            BracketExitLifecycle.EXIT_PARTIALLY_FILLED.value,
            BracketExitLifecycle.EXIT_FILLED.value,
            BracketExitLifecycle.EXIT_RECONCILED_FLAT.value,
            BracketExitLifecycle.EXIT_FAILED_ESCALATED.value,
        }
        with self._lock:
            for entry_id in self._symbol_map.get(symbol_key, []):
                bracket = self._brackets.get(entry_id)
                if bracket is None:
                    continue
                if (
                    bracket.exit_state == BracketExitLifecycle.CLOSED.value
                    and bracket.remaining_quantity <= 0
                    and bracket.position_flat_confirmed
                ):
                    continue
                if getattr(bracket, "exit_submission_inflight", False):
                    return True
                if getattr(bracket, "exit_correlation_id", None):
                    return True
                if bracket.exit_order_id or bracket.pending_exit_order_id:
                    return True
                if str(bracket.exit_state or "").upper() in converging_states:
                    return True
        positions = getattr(self.order_manager, "_positions", None)
        checker = getattr(positions, "is_exit_converging", None)
        if callable(checker):
            with suppress(Exception):
                return bool(checker(symbol_key))
        return False

    def get_bracket(self, entry_id: str) -> Optional[BracketState]:
        with self._lock:
            return self._brackets.get(entry_id)

    def reconcile_symbol_flat(
        self, symbol: str, *, settle_filled_stop: bool = False
    ) -> int:
        """Drop all brackets for a symbol the broker now reports as flat.

        Called when broker reconciliation finds a position closed externally
        (manual square-off / Zerodha auto-square-off). Without this, a bracket
        lingers as 'managed' after the underlying position is gone, so the bot
        keeps trying to manage / re-adopt a phantom position (observed: the same
        23950CE orphan re-adopted thousands of times). Returns count removed.
        """
        symbol = normalize_symbol(symbol)
        with self._lock:
            entry_ids = list(self._symbol_map.get(symbol, []))
        removed = 0
        for eid in entry_ids:
            try:
                bracket = self.get_bracket(eid)
                if bracket is not None and bracket.exchange_stop_order_id:
                    outcome = self._retire_exchange_protective_stop(
                        bracket,
                        reason="broker_position_flat",
                    )
                    if outcome == "unresolved":
                        LOGGER.critical(
                            "BRACKET_FLAT_CLEANUP_BLOCKED_BY_OPEN_EXCHANGE_STOP "
                            "bracket_id=%s symbol=%s order_id=%s",
                            bracket.bracket_id,
                            bracket.symbol,
                            bracket.exchange_stop_order_id,
                        )
                        continue
                    if outcome == "filled" and settle_filled_stop:
                        # Ghost reconciliation can run immediately after a
                        # protective SL fills. Never unregister its bracket
                        # before the canonical exit/fill-ledger/journal path
                        # records the proven sell. A missing broker fill price
                        # must preserve the bracket for a subsequent retry.
                        already_closed = bool(
                            bracket.exit_state == BracketExitLifecycle.CLOSED.value
                            and bracket.exit_executed
                            and int(bracket.remaining_quantity or 0) == 0
                        )
                        if not already_closed:
                            stop_status = self._get_broker_order_status(
                                str(bracket.exchange_stop_order_id)
                            )
                            fill_qty = self._extract_status_filled_quantity(stop_status)
                            fill_price = self._extract_status_fill_price(stop_status)
                            if (
                                fill_qty < int(bracket.remaining_quantity or 0)
                                or fill_price is None
                            ):
                                LOGGER.warning(
                                    "BRACKET_FLAT_CLEANUP_DEFERRED_INCOMPLETE_STOP_FILL "
                                    "bracket_id=%s order_id=%s filled_qty=%s remaining=%s",
                                    bracket.bracket_id,
                                    bracket.exchange_stop_order_id,
                                    fill_qty,
                                    bracket.remaining_quantity,
                                    extra={
                                        "event": "BRACKET_FLAT_CLEANUP_DEFERRED_INCOMPLETE_STOP_FILL",
                                        "bracket_id": bracket.bracket_id,
                                        "symbol": bracket.symbol,
                                    },
                                )
                                continue
                        converged = already_closed or self._promote_filled_exchange_stop(
                            bracket, reason="exchange_protective_stop_fill"
                        )
                        if not converged or str(bracket.bracket_id) in getattr(
                            self, "_ledger_blocked", {}
                        ):
                            LOGGER.warning(
                                "BRACKET_FLAT_CLEANUP_DEFERRED_EXIT_ACCOUNTING "
                                "bracket_id=%s symbol=%s stop_order_id=%s",
                                bracket.bracket_id,
                                bracket.symbol,
                                bracket.exchange_stop_order_id,
                                extra={
                                    "event": "BRACKET_FLAT_CLEANUP_DEFERRED_EXIT_ACCOUNTING",
                                    "bracket_id": bracket.bracket_id,
                                    "symbol": bracket.symbol,
                                },
                            )
                            continue
                self.unregister_bracket(eid)
                removed += 1
            except Exception:  # noqa: BLE001
                continue
        if removed:
            LOGGER.info(
                "BRACKET_RECONCILED_FLAT symbol=%s removed=%s reason=broker_position_closed",
                symbol,
                removed,
            )
        return removed

    def unregister_bracket(self, entry_id: str) -> None:
        """Remove a bracket from memory and indices."""
        with self._lock:
            if entry_id in self._brackets:
                bracket = self._brackets[entry_id]
                symbol = bracket.symbol

                # Cleanup Main Dict
                del self._brackets[entry_id]

                # Cleanup Symbol Map
                if symbol in self._symbol_map:
                    if entry_id in self._symbol_map[symbol]:
                        self._symbol_map[symbol].remove(entry_id)
                    if not self._symbol_map[symbol]:
                        del self._symbol_map[symbol]

                # ✅ NEW: Cleanup Exit Cooldown
                if entry_id in self._exit_cooldowns:
                    del self._exit_cooldowns[entry_id]

                self._notify_open_position_priority("close", symbol)

                # ✅ FIX: Persist removal immediately
                self.save_state()
                self._sync_active_bracket_symbols_to_mdm()

            # Cleanup reverse index (outside main check if orphaned)
            if entry_id in self._order_to_entry:
                del self._order_to_entry[entry_id]

    def cleanup_stale_brackets(self, max_age_seconds: int = 86400) -> int:
        """Remove old inactive brackets."""
        now = time.time()
        with self._lock:
            to_remove = [
                eid
                for eid, b in self._brackets.items()
                if (now - b.created_at) > max_age_seconds
            ]
            for eid in to_remove:
                self.unregister_bracket(eid)

            if to_remove:
                LOGGER.info(f"🧹 Cleaned up {len(to_remove)} stale brackets.")
            return len(to_remove)

    def get_stats(self) -> dict[str, Any]:
        """Diagnostic stats."""
        with self._lock:
            return {
                "active_brackets": len(self._brackets),
                "symbols_managed": len(self._symbol_map),
                "atr_tracked_symbols": len(self._current_atr),
            }

    def _log_bracket_event(
        self,
        event_type: str,
        bracket: BracketState,
        *,
        meta: Mapping[str, object] | None = None,
    ) -> None:
        """Queue one bracket event using the bracket's durable trade provenance."""
        if event_type == "TRAIL_UPDATED" and meta is not None:
            # Persist a bounded virtual-stop trail in bracket state. The
            # broker orderbook separately decides whether a ratchet is proven.
            # Journal availability must not determine whether history survives.
            with self._lock:
                records = bracket.trailing_config.setdefault("trail_history", [])
                if not isinstance(records, list):
                    records = []
                records.append(
                    {
                        "timestamp": time.time(),
                        "old_sl": meta.get("old_sl"),
                        "new_sl": meta.get("new_sl"),
                        "ltp": meta.get("ltp"),
                        "revision": meta.get("trail_revision"),
                        "source": meta.get("source"),
                        "exchange_order_id": bracket.exchange_stop_order_id,
                        "broker_confirmed": False,
                    }
                )
                bracket.trailing_config["trail_history"] = records[-64:]
        journal = self._trade_journal
        if journal is None:
            return
        metadata = dict(bracket.trade_provenance or {})
        metadata.update(dict(meta or {}))
        metadata.setdefault("bracket_id", bracket.bracket_id)
        metadata.setdefault("entry_order_id", bracket.entry_order_id)
        metadata.setdefault(
            "trade_lifecycle_id",
            bracket.trade_lifecycle_id or bracket.entry_order_id,
        )
        exit_order_id = (
            metadata.get("exit_order_id")
            or bracket.exit_order_id
            or bracket.pending_exit_order_id
        )
        order_id = (
            str(exit_order_id)
            if event_type in {"EXIT_SUBMITTED", "EXIT_FILLED"} and exit_order_id
            else bracket.entry_order_id
        )
        try:
            quantity = int(
                metadata.get("filled_qty")
                or metadata.get("qty")
                or bracket.remaining_quantity
                or 0
            )
        except (TypeError, ValueError):
            quantity = int(bracket.remaining_quantity or 0)
        try:
            price = float(
                metadata.get("fill_price")
                or metadata.get("exit_price")
                or bracket.last_ltp
                or bracket.entry_fill_price
                or bracket.entry_price
                or 0.0
            )
        except (TypeError, ValueError):
            price = 0.0
        try:
            journal.log_event(
                {
                    "event_type": event_type,
                    "timestamp": time.time(),
                    "symbol": bracket.symbol,
                    "side": bracket.side,
                    "qty": quantity,
                    "price": price,
                    "order_id": order_id,
                    "meta": metadata,
                }
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Failure in _log_bracket_event: %s", exc)

    # ----------------------------------------------------------------
    # 💾 PERSISTENCE LAYER (Add to BracketManager)
    # ----------------------------------------------------------------
    def _is_live_execution(self) -> bool:
        checker = getattr(self.order_manager, "is_live_mode", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:  # noqa: BLE001
                pass
        mode = str(os.getenv("EXECUTION_MODE", "SHADOW") or "SHADOW").strip().upper()
        enabled = str(
            os.getenv("ENABLE_LIVE") or os.getenv("ENABLE_LIVE_TRADING") or "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        return mode == "LIVE" and enabled

    def _exchange_stop_prices(
        self,
        bracket: BracketState,
        trigger_price: float,
    ) -> tuple[float, float]:
        """Return broker-compatible trigger/limit prices for one protective SL."""
        return canonical_stop_limit_prices(
            trigger_price,
            "SELL" if bracket.side == "BUY" else "BUY",
            buffer_pct=self._exchange_protective_stop_limit_buffer_pct,
        )

    def _clear_exchange_stop_locked(self, bracket: BracketState) -> None:
        bracket.exchange_stop_order_id = None
        bracket.exchange_stop_quantity = 0
        bracket.exchange_stop_trigger_price = None
        bracket.exchange_stop_limit_price = None
        bracket.exchange_stop_triggered_at = None
        bracket.exchange_stop_degraded_reason = None
        bracket.exchange_stop_modify_count = 0

    def _confirm_exchange_protective_stop(self, bracket: BracketState) -> bool:
        """Broker orderbook, not the placement ID, confirms resident protection."""
        with self._lock:
            order_id = str(bracket.exchange_stop_order_id or "").strip()
            requested_qty = int(bracket.exchange_stop_quantity or 0)
        if not order_id:
            return False
        try:
            evidence = self._get_broker_order_status(order_id)
        except Exception as exc:  # noqa: BLE001 - broker evidence can be delayed
            LOGGER.warning(
                "EXCHANGE_PROTECTIVE_STOP_STATUS_ERROR order_id=%s error=%s",
                order_id,
                type(exc).__name__,
            )
            evidence = {}
        status = str(evidence.get("status") or "").strip().upper()
        broker_qty = evidence.get("quantity")
        confirmed, reason = verify_exchange_stop_order(
            evidence,
            order_id=order_id,
            symbol=bracket.symbol,
            entry_side=bracket.side,
            product=bracket.product,
            quantity=requested_qty,
            trigger_price=bracket.exchange_stop_trigger_price,
            limit_price=bracket.exchange_stop_limit_price,
        )
        with self._lock:
            if str(bracket.exchange_stop_order_id or "") != order_id:
                return False
            prior_reason = bracket.exchange_stop_degraded_reason
            bracket.exchange_stop_degraded_reason = reason
            bracket.updated_at = time.time()
            trail_proven = False
            if confirmed:
                # A virtual trail is not an exchange ratchet until orderbook
                # fields match. Attribute proof to its exact stop revision.
                history = (getattr(bracket, "trailing_config", None) or {}).get(
                    "trail_history", []
                )
                if isinstance(history, list):
                    for record in reversed(history):
                        if not isinstance(record, dict):
                            continue
                        if record.get("exchange_order_id") != order_id:
                            continue
                        try:
                            matching = abs(
                                float(record.get("new_sl"))
                                - float(bracket.exchange_stop_trigger_price)
                            ) <= 1e-6
                        except (TypeError, ValueError):
                            matching = False
                        if matching:
                            if not record.get("broker_confirmed"):
                                record["broker_confirmed"] = True
                                record["broker_confirmed_at"] = time.time()
                                trail_proven = True
                            break
        if confirmed:
            # Only an exact broker-orderbook readback may promote an adaptive
            # virtual proposal to the owner of acknowledged protection.
            with self._lock:
                config = getattr(bracket, "trailing_config", None)
                pending = (
                    config.get("_adaptive_profit_pending_confirmation")
                    if isinstance(config, dict)
                    else None
                )
                if (
                    isinstance(pending, Mapping)
                    and str(pending.get("order_id") or "") == order_id
                    and bracket.exchange_stop_trigger_price is not None
                ):
                    try:
                        proposed = float(pending.get("stop"))
                        proven = float(bracket.exchange_stop_trigger_price)
                    except (TypeError, ValueError):
                        proposed = 0.0
                        proven = 0.0
                    if proposed > 0 and abs(proven - proposed) <= 0.025:
                        config["_adaptive_profit_has_ratcheted"] = True
                        config["_adaptive_profit_confirmed_order_id"] = order_id
                        config.pop("_adaptive_profit_pending_confirmation", None)
                        provenance = getattr(bracket, "trade_provenance", None)
                        if isinstance(provenance, dict):
                            trace = provenance.get("adaptive_profit_lock")
                            if isinstance(trace, dict):
                                trace["broker_orderbook_confirmed_stop"] = proven
        if confirmed and (prior_reason or trail_proven):
            LOGGER.info(
                "EXCHANGE_PROTECTIVE_STOP_RECONCILED order_id=%s symbol=%s "
                "trigger=%s quantity=%s prior_reason=%s",
                order_id,
                bracket.symbol,
                bracket.exchange_stop_trigger_price,
                requested_qty,
                prior_reason,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_RECONCILED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                },
            )
            with suppress(Exception):
                self.save_state()
        if not confirmed:
            LOGGER.critical(
                "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED order_id=%s symbol=%s "
                "status=%s expected_qty=%s broker_qty=%s reason=%s",
                order_id,
                bracket.symbol,
                status or "UNKNOWN",
                requested_qty,
                broker_qty,
                reason,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_UNVERIFIED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                    "status": status or "UNKNOWN",
                    "expected_qty": requested_qty,
                    "broker_qty": broker_qty,
                    "reason": reason,
                },
            )
        return confirmed

    def _ensure_exchange_protective_stop(self, bracket: BracketState) -> bool:
        """Prevent concurrent entry-fill callbacks from placing duplicate broker SLs."""
        with self._exchange_stop_modify_mutex:
            return self._ensure_exchange_protective_stop_serialized(bracket)

    def _ensure_exchange_protective_stop_serialized(
        self, bracket: BracketState
    ) -> bool:
        """Arm exactly one exchange-resident SL-limit for a confirmed live position."""
        if (
            not self._exchange_protective_stop_enabled
            or not self._is_live_execution()
            or not bracket.active
            or not bracket.entry_confirmed
            or bracket.remaining_quantity <= 0
            or bracket.sl_trigger_price <= 0
        ):
            return False
        with self._lock:
            existing_stop = bool(bracket.exchange_stop_order_id)
            qty = int(bracket.remaining_quantity)
            if not existing_stop:
                trigger, limit_price = self._exchange_stop_prices(
                    bracket,
                    bracket.sl_trigger_price,
                )
                side = "SELL" if bracket.side == "BUY" else "BUY"
                if (side == "SELL" and limit_price >= trigger) or (
                    side == "BUY" and limit_price <= trigger
                ):
                    bracket.exchange_stop_degraded_reason = "invalid_stop_limit_prices"
                    LOGGER.critical(
                        "EXCHANGE_PROTECTIVE_STOP_INVALID_PRICES symbol=%s "
                        "trigger=%s limit=%s",
                        bracket.symbol,
                        trigger,
                        limit_price,
                    )
                    return False
        if existing_stop:
            recorded_qty = int(bracket.exchange_stop_quantity or 0)
            if recorded_qty <= 0:
                # Legacy restored stops lack quantity provenance. Retain the
                # existing order and require broker reconciliation; do not
                # guess its size or place a duplicate.
                with self._lock:
                    bracket.exchange_stop_degraded_reason = "quantity_unknown"
                return False
            if recorded_qty == qty:
                return self._confirm_exchange_protective_stop(bracket)
            return self._sync_exchange_protective_stop_serialized(bracket)
        try:
            order_id = self.order_manager.place_order(
                symbol=bracket.symbol,
                side=side,
                quantity=qty,
                order_type="SL",
                price=limit_price,
                trigger_price=trigger,
                tag=f"psl_{bracket.entry_order_id[:8]}",
                check_risk=False,
                product=bracket.product,
                intent="EXIT",
                strategy_name="protective_exit",
                linked_entry_order_id=bracket.entry_order_id,
                trade_lifecycle_id=(
                    bracket.trade_lifecycle_id or bracket.entry_order_id
                ),
                bracket_id=bracket.bracket_id,
            )
        except Exception as exc:  # noqa: BLE001 - virtual stop remains active
            order_id = None
            with self._lock:
                bracket.exchange_stop_degraded_reason = (
                    f"placement_exception:{type(exc).__name__}"
                )
            LOGGER.critical(
                "EXCHANGE_PROTECTIVE_STOP_ARM_FAILED bracket_id=%s symbol=%s error=%s",
                bracket.bracket_id,
                bracket.symbol,
                exc,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_ARM_FAILED",
                    "bracket_id": bracket.bracket_id,
                    "symbol": bracket.symbol,
                    "error_type": type(exc).__name__,
                },
            )
        if not order_id:
            with self._lock:
                bracket.exchange_stop_degraded_reason = (
                    bracket.exchange_stop_degraded_reason or "placement_rejected"
                )
            LOGGER.critical(
                "EXCHANGE_PROTECTIVE_STOP_NOT_ARMED bracket_id=%s symbol=%s "
                "trigger=%s limit=%s; software watchdog remains active",
                bracket.bracket_id,
                bracket.symbol,
                trigger,
                limit_price,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_NOT_ARMED",
                    "bracket_id": bracket.bracket_id,
                    "symbol": bracket.symbol,
                    "trigger_price": trigger,
                    "limit_price": limit_price,
                },
            )
            with suppress(Exception):
                self.save_state()
            return False

        stop_id = str(order_id)
        with self._lock:
            bracket.exchange_stop_order_id = stop_id
            bracket.exchange_stop_quantity = qty
            bracket.exchange_stop_trigger_price = trigger
            bracket.exchange_stop_limit_price = limit_price
            bracket.exchange_stop_triggered_at = None
            # Placement acceptance is not broker-resident stop proof.
            # Keep the entry gate blocked until orderbook verification succeeds.
            bracket.exchange_stop_degraded_reason = "broker_stop_placement_unverified"
            bracket.exchange_stop_modify_count = 0
            if stop_id not in bracket.linked_exit_order_ids:
                bracket.linked_exit_order_ids.append(stop_id)
            self._order_to_entry[stop_id] = bracket.entry_order_id
            bracket.updated_at = time.time()
        confirmed = self._confirm_exchange_protective_stop(bracket)
        LOGGER.log(
            logging.INFO if confirmed else logging.CRITICAL,
            ("EXCHANGE_PROTECTIVE_STOP_ARMED" if confirmed
             else "EXCHANGE_PROTECTIVE_STOP_SUBMITTED_UNVERIFIED")
            + " bracket_id=%s order_id=%s "
            "symbol=%s side=%s qty=%s trigger=%s limit=%s",
            bracket.bracket_id,
            stop_id,
            bracket.symbol,
            side,
            qty,
            trigger,
            limit_price,
            extra={
                "event": (
                    "EXCHANGE_PROTECTIVE_STOP_ARMED"
                    if confirmed
                    else "EXCHANGE_PROTECTIVE_STOP_SUBMITTED_UNVERIFIED"
                ),
                "bracket_id": bracket.bracket_id,
                "order_id": stop_id,
                "symbol": bracket.symbol,
                "side": side,
                "quantity": qty,
                "trigger_price": trigger,
                "limit_price": limit_price,
            },
        )
        with suppress(Exception):
            self.save_state()
        return confirmed

    def _sync_exchange_protective_stop(self, bracket: BracketState) -> bool:
        """Serialize canonical exchange-stop ratchets across trailing callbacks."""
        with self._exchange_stop_modify_mutex:
            return self._sync_exchange_protective_stop_serialized(bracket)

    def _sync_exchange_protective_stop_serialized(
        self, bracket: BracketState
    ) -> bool:
        """Coalesce monotonic broker SL ratchets and preserve modification budget."""
        with self._lock:
            if (
                not bracket.active
                or bracket.exit_pending
                or bracket.exit_executed
                or bracket.remaining_quantity <= 0
            ):
                return False
            order_id = str(bracket.exchange_stop_order_id or "").strip()
            if not order_id:
                return False
            # A broker may report the old trigger with TRIGGER PENDING, not
            # only MODIFY PENDING, while an accepted amendment propagates.
            # Every unverified broker-stop status/geometry must be reconciled
            # before another modification can be sent to this order ID.
            unsettled_broker_stop = str(
                bracket.exchange_stop_degraded_reason or ""
            ).startswith(("broker_stop_", "modify_failed"))
            recorded_qty = int(bracket.exchange_stop_quantity or 0)
            quantity_repair_needed = (
                recorded_qty > 0
                and int(bracket.remaining_quantity) != recorded_qty
            )
        broker_proven = not unsettled_broker_stop
        if unsettled_broker_stop:
            broker_proven = self._confirm_exchange_protective_stop(bracket)
            if not broker_proven and not quantity_repair_needed:
                return False
        with self._lock:
            if str(bracket.exchange_stop_order_id or "") != order_id:
                return False
            current_trigger = float(bracket.exchange_stop_trigger_price or 0.0)
            # A late partial fill changes the held quantity immediately.
            # Updating coverage on the SAME broker order ID takes precedence
            # over optional price improvements. Until prior broker geometry
            # is verified, preserve the recorded stop price in that resize.
            requested_sl = bracket.sl_trigger_price if broker_proven else current_trigger
            trigger, limit_price = self._exchange_stop_prices(
                bracket,
                requested_sl,
            )
            modify_count = max(0, int(bracket.exchange_stop_modify_count or 0))
            desired_quantity = int(bracket.remaining_quantity)
            recorded_quantity = int(bracket.exchange_stop_quantity or 0)
            quantity_changed = (
                recorded_quantity > 0 and desired_quantity != recorded_quantity
            )
            max_modifications = self._exchange_protective_stop_max_modifications
            min_delta = max(
                self._exchange_protective_stop_min_ratchet_points,
                abs(current_trigger)
                * self._exchange_protective_stop_min_ratchet_pct
                / 100.0,
            )
            # Once acknowledged, the exchange stop must never be loosened,
            # even if a concurrent or restored virtual state is behind it.
            if current_trigger > 0.0 and (
                (bracket.side == "BUY" and trigger <= current_trigger)
                or (bracket.side == "SELL" and trigger >= current_trigger)
            ):
                if not quantity_changed:
                    return False
                # A quantity-only modification must never loosen broker SL.
                trigger, limit_price = self._exchange_stop_prices(
                    bracket, current_trigger
                )
            delta = abs(trigger - current_trigger)

            if (
                current_trigger > 0.0
                and delta + 1e-9 < min_delta
                and not quantity_changed
            ):
                LOGGER.debug(
                    "EXCHANGE_PROTECTIVE_STOP_COALESCED order_id=%s symbol=%s "
                    "current_trigger=%s desired_trigger=%s delta=%.4f min_delta=%.4f",
                    order_id,
                    bracket.symbol,
                    current_trigger,
                    trigger,
                    delta,
                    min_delta,
                    extra={
                        "event": "EXCHANGE_PROTECTIVE_STOP_COALESCED",
                        "order_id": order_id,
                        "symbol": bracket.symbol,
                        "current_trigger_price": current_trigger,
                        "desired_trigger_price": trigger,
                        "delta": delta,
                        "min_delta": min_delta,
                        "modify_count": modify_count,
                        "max_modifications": max_modifications,
                    },
                )
                return False

            if modify_count >= max_modifications and not quantity_changed:
                bracket.exchange_stop_degraded_reason = "modify_budget_exhausted"
                bracket.updated_at = time.time()
                LOGGER.warning(
                    "EXCHANGE_PROTECTIVE_STOP_MODIFY_BUDGET_EXHAUSTED "
                    "order_id=%s symbol=%s count=%s max=%s "
                    "current_trigger=%s desired_trigger=%s",
                    order_id,
                    bracket.symbol,
                    modify_count,
                    max_modifications,
                    current_trigger,
                    trigger,
                    extra={
                        "event": "EXCHANGE_PROTECTIVE_STOP_MODIFY_BUDGET_EXHAUSTED",
                        "order_id": order_id,
                        "symbol": bracket.symbol,
                        "modify_count": modify_count,
                        "max_modifications": max_modifications,
                        "current_trigger_price": current_trigger,
                        "desired_trigger_price": trigger,
                    },
                )
                with suppress(Exception):
                    self.save_state()
                return False

        modifier = getattr(self.order_manager, "modify_order", None)
        if not callable(modifier):
            with self._lock:
                bracket.exchange_stop_degraded_reason = "modify_unavailable"
            return False
        try:
            changes = {"trigger_price": trigger, "price": limit_price}
            if quantity_changed:
                changes["quantity"] = desired_quantity
            modified = bool(modifier(order_id, **changes))
        except Exception as exc:  # noqa: BLE001
            modified = False
            LOGGER.error(
                "EXCHANGE_PROTECTIVE_STOP_MODIFY_FAILED order_id=%s symbol=%s error=%s",
                order_id,
                bracket.symbol,
                exc,
                exc_info=exc,
            )
        with self._lock:
            if modified:
                # An accepted modify response is not exchange protection.
                # Keep the stop explicitly degraded until exact orderbook proof
                # promotes this revision in _confirm_exchange_protective_stop.
                bracket.exchange_stop_quantity = desired_quantity
                bracket.exchange_stop_trigger_price = trigger
                bracket.exchange_stop_limit_price = limit_price
                bracket.exchange_stop_modify_count = modify_count + 1
                bracket.exchange_stop_degraded_reason = "broker_stop_modify_unverified"
            else:
                bracket.exchange_stop_degraded_reason = "modify_failed"
            bracket.updated_at = time.time()
        if modified:
            LOGGER.info(
                "EXCHANGE_PROTECTIVE_STOP_MODIFY_SUBMITTED order_id=%s symbol=%s "
                "trigger=%s limit=%s count=%s/%s",
                order_id,
                bracket.symbol,
                trigger,
                limit_price,
                modify_count + 1,
                max_modifications,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_MODIFY_SUBMITTED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                    "trigger_price": trigger,
                    "limit_price": limit_price,
                    "modify_count": modify_count + 1,
                    "max_modifications": max_modifications,
                },
            )
        confirmed = self._confirm_exchange_protective_stop(bracket) if modified else False
        if confirmed:
            LOGGER.info(
                "EXCHANGE_PROTECTIVE_STOP_RATCHET_CONFIRMED order_id=%s symbol=%s",
                order_id,
                bracket.symbol,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_RATCHET_CONFIRMED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                },
            )
        with suppress(Exception):
            self.save_state()
        return confirmed

    def _exchange_stop_filled_in_tradebook(
        self, bracket: BracketState, order_id: str
    ) -> bool:
        """Prove a complete exchange stop fill from unique broker trade IDs.

        An unknown order status is never treated as cancelled. A partial fill,
        absent tradebook, or an unknown stop quantity is insufficient proof.
        """
        expected = int(bracket.exchange_stop_quantity or 0)
        broker = getattr(self.order_manager, "_broker", None)
        getter = getattr(broker, "get_order_trades", None)
        if expected <= 0 or not callable(getter):
            return False
        try:
            trades = getter(order_id)
        except Exception as exc:  # noqa: BLE001 - broker proof unavailable
            LOGGER.warning(
                "EXCHANGE_STOP_TRADEBOOK_UNAVAILABLE order_id=%s error=%s",
                order_id,
                exc,
            )
            return False
        if not isinstance(trades, (list, tuple)):
            return False
        seen: set[str] = set()
        filled = 0
        for trade in trades:
            if not isinstance(trade, Mapping) or str(trade.get("order_id") or "") != order_id:
                continue
            trade_id = str(trade.get("trade_id") or "").strip()
            if not trade_id or trade_id in seen:
                continue
            seen.add(trade_id)
            try:
                quantity = int(trade.get("quantity") or 0)
            except (TypeError, ValueError):
                return False
            if quantity <= 0:
                return False
            filled += quantity
        if filled != expected:
            return False
        LOGGER.info(
            "EXCHANGE_PROTECTIVE_STOP_FILL_PROVEN_BY_TRADES order_id=%s "
            "symbol=%s filled_qty=%s",
            order_id,
            bracket.symbol,
            filled,
        )
        return True

    def _prior_day_mis_stop_expired_at_broker(
        self, bracket: BracketState, order_id: str
    ) -> bool:
        """Prove an old regular DAY stop cannot still be active at Kite.

        Requires a prior-session MIS entry, a fresh broker-flat position, and
        an uncached current-day broker orderbook that excludes the exact ID.
        Never use this fallback for same-day, NRML, or unknown broker state.
        """
        if bracket.product != "MIS":
            return False
        broker = getattr(self.order_manager, "_broker", None)
        get_orders = getattr(broker, "get_orders", None)
        if not callable(get_orders):
            return False
        try:
            now = datetime.now(ZoneInfo("Asia/Kolkata"))
            timestamps = [float(bracket.created_at)]
            if bracket.entry_fill_ts is not None:
                timestamps.append(float(bracket.entry_fill_ts))
            if any(
                value <= 0
                or datetime.fromtimestamp(value, tz=now.tzinfo).date() >= now.date()
                for value in timestamps
            ):
                return False
            if self._authoritative_position_quantity(
                bracket.symbol, product=bracket.product
            ) != 0:
                return False
            orders = get_orders(allow_cache_fallback=False)
        except Exception:  # noqa: BLE001 - missing broker proof is not expiry
            return False
        if not isinstance(orders, list) or any(
            not isinstance(order, Mapping) for order in orders
        ):
            return False
        if any(
            str(order.get("order_id") or order.get("id") or "") == order_id
            for order in orders
        ):
            return False
        LOGGER.info(
            "EXCHANGE_PROTECTIVE_DAY_STOP_EXPIRED_CONFIRMED order_id=%s "
            "symbol=%s broker_flat=True fresh_day_orderbook=True",
            order_id,
            bracket.symbol,
        )
        return True

    def _retire_exchange_protective_stop(
        self,
        bracket: BracketState,
        *,
        reason: str,
    ) -> str:
        """Return absent/cancelled/filled/unresolved for the resting broker stop."""
        with self._lock:
            order_id = str(bracket.exchange_stop_order_id or "").strip()
        if not order_id:
            return "absent"

        # A completed prior-session MIS/DAY bracket can outlive Kite's
        # per-order history: its old order ID returns HTTP 404 the next day.
        # Check fresh, uncached broker orders AND broker-flat exposure before
        # calling the historical ID endpoint. Never apply this to same-day
        # orders, NRML positions, an open broker stop, or unavailable evidence.
        if (
            reason == "broker_position_flat"
            and self._prior_day_mis_stop_expired_at_broker(bracket, order_id)
        ):
            return "expired"

        status = self._get_broker_order_status(order_id)
        status_text = str((status or {}).get("status") or "").strip().upper()
        if status_text in _FILLED_STATUSES:
            return "filled"
        if status_text in _CANCELLED_STATUSES:
            with self._lock:
                self._clear_exchange_stop_locked(bracket)
                bracket.updated_at = time.time()
            return "cancelled"
        if (
            reason == "broker_position_flat"
            and status_text in {"", "UNKNOWN"}
            and self._exchange_stop_filled_in_tradebook(bracket, order_id)
        ):
            return "filled"

        # A prior-day regular MIS/DAY order cannot remain exchange-active.
        # Require a fresh broker snapshot and uncached day orderbook before
        # pruning a legacy bracket with unavailable historical fill records.
        if (
            reason == "broker_position_flat"
            and status_text in {"", "UNKNOWN"}
            and self._prior_day_mis_stop_expired_at_broker(bracket, order_id)
        ):
            return "expired"

        # The same broker order may already be the confirmed terminal exit,
        # even when a later order-status lookup returns UNKNOWN (e.g. after
        # the broker tradebook was reconciled). Never try to cancel a proven
        # filled stop. Do not trust local state alone or override an OPEN order.
        if (
            reason == "broker_position_flat"
            and status_text in {"", "UNKNOWN"}
            and str(bracket.exit_order_id or "") == order_id
            and bracket.close_source == "broker_fill"
            and bracket.exit_state == BracketExitLifecycle.CLOSED.value
            and bracket.position_flat_confirmed
            and bracket.exit_executed
            and int(bracket.remaining_quantity) == 0
            and bracket.closed_at is not None
            and bracket.exit_price is not None
        ):
            LOGGER.info(
                "EXCHANGE_PROTECTIVE_STOP_FILL_RECOVERED order_id=%s symbol=%s "
                "reason=confirmed_terminal_broker_fill",
                order_id,
                bracket.symbol,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_FILL_RECOVERED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                },
            )
            return "filled"

        # Do not disarm an exchange stop when neither history nor the exact
        # broker orderbook proves that it is presently working.  An unknown
        # status followed by a successful cancel can create a naked position.
        if status_text not in {"OPEN", "TRIGGER PENDING"}:
            with self._lock:
                bracket.exchange_stop_degraded_reason = (
                    f"cancel_preflight_unverified:{status_text or 'unknown'}"
                )
            LOGGER.critical(
                "EXCHANGE_STOP_CANCEL_PREFLIGHT_UNVERIFIED order_id=%s symbol=%s status=%s",
                order_id,
                bracket.symbol,
                status_text or "UNKNOWN",
            )
            return "unresolved"

        cancel = getattr(self.order_manager, "cancel_order", None)
        if not callable(cancel):
            with self._lock:
                bracket.exchange_stop_degraded_reason = "cancel_unavailable"
            return "unresolved"
        try:
            cancel(order_id)
        except Exception as exc:  # noqa: BLE001
            LOGGER.error(
                "EXCHANGE_PROTECTIVE_STOP_CANCEL_FAILED order_id=%s symbol=%s "
                "reason=%s error=%s",
                order_id,
                bracket.symbol,
                reason,
                exc,
                exc_info=exc,
            )

        status = self._get_broker_order_status(order_id)
        status_text = str((status or {}).get("status") or "").strip().upper()
        if status_text in _FILLED_STATUSES:
            return "filled"
        if (
            reason == "broker_position_flat"
            and status_text in {"", "UNKNOWN"}
            and self._exchange_stop_filled_in_tradebook(bracket, order_id)
        ):
            return "filled"
        if status_text in _CANCELLED_STATUSES:
            with self._lock:
                self._clear_exchange_stop_locked(bracket)
                bracket.updated_at = time.time()
            LOGGER.info(
                "EXCHANGE_PROTECTIVE_STOP_CANCELLED order_id=%s symbol=%s reason=%s",
                order_id,
                bracket.symbol,
                reason,
                extra={
                    "event": "EXCHANGE_PROTECTIVE_STOP_CANCELLED",
                    "order_id": order_id,
                    "symbol": bracket.symbol,
                    "reason": reason,
                },
            )
            with suppress(Exception):
                self.save_state()
            return "cancelled"

        with self._lock:
            bracket.exchange_stop_degraded_reason = (
                f"cancel_unconfirmed:{status_text or 'unknown'}"
            )
        LOGGER.critical(
            "EXCHANGE_PROTECTIVE_STOP_CANCEL_UNCONFIRMED order_id=%s symbol=%s "
            "reason=%s status=%s",
            order_id,
            bracket.symbol,
            reason,
            status_text or "UNKNOWN",
            extra={
                "event": "EXCHANGE_PROTECTIVE_STOP_CANCEL_UNCONFIRMED",
                "order_id": order_id,
                "symbol": bracket.symbol,
                "reason": reason,
                "status": status_text or "UNKNOWN",
            },
        )
        return "unresolved"

    def _promote_filled_exchange_stop(
        self,
        bracket: BracketState,
        *,
        reason: str,
    ) -> bool:
        """Make a filled resting stop the canonical exit order and reconcile it."""
        with self._lock:
            order_id = str(bracket.exchange_stop_order_id or "").strip()
            if not order_id:
                return False
            bracket.exit_order_id = order_id
            bracket.pending_exit_order_id = order_id
            bracket.exit_order_type = "SL"
            # Broker-confirmed stop fill, not a competing local exit intent,
            # is the authoritative terminal exit classification.
            if reason and reason != "exchange_protective_stop_fill":
                bracket.trade_provenance = dict(bracket.trade_provenance or {})
                bracket.trade_provenance["stop_fill_prior_intent"] = reason
            bracket.exit_reason = "exchange_protective_stop_fill"
            bracket.exit_pending = True
            bracket.exit_in_progress = False
            bracket.exit_submission_inflight = False
            bracket.exit_intent = "EXIT"
            bracket.expected_exit_side = "SELL" if bracket.side == "BUY" else "BUY"
            bracket.expected_exit_qty = int(bracket.remaining_quantity)
            bracket.exit_state = BracketExitLifecycle.EXIT_ORDER_SUBMITTED.value
            bracket.entry_status = bracket.exit_state
            bracket.updated_at = time.time()
        return bool(
            self._reconcile_exit_state(
                bracket,
                requested_by="exchange_protective_stop_fill",
            )
        )

    def _prepare_exchange_stop_for_exit(
        self,
        bracket: BracketState,
        *,
        reason: str,
        now: float,
    ) -> bool:
        """Return True while the resting exchange stop owns the reducing order."""
        with self._lock:
            order_id = str(bracket.exchange_stop_order_id or "").strip()
        if not order_id:
            return False

        status = self._get_broker_order_status(order_id)
        status_text = str((status or {}).get("status") or "").strip().upper()
        if status_text in _FILLED_STATUSES:
            self._promote_filled_exchange_stop(bracket, reason=reason)
            return True
        if status_text in _CANCELLED_STATUSES:
            with self._lock:
                self._clear_exchange_stop_locked(bracket)
                bracket.updated_at = time.time()
            return False

        # A rearmed stop remains the sole reducing order during exit backoff,
        # but its broker fill must still be recognized immediately.
        with self._lock:
            waiting_for_exit = not (
                bracket.exit_order_id or bracket.pending_exit_order_id
            ) and (
                (
                    bracket.next_exit_attempt_at is not None
                    and now < float(bracket.next_exit_attempt_at)
                )
                or (
                    bracket.exit_state
                    == BracketExitLifecycle.EXIT_FAILED_ESCALATED.value
                    and not self._exit_continue_retry_after_escalation
                )
            )
            if waiting_for_exit:
                self._log_exit_pending_summary_locked(bracket, now)
                return True

        upper_reason = str(reason or "").upper()
        hard_stop = any(
            token in upper_reason
            for token in ("HARD_SL_BREACH", "WATCHDOG_HARD_SL", "FORCED_SL_EXIT")
        )
        if hard_stop:
            with self._lock:
                exchange_trigger = float(
                    bracket.exchange_stop_trigger_price or 0.0
                )
                virtual_trigger = float(bracket.sl_trigger_price or 0.0)
                exchange_stop_current = (
                    bracket.exchange_stop_degraded_reason is None
                    and abs(exchange_trigger - virtual_trigger) < 0.025
                )
                if exchange_stop_current and bracket.exchange_stop_triggered_at is None:
                    bracket.exchange_stop_triggered_at = now
                triggered_at = (
                    float(bracket.exchange_stop_triggered_at)
                    if bracket.exchange_stop_triggered_at is not None
                    else now
                )
            if (
                exchange_stop_current
                and now - triggered_at
                < self._exchange_protective_stop_grace_seconds
            ):
                self._log_throttled(
                    "info",
                    f"exchange_stop_grace:{bracket.bracket_id}",
                    0.25,
                    "EXCHANGE_PROTECTIVE_STOP_GRACE bracket_id=%s order_id=%s "
                    "symbol=%s elapsed=%.3f grace=%.3f",
                    bracket.bracket_id,
                    order_id,
                    bracket.symbol,
                    now - triggered_at,
                    self._exchange_protective_stop_grace_seconds,
                )
                return True

        outcome = self._retire_exchange_protective_stop(bracket, reason=reason)
        if outcome == "filled":
            self._promote_filled_exchange_stop(bracket, reason=reason)
            return True
        if outcome == "unresolved":
            return True
        return False

    def _mark_persistence_degraded(
        self,
        reason: str,
        error: Exception | None = None,
    ) -> None:
        self._persistence_degraded_reason = str(reason)
        LOGGER.critical(
            "BRACKET_PERSISTENCE_DEGRADED reason=%s path=%s error=%s",
            reason,
            self._state_storage_path,
            error,
            extra={
                "event": "BRACKET_PERSISTENCE_DEGRADED",
                "reason": str(reason),
                "path": self._state_storage_path,
                "error_type": type(error).__name__ if error is not None else None,
            },
        )
        self._notify_event(
            "BRACKET_PERSISTENCE_DEGRADED",
            {
                "reason": str(reason),
                "path": self._state_storage_path,
                "message": "Protective exits continue; new entries are frozen until durable state is healthy.",
            },
        )

    def _clear_persistence_degraded(self) -> None:
        self._persistence_degraded_reason = None
        self._last_persist_success_at = time.time()

    def _authoritative_position_snapshot(self) -> PositionSnapshot:
        broker = getattr(self.order_manager, "_broker", None)
        getter = getattr(broker, "get_positions", None) if broker is not None else None
        if not callable(getter):
            raise PositionSnapshotError("broker get_positions is unavailable")
        return decode_position_snapshot(getter())

    def _authoritative_position_quantity(
        self, symbol: str, *, product: str | None = None
    ) -> int:
        snapshot = self._authoritative_position_snapshot()
        return abs(int(snapshot.quantity_for(normalize_symbol(symbol), product=product)))

    def _decode_restored_bracket(
        self,
        entry_id: str,
        payload: Mapping[str, Any],
    ) -> BracketState:
        def finite_float(name: str, value: Any, minimum: float = 0.0) -> float:
            try:
                result = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{entry_id}: invalid {name}") from exc
            if not math.isfinite(result) or result < minimum:
                raise ValueError(f"{entry_id}: invalid {name}")
            return result

        stored_id = str(payload.get("entry_order_id") or entry_id).strip()
        if stored_id != str(entry_id):
            raise ValueError(f"{entry_id}: entry id mismatch")
        symbol = normalize_symbol(str(payload.get("symbol") or ""))
        if not symbol:
            raise ValueError(f"{entry_id}: symbol missing")
        quantity = int(payload.get("quantity") or 0)
        requested_quantity = int(
            payload.get("requested_entry_quantity", quantity) or 0
        )
        remaining = int(payload.get("remaining_quantity", quantity) or 0)
        confirmed_quantity = int(payload.get("broker_confirmed_entry_quantity") or 0)
        if (
            quantity <= 0
            or requested_quantity < quantity
            or remaining < 0
            or remaining > quantity
            or not 0 <= confirmed_quantity <= quantity
        ):
            raise ValueError(f"{entry_id}: invalid quantity state")
        trailing_config = payload.get("trailing_config") or {}
        if not isinstance(trailing_config, Mapping):
            raise ValueError(f"{entry_id}: invalid trailing config")
        raw_targets = payload.get("tp_levels") or []
        if isinstance(raw_targets, (str, bytes, Mapping)):
            raise ValueError(f"{entry_id}: invalid target list")
        targets: list[TargetLevel] = []
        for index, raw_target in enumerate(raw_targets):
            if not isinstance(raw_target, Mapping):
                raise ValueError(f"{entry_id}: invalid target {index}")
            target_qty = int(raw_target.get("quantity") or 0)
            target_price = finite_float("target price", raw_target.get("price"))
            if target_qty <= 0 or target_qty > quantity or target_price <= 0:
                raise ValueError(f"{entry_id}: invalid target {index}")
            targets.append(
                TargetLevel(
                    price=target_price,
                    quantity=target_qty,
                    executed=bool(raw_target.get("executed", False)),
                    name=str(raw_target.get("name") or "TP"),
                )
            )
        entry_price = finite_float("entry price", payload.get("entry_price"))
        state = BracketState(
            entry_order_id=stored_id,
            symbol=symbol,
            side=str(payload.get("side") or ""),
            quantity=quantity,
            requested_entry_quantity=requested_quantity,
            broker_confirmed_entry_quantity=confirmed_quantity,
            entry_price=entry_price,
            sl_trigger_price=finite_float(
                "stop loss", payload.get("sl_trigger_price", 0.0)
            ),
            tp_trigger_price=finite_float(
                "take profit", payload.get("tp_trigger_price", 0.0)
            ),
            initial_sl_trigger_price=finite_float(
                "initial stop loss",
                payload.get(
                    "initial_sl_trigger_price",
                    payload.get("sl_trigger_price", 0.0),
                ),
            ),
            remaining_quantity=remaining,
            tp_levels=targets,
            is_virtual=bool(payload.get("is_virtual", True)),
            active=bool(payload.get("active", True)),
            trailing_enabled=bool(payload.get("trailing_enabled", False)),
            trailing_config=dict(trailing_config),
            virtual_sl_id=str(payload.get("virtual_sl_id") or f"vsl_{stored_id}"),
            highest_ltp=finite_float(
                "highest ltp", payload.get("highest_ltp", entry_price)
            ),
            lowest_ltp=finite_float(
                "lowest ltp", payload.get("lowest_ltp", entry_price)
            ),
            last_ltp=finite_float("last ltp", payload.get("last_ltp", entry_price)),
            previous_ltp=finite_float(
                "previous ltp",
                payload.get("previous_ltp", payload.get("last_ltp", entry_price)),
            ),
            tag=payload.get("tag"),
            product=str(payload.get("product") or "MIS"),
            trade_provenance=dict(payload.get("trade_provenance") or {}),
            linked_exit_order_ids=[
                str(value)
                for value in payload.get("linked_exit_order_ids", []) or []
                if str(value or "").strip()
            ],
            exchange_stop_order_id=(
                str(payload.get("exchange_stop_order_id") or "").strip() or None
            ),
            exchange_stop_quantity=max(
                0, int(payload.get("exchange_stop_quantity") or 0)
            ),
            exchange_stop_trigger_price=(
                finite_float(
                    "exchange stop trigger",
                    payload.get("exchange_stop_trigger_price"),
                )
                if payload.get("exchange_stop_trigger_price") is not None
                else None
            ),
            exchange_stop_limit_price=(
                finite_float(
                    "exchange stop limit",
                    payload.get("exchange_stop_limit_price"),
                )
                if payload.get("exchange_stop_limit_price") is not None
                else None
            ),
            exchange_stop_triggered_at=(
                finite_float(
                    "exchange stop triggered at",
                    payload.get("exchange_stop_triggered_at"),
                )
                if payload.get("exchange_stop_triggered_at") is not None
                else None
            ),
            exchange_stop_degraded_reason=(
                str(payload.get("exchange_stop_degraded_reason") or "").strip()
                or None
            ),
            exchange_stop_modify_count=max(
                0, int(payload.get("exchange_stop_modify_count") or 0)
            ),
            created_at=finite_float(
                "created at", payload.get("created_at", time.time())
            ),
            updated_at=finite_float(
                "updated at", payload.get("updated_at", time.time())
            ),
            exit_executed=bool(payload.get("exit_executed", False)),
            pending_exit_order_id=payload.get("pending_exit_order_id"),
            exit_in_progress=bool(payload.get("exit_in_progress", False)),
            entry_confirmed=bool(
                payload.get("entry_confirmed", payload.get("active", True))
            ),
            monitoring_only=bool(payload.get("monitoring_only", False)),
            entry_status=str(
                payload.get("entry_status")
                or ("ACTIVE" if payload.get("active", True) else "PENDING_ENTRY")
            ),
            exit_state=str(
                payload.get("exit_state")
                or (
                    BracketExitLifecycle.OPEN_ACTIVE.value
                    if payload.get("active", True)
                    else BracketExitLifecycle.OPEN_PENDING_FILL.value
                )
            ),
            exit_order_id=payload.get("exit_order_id")
            or payload.get("pending_exit_order_id"),
            exit_correlation_id=payload.get("exit_correlation_id"),
            entry_fill_price=payload.get("entry_fill_price"),
            entry_fill_ts=(
                finite_float("entry fill ts", payload.get("entry_fill_ts"))
                if payload.get("entry_fill_ts") is not None
                else None
            ),
            exit_reason=payload.get("exit_reason"),
            exit_triggered_at=payload.get("exit_triggered_at"),
            exit_submitted_at=payload.get("exit_submitted_at"),
            exit_arrival_price=payload.get("exit_arrival_price"),
            exit_quote_bid=payload.get("exit_quote_bid"),
            exit_quote_ask=payload.get("exit_quote_ask"),
            exit_order_type=payload.get("exit_order_type"),
            exit_market_fallback=bool(payload.get("exit_market_fallback", False)),
            exit_rejected_attempts=int(
                payload.get("exit_rejected_attempts", 0) or 0
            ),
            exit_attempt_count=int(payload.get("exit_attempt_count", 0) or 0),
            last_exit_attempt_at=payload.get("last_exit_attempt_at"),
            last_exit_error=payload.get("last_exit_error"),
            exit_pending=bool(payload.get("exit_pending", False)),
            next_exit_attempt_at=payload.get("next_exit_attempt_at"),
            last_exit_summary_at=float(payload.get("last_exit_summary_at", 0.0) or 0.0),
            closed_at=payload.get("closed_at"),
            position_flat_confirmed=bool(payload.get("position_flat_confirmed", False)),
            flat_nonterminal_since_utc=payload.get("flat_nonterminal_since_utc")
            or payload.get("_flat_nonterminal_since_utc"),
            close_source=payload.get("close_source"),
            exit_price=payload.get("exit_price"),
            escalated_at=payload.get("escalated_at"),
            _market_escalation_fired=bool(
                payload.get("market_escalation_fired", False)
            ),
            _atr_warning_logged=bool(payload.get("atr_warning_logged", False)),
            ledger_realized_pnl=payload.get("ledger_realized_pnl"),
            _ledger_pending_entry_price=payload.get("ledger_pending_entry_price"),
            _ledger_pending_exit_order_id=payload.get("ledger_pending_exit_order_id"),
            _ledger_pending_exit_quantity=int(
                payload.get("ledger_pending_exit_quantity", 0) or 0
            ),
            _ledger_pending_exit_price=payload.get("ledger_pending_exit_price"),
            _ledger_pending_exit_target=payload.get("ledger_pending_exit_target"),
            _ledger_release_hook_fired=bool(
                payload.get("ledger_release_hook_fired", False)
            ),
            _filled_exit_sync_started_at=float(
                payload.get("filled_exit_sync_started_at", 0.0) or 0.0
            ),
            _filled_exit_sync_order_id=payload.get("filled_exit_sync_order_id"),
            _last_exit_reconcile_at=float(
                payload.get("last_exit_reconcile_at", 0.0) or 0.0
            ),
            last_processed_tick_id=payload.get("last_processed_tick_id"),
            last_trail_price=payload.get("last_trail_price"),
            trail_revision=int(payload.get("trail_revision", 0) or 0),
        )
        return state

    def _get_storage_path(self) -> Path:
        """Return durable state storage; ephemeral fallback is forbidden in LIVE."""
        configured = Path(os.getenv("DATA_DIR", "data")) / "virtual_brackets.json"
        try:
            configured.parent.mkdir(parents=True, exist_ok=True)
            probe = configured.parent / f".bracket_write_test_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            resolved_parent = configured.parent.resolve()
            normalized_parent = str(resolved_parent).replace("\\", "/").lower()
            temp_root = Path(tempfile.gettempdir()).resolve()
            durable = True
            if normalized_parent.startswith("/tmp"):
                durable = False
            elif any(
                part.lower().startswith(("pytest-", ".pytest-"))
                for part in resolved_parent.parts
            ):
                durable = False
            elif resolved_parent == temp_root or temp_root in resolved_parent.parents:
                durable = False
            if self._is_live_execution() and not durable:
                raise OSError("LIVE bracket state cannot use ephemeral /tmp storage")
            self._state_storage_path = str(configured)
            self._state_storage_durable = durable
            return configured
        except (OSError, PermissionError) as exc:
            if self._is_live_execution():
                self._state_storage_path = str(configured)
                self._state_storage_durable = False
                raise OSError(
                    f"durable bracket storage unavailable: {configured}"
                ) from exc
            fallback = Path("/tmp") / "virtual_brackets.json"
            fallback.parent.mkdir(parents=True, exist_ok=True)
            self._state_storage_path = str(fallback)
            self._state_storage_durable = False
            LOGGER.warning(
                "BRACKET_STORAGE_EPHEMERAL_FALLBACK path=%s error=%s",
                fallback,
                exc,
                extra={
                    "event": "BRACKET_STORAGE_EPHEMERAL_FALLBACK",
                    "path": str(fallback),
                },
            )
            return fallback

    def save_state(self) -> None:
        """Atomically persist one versioned coherent bracket snapshot."""
        temp_path: Path | None = None
        try:
            path = self._get_storage_path()
            with self._lock:
                payload = {
                    "schema_version": 2,
                    "saved_at": time.time(),
                    "brackets": {
                        entry_id: bracket.to_dict()
                        for entry_id, bracket in self._brackets.items()
                    },
                    "exit_rescue_attempts": dict(
                        getattr(self, "_exit_rescue_attempts", {})
                    ),
                    "exit_order_open_since": dict(
                        getattr(self, "_exit_order_open_since", {})
                    ),
                }
                snapshots = list(self._brackets.values())
            temp_path = path.with_suffix(
                f"{path.suffix}.tmp.{threading.get_ident()}.{time.time_ns()}"
            )
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
            try:
                directory_fd = os.open(str(path.parent), os.O_RDONLY)
            except OSError:
                directory_fd = None
            if directory_fd is not None:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            self._clear_persistence_degraded()
        except Exception as exc:
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink()
            self._mark_persistence_degraded("snapshot_write_failed", exc)
            raise

        for bracket in snapshots:
            self._log_bracket_event(
                "BRACKET_SNAPSHOT",
                bracket,
                meta={
                    "active": bracket.active,
                    "sl_trigger_price": bracket.sl_trigger_price,
                    "tp_trigger_price": bracket.tp_trigger_price,
                    "remaining_quantity": bracket.remaining_quantity,
                    "exit_executed": bracket.exit_executed,
                    "pending_exit_order_id": bracket.pending_exit_order_id,
                    "storage_durable": self._state_storage_durable,
                },
            )

    def load_state(self) -> bool:
        """Restore a complete bracket snapshot atomically before watchdog startup."""
        path = self._get_storage_path()
        if not path.exists():
            LOGGER.info("No bracket state file found - starting fresh")
            return False
        try:
            decoded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(decoded, Mapping):
                raise ValueError("bracket state payload must be an object")
            if "brackets" in decoded:
                version = int(decoded.get("schema_version", 0) or 0)
                if version not in {1, 2}:
                    raise ValueError(f"unsupported bracket state schema {version}")
                records = decoded.get("brackets")
                rescue_attempts = decoded.get("exit_rescue_attempts") or {}
                open_since = decoded.get("exit_order_open_since") or {}
            else:
                records = decoded
                rescue_attempts = {}
                open_since = {}
            if not isinstance(records, Mapping):
                raise ValueError("bracket records must be an object")
            if not isinstance(rescue_attempts, Mapping) or not isinstance(
                open_since, Mapping
            ):
                raise ValueError("bracket recovery maps are invalid")

            temp_brackets: Dict[str, BracketState] = {}
            temp_order_map: Dict[str, str] = {}
            temp_symbol_map: Dict[str, List[str]] = {}
            for raw_entry_id, record in records.items():
                entry_id = str(raw_entry_id).strip()
                if not entry_id or not isinstance(record, Mapping):
                    raise ValueError(f"invalid bracket record {raw_entry_id!r}")
                bracket = self._decode_restored_bracket(entry_id, record)
                temp_brackets[entry_id] = bracket
                temp_order_map[entry_id] = entry_id
                for linked_order_id in bracket.linked_exit_order_ids:
                    temp_order_map[str(linked_order_id)] = entry_id
                if bracket.exchange_stop_order_id:
                    temp_order_map[str(bracket.exchange_stop_order_id)] = entry_id
                temp_symbol_map.setdefault(bracket.symbol, []).append(entry_id)
            parsed_rescue = {
                str(key): int(value) for key, value in rescue_attempts.items()
            }
            parsed_open_since = {
                str(key): float(value) for key, value in open_since.items()
            }
            with self._lock:
                self._brackets = temp_brackets
                self._order_to_entry = temp_order_map
                self._symbol_map = temp_symbol_map
                if hasattr(self, "_exit_rescue_attempts"):
                    self._exit_rescue_attempts = parsed_rescue
                if hasattr(self, "_exit_order_open_since"):
                    self._exit_order_open_since = parsed_open_since
            self._clear_persistence_degraded()
            self._recovery_degraded_reason = None
            if self._exchange_protective_stop_enabled and self._is_live_execution():
                for restored in temp_brackets.values():
                    if (
                        not restored.active
                        or not restored.entry_confirmed
                        or restored.remaining_quantity <= 0
                    ):
                        continue
                    if not restored.exchange_stop_order_id:
                        restored.exchange_stop_degraded_reason = (
                            "restore_missing_exchange_stop"
                        )
                        LOGGER.critical(
                            "BRACKET_RESTORE_STOP_UNVERIFIED entry_id=%s "
                            "symbol=%s reason=restore_missing_exchange_stop",
                            restored.entry_order_id,
                            restored.symbol,
                        )
                    else:
                        # Do not trust persisted order IDs/quantities. Read back
                        # broker order status; never place another SELL on restart.
                        self._confirm_exchange_protective_stop(restored)
            LOGGER.info(
                "BRACKET_STATE_RESTORED count=%s path=%s",
                len(temp_brackets),
                path,
                extra={
                    "event": "BRACKET_STATE_RESTORED",
                    "count": len(temp_brackets),
                    "path": str(path),
                },
            )
            self._resubscribe_restored_brackets()
            self._sync_active_bracket_symbols_to_mdm()
            return True
        except Exception as exc:
            self._mark_persistence_degraded("snapshot_restore_failed", exc)
            raise

    def _resubscribe_restored_brackets(self) -> None:
        """Resubscribe to market data for all restored brackets."""
        if not self._market_data:
            LOGGER.warning("Cannot resubscribe: MarketDataManager not available")
            return

        unique_symbols = set()
        with self._lock:
            for bracket in self._brackets.values():
                if bracket.active and bracket.remaining_quantity > 0:
                    unique_symbols.add(bracket.symbol)

        for symbol in unique_symbols:
            try:
                # Create callback closure for this symbol
                # NOTE: market_data.subscribe passes a tick dict, NOT (sym, ltp)
                def tick_callback(tick_data: dict, _sym=symbol) -> None:
                    try:
                        ltp = (
                            tick_data.get("ltp")
                            or tick_data.get("last_price")
                            or tick_data.get("price")
                        )
                        if ltp and float(ltp) > 0:
                            exchange_ts = tick_exchange_epoch(tick_data)
                            self.on_tick(
                                _sym, float(ltp), exchange_ts, tick=tick_data
                            )
                    except Exception as e:
                        LOGGER.exception("Unhandled exception", exc_info=True)
                        raise

                # Register with market data manager
                if hasattr(self._market_data, "subscribe"):
                    self._market_data.subscribe(symbol, tick_callback)
                elif hasattr(self._market_data, "register_callback"):
                    self._market_data.register_callback(symbol, tick_callback)

                LOGGER.info(f"🔔 Resubscribed {symbol} to market data feed")

            except Exception as e:
                LOGGER.error(f"Failed to resubscribe {symbol}: {e}")

        if unique_symbols:
            LOGGER.info(f"✅ Resubscribed {len(unique_symbols)} symbols to market data")

    def attach_orphan_position(
        self, symbol: str, side: str, qty: int, entry_price: float
    ) -> str:
        """
        Wraps an existing naked position in a protective bracket.
        Called by Runner when 'ORPHAN GUARD' triggers.
        """
        symbol = normalize_symbol(symbol)
        if self._reconcile_lock.locked():
            return ""

        # Orphan adoption is a recovery path, never a second bracket authority.
        # If a non-terminal bracket already owns this symbol, return that
        # canonical identity without calculating or logging alternate SL/TP.
        with self._lock:
            owner = _existing_owner(self, symbol)
        if owner is not None:
            owner_id = str(getattr(owner, "entry_order_id", "") or "")
            LOGGER.info(
                "ORPHAN_ADOPTION_SKIPPED_MANAGED symbol=%s existing=%s",
                symbol,
                owner_id,
                extra={
                    "event": "ORPHAN_ADOPTION_SKIPPED_MANAGED",
                    "symbol": symbol,
                    "existing_entry_order_id": owner_id,
                },
            )
            return owner_id

        # ── FIX: use symbol-stable ID so repeated adoption attempts hit the
        # dedup path in register_virtual_bracket (which updates triggers on an
        # existing bracket) instead of creating a fresh bracket every second.
        # Timestamp-based oids bypassed dedup and filled _symbol_map with dead
        # brackets, causing is_symbol_managed() to always return False.
        oid = f"orphan_{symbol}"
        now = time.time()
        last_attempt = self._orphan_retry_last_attempt.get(symbol)
        if last_attempt is not None and (now - last_attempt) < 10:
            return oid
        if self._orphan_retry_count.get(symbol, 0) >= 3:
            LOGGER.error("Orphan adoption disabled after max retries: %s", symbol)
            return oid

        # 1. Dynamic ATR Calculation (if provider available)
        atr = max(entry_price * 0.005, 1.0)
        try:
            if self._atr_provider:
                calc_atr = None
                if hasattr(self._atr_provider, "get_current_atr"):
                    calc_atr = self._atr_provider.get_current_atr(symbol)
                elif hasattr(self._atr_provider, "get_atr"):
                    atr_snapshot = self._atr_provider.get_atr(symbol)
                    calc_atr = getattr(atr_snapshot, "value", atr_snapshot)
                if calc_atr and float(calc_atr) > 0:
                    atr = float(calc_atr)
        except Exception as exc:
            self._orphan_retry_count[symbol] = (
                self._orphan_retry_count.get(symbol, 0) + 1
            )
            self._orphan_retry_last_attempt[symbol] = now
            LOGGER.exception("[CRITICAL FAILURE]", exc_info=True)
            raise

        # 2. Define Rescue Levels (1.5x Risk / 3.0x Reward)
        # Handle 'BUY'/'LONG' vs 'SELL'/'SHORT'
        is_long = _normalize_bracket_side(side) == "BUY"

        if is_long:
            sl = entry_price - (atr * 0.7)
            tp = entry_price + (atr * 3.0)
        else:
            sl = entry_price + (atr * 0.7)
            tp = entry_price - (atr * 3.0)

        # 3. Register as IMMEDIATELY ACTIVE
        self.register_virtual_bracket(
            order_id=oid,
            symbol=symbol,
            side="BUY" if is_long else "SELL",
            qty=abs(qty),
            price=entry_price,
            sl=sl,
            tp=tp,
            tag="orphan_recovery",
            trailing_atr_mult=1.5,
            activate_immediately=True,  # 🟢 Critical: It's already live
        )

        self._orphan_retry_count.pop(symbol, None)
        self._orphan_retry_last_attempt.pop(symbol, None)
        LOGGER.warning(
            f"🧯 ORPHAN ATTACHED: {symbol} | Entry={entry_price:.2f} | "
            f"SL={sl:.2f} | TP={tp:.2f} | ID={oid}"
        )
        return oid

    def create_bracket(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        quantity: int,
        strategy: str = "auto",
        order_id: str | None = None,
        confirmed_position: bool = False,
    ) -> str:
        """
        Create a virtual bracket with specified SL/TP levels.

        This is an alias method that provides the API expected by runner.py.
        Unlike attach_orphan_position(), this uses the SPECIFIED SL/TP values
        rather than auto-calculating them from ATR.

        Args:
            symbol: Trading symbol (e.g., "NIFTY2620324650CE")
            side: "LONG", "SHORT", "BUY", or "SELL"
            entry_price: Entry price for the position
            stop_loss: Stop loss price (must be > 0)
            take_profit: Take profit price (must be > 0)
            quantity: Position size (will use absolute value)
            strategy: Strategy name for tagging (default: "auto")
            order_id: Optional specific order ID (auto-generated if None)

        Returns:
            The order_id (entry_id) used for bracket registration.

        Example:
            >>> bm.create_bracket(
            ...     symbol="NIFTY2620324650CE",
            ...     side="LONG",
            ...     entry_price=165.0,
            ...     stop_loss=155.0,
            ...     take_profit=180.0,
            ...     quantity=65,
            ...     strategy="VWAP_Pro"
            ... )
        """
        import time

        # Normalize side to LONG/SHORT
        normalized_side = _normalize_bracket_side(side)
        if normalized_side == "BUY":
            normalized_side = "LONG"
        elif normalized_side == "SELL":
            normalized_side = "SHORT"

        # Validate side
        if normalized_side not in ("LONG", "SHORT"):
            LOGGER.warning(
                f"⚠️ create_bracket: Invalid side '{side}', defaulting to LONG"
            )
            normalized_side = "LONG"

        # Auto-generate order_id if not provided
        if not order_id:
            safe_symbol = symbol.replace(":", "_")[:20]
            order_id = f"bracket_{int(time.time() * 1000)}_{safe_symbol}"

        # Validate SL/TP (use defaults if invalid)
        if stop_loss <= 0:
            LOGGER.warning(
                f"⚠️ create_bracket: Invalid SL={stop_loss}, using 5% default"
            )
            stop_loss = (
                entry_price * 0.95 if normalized_side == "BUY" else entry_price * 1.05
            )

        if take_profit <= 0:
            LOGGER.warning(
                f"⚠️ create_bracket: Invalid TP={take_profit}, using 10% default"
            )
            take_profit = (
                entry_price * 1.10 if normalized_side == "BUY" else entry_price * 0.90
            )

        # Register the bracket
        self.register_virtual_bracket(
            order_id=order_id,
            symbol=symbol,
            side=normalized_side,
            qty=abs(quantity),
            price=entry_price,
            sl=stop_loss,
            tp=take_profit,
            tag=strategy,
            trailing_atr_mult=1.5,  # Enable ATR-based trailing
            activate_immediately=confirmed_position,
        )

        LOGGER.info(
            f"✅ create_bracket: {symbol} | {normalized_side} | "
            f"Entry={entry_price:.2f} | SL={stop_loss:.2f} | TP={take_profit:.2f} | "
            f"ID={order_id}"
        )

        return order_id

    # ═══════════════════════════════════════════════════════════════════════════
    # ✅ FIX: Add get_bracket_by_symbol() for Symbol-Based Lookup
    # ═══════════════════════════════════════════════════════════════════════════

    def get_bracket_by_symbol(self, symbol: str) -> Optional[BracketState]:
        """
        Get the first active bracket for a given symbol.

        This is different from get_bracket(entry_id) which looks up by order_id.
        Use this when you have a symbol but not the order_id.

        Args:
            symbol: Trading symbol (e.g., "NIFTY2620324650CE")

        Returns:
            BracketState if found and active, None otherwise.

        Example:
            >>> bracket = bm.get_bracket_by_symbol("NIFTY2620324650CE")
            >>> if bracket:
            ...     print(f"SL: {bracket.sl_trigger_price}")
        """
        with self._lock:
            entry_ids = self._symbol_map.get(symbol, [])

            # First pass: Look for active brackets
            for entry_id in entry_ids:
                bracket = self._brackets.get(entry_id)
                if bracket and bracket.active and bracket.remaining_quantity > 0:
                    return bracket

            # Second pass: Look for any bracket (even inactive)
            for entry_id in entry_ids:
                bracket = self._brackets.get(entry_id)
                if bracket and bracket.remaining_quantity > 0:
                    return bracket

            return None

    def reactivate_bracket_after_rejected_exit(
        self, symbol: str, rejected_order_id: str, reason: str
    ) -> bool:
        """Reactivate a bracket whose exit order was REJECTED or CANCELLED by the broker.

        Called by OrderManager._handle_order_rejected / on_order_update(CANCELLED)
        when Zerodha rejects or cancels an exit order.  Without this, the bracket
        stays permanently dead and the open position has zero SL protection.

        Args:
            symbol: Normalised trading symbol.
            rejected_order_id: The order_id that was rejected/cancelled.
            reason: Human-readable rejection reason for logging.

        Returns:
            True if a bracket was found and reactivated; False otherwise.
        """
        sym = normalize_symbol(symbol)
        with self._lock:
            entry_ids = self._symbol_map.get(sym, [])
            for entry_id in entry_ids:
                bracket = self._brackets.get(entry_id)
                if bracket is None:
                    continue
                if bracket.remaining_quantity <= 0:
                    continue
                # Match by pending_exit_order_id when possible; fall back to any
                # bracket marked exit_executed that still has remaining quantity.
                is_match = bracket.pending_exit_order_id == rejected_order_id or (
                    bracket.exit_executed and bracket.pending_exit_order_id is None
                )
                if not is_match:
                    continue

                # Reactivate for retry on next tick / watchdog cycle.
                bracket.exit_executed = False
                bracket.active = True
                bracket.pending_exit_order_id = None
                # Clear exit cooldown so the very next tick can retry.
                self._exit_cooldowns.pop(entry_id, None)
                LOGGER.critical(
                    "🔁 EXIT ORDER %s REJECTED/CANCELLED for %s (qty=%s, reason=%s) "
                    "— bracket REACTIVATED for retry.",
                    rejected_order_id,
                    sym,
                    bracket.remaining_quantity,
                    reason,
                )
                return True
        return False

    def get_all_brackets_for_symbol(self, symbol: str) -> List[BracketState]:
        """
        Get all brackets (active and inactive) for a given symbol.

        Args:
            symbol: Trading symbol

        Returns:
            List of BracketState objects (may be empty).
        """
        with self._lock:
            entry_ids = self._symbol_map.get(symbol, [])
            brackets = []
            for entry_id in entry_ids:
                bracket = self._brackets.get(entry_id)
                if bracket:
                    brackets.append(bracket)
            return brackets

    def has_active_bracket(self, symbol: str) -> bool:
        """
        Quick check if a symbol has any active bracket.

        This is an alias for is_symbol_managed() for clarity.

        Args:
            symbol: Trading symbol

        Returns:
            True if symbol has at least one active bracket with remaining quantity.
        """
        return self.is_symbol_managed(symbol)
