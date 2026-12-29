"""Central market data manager: the single owner of ticks and OHLC history.

Runtime role:
- Receives broker ticks (WebSocket/REST), maintains the live quote cache
  including validated top-of-book shape and finite broker-supplied VWAP
  provenance (never LTP substitutes), and routes ticks/history to CandleEngine.
- Fans ticks out to subscribers via the message bus.
- Performs broker history fetch/backfill (ensure_history) into the per-symbol
  CandleEngine registry used as the finalized-OHLC SSOT.
- Fast WebSocket receipt caching refuses retired option/futures tokens and
  cannot demote a validated exchange-time quote to an unverified arrival.
- Preserves queued subscription generation through final normalization and cache writes.
- Accepted market time and original receipt time bound quote freshness; raw
  transport batches cannot renew authoritative feed age. Current-generation WS
  receipt counts survive cache rejection and expire on original ingress time.
- Rejects wrong-token and retired-generation queued ticks before candle mutation;
  preserves original ingress receipt time through normalized quote delivery.
- Verifies reconnect from fresh current-generation required-symbol WS receipts;
  drains bounded ordered batches on a dedicated serial worker rather than the
  shared asyncio executor, and exports bounded latency percentiles (worker
  dispatch/await samples are per batch; individual tick samples remain per tick).
- Teardown closes tick-drain admission before awaiting its owned task.
- Restricts replay capture to the exchange session, without gating live quotes;
  async shutdown settles the normalized writer after owned producers stop.
- Owns native bounded ingress (including pre-loop buffering); legacy hardening
  must not replace it. Buffers before loop attachment without scheduling against
  a fictitious loop. REST fallback cannot count as WebSocket receipt proof.
- Pre-queue raw receipt capture uses ReplayArchive; default on for recorded LIVE
  sessions, with explicit opt-out and disk reserve. Capture failure invalidates
  research only. _capture_raw_ws_ingress returns a source-issued receipt pointer
  for exact normalized replay linkage, not persistence proof; the pointer is
  excluded from quote cache and subscriber delivery. Preserve far-tick FIFO
  bursts within existing drain headroom;
  overload still coalesces low-priority work. Replay snapshots include explicit
  token-bound lifecycle generations; discarded requeues release reservations.
- Basket commits and subscription reconciliation union entry tokens with the
  full protected universe (open positions, active brackets, pending orders,
  and quarantined broker exposures) fetched outside MDM's lock, preserve
  protected symbol-token mappings, retain subscriptions on incomplete position
  snapshots, and initialize or repair token-bound
  subscription generations without resetting healthy active feeds.
- Health-monitor RuntimeErrors and scout REST 401/403 errors degrade quote
  API availability with interruptible backoff instead of calling os._exit(1),
  keeping WebSocket feeds and active position protection alive.
- Base has_fresh_ws_ltp fails closed without valid broker timestamp quality.

Position in the pipeline:
    core/app.py → THIS FILE (market_data_manager.py)
    → data/data_hub.py → strategies/runner.py

Owns / does NOT own:
- Owns: tick cache, read-only CandleEngine OHLC projection, broker history
  fetch, tick fan-out, the committed active-contract basket's futures symbol
  and same-loop canonical-history lock/inflight ownership; completed simulation
  loops may hand off only after all hydration tasks finish, never concurrently.
  (read via the basket).
- Does NOT own: contract selection (InstrumentManager owns that) and strategy
  logic. MDM returns the active future from the committed basket only.

Safe-edit notes:
- CandleEngine is the SSOT for history and live OHLC. DataHub is a read
  facade over MDM and stores no history; never reintroduce a parallel history
  cache elsewhere.
- get_ohlc_bars normalizes the symbol via _bar_symbol_key; keep symbol
  normalization consistent so bar counts agree across the readiness chain.
"""

from __future__ import annotations

import asyncio
import heapq
import inspect
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from random import uniform
from typing import (
    Any,
    Callable,
    Deque,
    Iterable,
    Literal,
    Mapping,
    Sequence,
    cast,
)

import pandas as pd

from nifty_scalper_bot.config.defaults import DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB
from nifty_scalper_bot.config.env_utils import parse_int_env
from nifty_scalper_bot.core.message_bus import Message, MessageType
from nifty_scalper_bot.data.candle_engine import (
    CandleEngine,
    CandleHistoryConflictError,
)
from nifty_scalper_bot.data.market_data_policy import MarketDataPolicy
from nifty_scalper_bot.data.normalizers import normalize_history_row
from nifty_scalper_bot.data.source import DataIntegrityError
from nifty_scalper_bot.data.time_contract import (
    coerce_market_timestamp,
    normalize_market_tick_timestamp,
)
from nifty_scalper_bot.data.validator import validate_tick
from nifty_scalper_bot.execution.readiness import (
    evaluate_quote_readiness,
    quote_timestamp_quality_allows_hard_readiness,
    resolve_quote_bid_ask_spread,
    top_book_level,
)
from nifty_scalper_bot.infra.metrics import METRICS
from nifty_scalper_bot.instruments.active_contracts import (
    canonical_nifty_future_symbol,
    is_nifty_future_expired,
)
from nifty_scalper_bot.streaming.websocket_manager import ConnectionState
from nifty_scalper_bot.utils.async_helpers import safe_task
from nifty_scalper_bot.utils.env import get_str
from nifty_scalper_bot.utils.errors import BrokerAuthenticationError, BrokerError
from nifty_scalper_bot.utils.log_throttle import (
    log_on_change,
)
from nifty_scalper_bot.utils.log_throttle import (
    log_throttled as log_throttled_live,
)
from nifty_scalper_bot.utils.logging import get_logger, get_tracer_logger, log_throttled
from nifty_scalper_bot.utils.market_hours import (
    MarketState,
    get_market_state,
    get_market_session_state,
    get_runtime_market_mode,
    post_market_market_data_summary_seconds,
    post_market_quiet_mode_enabled,
    stale_threshold_for_symbol,
)
from nifty_scalper_bot.utils.metrics import Counter
from nifty_scalper_bot.utils.serialization import to_json_safe
from nifty_scalper_bot.utils.symbols import (
    canonical as shared_canonical_symbol,
    enforce_canonical,
    normalize_symbol,
)


def _should_skip_live_nifty_candle(symbol: str, tick_ts: datetime) -> bool:
    """Quarantine off-session NIFTY OHLC in LIVE; never suppress the quote.

    Timestamp classification uses the broker observation's event time rather
    than processing wall-clock time. Delayed in-session ticks and validated
    historical bars from earlier NSE sessions remain eligible.
    """
    mode = str(os.getenv("EXECUTION_MODE", "")).strip().upper()
    # The broker-free E2E runner may retain ENABLE_LIVE for production-parity
    # fixtures; its explicit simulation mode must never be treated as live.
    if mode in {"LIVE_SIMULATION", "SIMULATION", "SHADOW", "PAPER", "BACKTEST"}:
        return False
    # The deterministic E2E fixture deliberately uses EXECUTION_MODE=LIVE
    # while proving a broker-free path. Its historical warmup starts before
    # NSE opening. Exempt only the explicitly isolated test broker, never a
    # real-money process or an ordinary LIVE deployment.
    test_mode = os.getenv("NSB_TEST_MODE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    simulated = os.getenv("BROKER_SIMULATION", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    real_broker_allowed = os.getenv("ALLOW_REAL_BROKER", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if test_mode and simulated and not real_broker_allowed:
        return False
    live = mode == "LIVE" or any(
        os.getenv(flag, "").strip().lower() in {"1", "true", "yes", "on"}
        for flag in ("ENABLE_LIVE", "ENABLE_LIVE_TRADING")
    )
    if not live:
        return False
    normalized = str(symbol or "").strip().upper()
    nifty = normalized.startswith("NFO:NIFTY") or normalized in {
        "NSE:NIFTY",
        "NSE:NIFTY 50",
        "NSE:NIFTY50",
    }
    if not nifty:
        return False
    return get_market_session_state(tick_ts) != "open"


HistoryImportReason = Literal[
    "startup_bootstrap",
    "hydration",
    "live_gap_fill",
    "recovery",
    "recovery_gap_fill",
    "runner_seed",
    "manual",
]


@dataclass(frozen=True)
class HistoryImportResult:
    """Structured per-symbol result for CandleEngine historical imports."""

    symbol: str
    status: Literal[
        "success_new_bars",
        "success_idempotent",
        "failed_validation",
        "finalized_candle_conflict",
    ]
    accepted_rows: int
    returned_rows: int
    stored_rows: int
    idempotent_rows: int = 0
    validation_rejected_rows: int = 0
    conflicting_rows: int = 0
    imported_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    final_cache_rows: int = 0
    error: str | None = None
    reason: HistoryImportReason = "hydration"

    @property
    def success(self) -> bool:
        return self.status in {"success_new_bars", "success_idempotent"}

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# NOTE: resolver is attached at runtime by app.py (ctx.market_data_manager._resolver).
# InstrumentManager is used as the resolver (Any type accepted).

TickCallback = Callable[[dict[str, Any]], None]

_EXPIRY_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%d-%b-%Y",
    "%d-%b-%Y %H:%M",
    "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y %H:%M:%S.%f",
    "%d %b %Y",
    "%d %b %Y %H:%M",
    "%d %b %Y %H:%M:%S",
    "%d-%m-%Y",
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y %H:%M:%S",
)

_COMPACT_EXPIRY_FORMATS: tuple[str, ...] = ("%d%b%Y", "%d%b%y")
_NIFTY_FUT_RE = re.compile(r"^NIFTY\d{2}[A-Z]{3}FUT$")

_logger = get_tracer_logger(__name__)


@dataclass(slots=True)
class MarketSnapshot:
    """Normalized symbol snapshot for strategy quality gating."""

    symbol: str
    canonical_symbol: str
    ltp: float | None
    bid: float | None
    ask: float | None
    mid: float | None
    tick_age_s: float | None
    source: str
    real_ticks_last_60s: int
    latest_candle_provisional: bool
    latest_candle_synthetic: bool
    ohlc_valid: bool
    depth_available: bool = False
    bid_missing: bool = False
    ask_missing: bool = False
    bid_ask_source: str = "missing"
    tradable_quote: bool = False


@dataclass(slots=True)
class ResolvedInstrument:
    """Resolved instrument details. Args: symbol. Returns: normalized payload. Raises: none."""

    canonical_symbol: str
    broker_symbol: str
    instrument_token: int | None
    exchange: str
    tradingsymbol: str


@dataclass(frozen=True, slots=True)
class HydrationResult:
    """Structured result for canonical historical hydration requests."""

    symbol: str
    interval: str
    role: str | None
    phase: str | None
    reason: str
    required_bars: int
    target_bars: int
    cached_before: int
    cached_after: int
    broker_fetch_started: bool
    joined_inflight: bool
    broker_fetch_observed: bool
    fetched_rows: int
    accepted_rows: int
    minimum_ready: bool
    target_ready: bool
    failure_reason: str | None = None

    @property
    def success(self) -> bool:
        """Compatibility: operational success means minimum readiness."""
        return self.minimum_ready

    @property
    def fetch_requested(self) -> bool:
        """Compatibility alias for callers/tests that predate broker_fetch_started."""
        return self.broker_fetch_started


@dataclass(frozen=True)
class PollingPolicy:
    """Polling policy values. Args: settings. Returns: policy. Raises: none."""

    context_stale_seconds: float = 30.0
    option_stale_seconds: float = 60.0
    interval_seconds: float = 1.0
    max_symbols: int = 12
    error_log_throttle_seconds: float = 30.0

    @classmethod
    def from_settings(cls, settings: Any | None) -> "PollingPolicy":
        """Build policy from settings. Args: settings. Returns: policy. Raises: none."""
        if settings is None:
            return cls()
        return cls(
            context_stale_seconds=float(
                getattr(settings, "poll_context_stale_seconds", 30.0)
            ),
            option_stale_seconds=float(
                getattr(settings, "poll_option_stale_seconds", 60.0)
            ),
            interval_seconds=float(getattr(settings, "poll_interval_seconds", 1.0)),
            max_symbols=int(getattr(settings, "poll_max_symbols", 12)),
            error_log_throttle_seconds=float(
                getattr(settings, "poll_error_log_throttle_seconds", 30.0)
            ),
        )


@dataclass(frozen=True)
class FuturesContextRotationResult:
    symbol: str | None
    old_symbol: str | None
    rotated: bool
    unresolved: bool
    reason: str
    source: str


def canonical_symbol(symbol: str) -> str:
    """Canonicalize symbols (including NIFTY spot aliases) to EXCHANGE:SYMBOL."""
    normalized = enforce_canonical(normalize_symbol(str(symbol or "")))
    alias = normalized.replace(" ", "")
    if alias in {"NSE:NIFTY50", "NIFTY50"} or normalized in {
        "NSE:NIFTY 50",
        "NIFTY 50",
    }:
        return "NSE:NIFTY"
    return normalized


def _parse_instrument_expiry(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed_dt = value
    elif isinstance(value, date):
        parsed_dt = datetime.combine(value, datetime.min.time())
    else:
        text = str(value).strip()
        parsed_dt = None
        for fmt in _EXPIRY_FORMATS + _COMPACT_EXPIRY_FORMATS:
            try:
                parsed_dt = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed_dt is None:
            try:
                maybe = pd.to_datetime(text, utc=True, errors="coerce")
                if pd.isna(maybe):
                    return None
                parsed_dt = maybe.to_pydatetime()
            except Exception:
                return None
    if parsed_dt.tzinfo is None:
        return parsed_dt.replace(tzinfo=timezone.utc)
    return parsed_dt.astimezone(timezone.utc)


def _is_nifty_index_future_row(row: Mapping[str, Any]) -> bool:
    exchange = str(row.get("exchange") or "").upper()
    segment = str(row.get("segment") or "").upper()
    instrument_type = str(row.get("instrument_type") or row.get("type") or "").upper()
    name = str(row.get("name") or "").upper()
    tradingsymbol = str(row.get("tradingsymbol") or row.get("symbol") or "").upper()
    if "NFO" not in {exchange, segment} and "NFO" not in segment:
        return False
    if instrument_type not in {"FUT", "FUTIDX"}:
        return False
    if name and name != "NIFTY":
        return False
    return bool(_NIFTY_FUT_RE.match(tradingsymbol))


class MarketDataManager:
    """Central hub for normalized market data with subscriber fan-out."""

    _native_candle_queue_reservation_owner = True

    _native_candle_flush_lifecycle_owner = True

    _tick_accounting_hardening_installed = True

    _native_tick_ingress_owner = True

    _native_live_ws_receipt_owner = True

    def __init__(
        self,
        broker: Any = None,
        websocket: Any = None,
        settings: dict | None = None,
        *,
        cache_len: int = 1000,
        resolver: Any = None,
        **kwargs,
    ) -> None:
        """
        MarketDataManager constructor.
        """
        self._external_tick_handler: Callable[[dict[str, Any]], None] | None = None
        self._replay_capture_lock = threading.RLock()
        self._replay_archive: Any | None = None
        self._raw_ws_receipts_total = 0
        raw_capture_default = (
            "true"
            if os.getenv("EXECUTION_MODE", "").upper() == "LIVE"
            and os.getenv("REPLAY_CAPTURE_ENABLED", "true").lower() == "true"
            else "false"
        )
        self._raw_ingress_enabled = os.getenv(
            "REPLAY_RAW_INGRESS_ENABLED", raw_capture_default
        ).lower() in {"true", "1", "yes", "on"}
        self._raw_ingress_lock = threading.Lock()
        self._raw_ingress_archive: Any | None = None
        self._raw_ingress_count_by_day: dict[str, int] = {}
        self._raw_ingress_capture_errors = 0
        self._raw_ingress_day: str | None = None
        self._replay_snapshot_key: tuple[str, str, int, int] | None = None
        self._replay_history_revision = 0
        self.replay_metadata_provider: Callable[[], dict[str, Any]] | None = None
        self._broker = broker
        self._rest_client = broker
        self._websocket = websocket
        # FIX: Explicitly assign self._ws for internal use
        self._ws = websocket
        self._settings = settings or {}
        self._md_policy = MarketDataPolicy.from_env()
        self._resolver = resolver
        self._logger = get_logger(__name__)
        # FIX: Initialize cache_len before it is used
        # Per-symbol tick/OHLC deque length. A 1-minute scalper only needs the
        # current session, not 1000 raw ticks per symbol, which bloated RAM on the
        # 1.9GB Lightsail host (~10 symbols x 1000 full-mode tick dicts). Default to
        # an intraday-sized 250; raise via MDM_TICK_CACHE_LEN if ever needed.
        try:
            _env_cache_len = int(os.getenv("MDM_TICK_CACHE_LEN", "0") or 0)
        except (TypeError, ValueError):
            _env_cache_len = 0
        if _env_cache_len > 0:
            self._cache_len = _env_cache_len
        elif cache_len != 1000:
            # An explicit non-default value was passed by the caller; honor it.
            self._cache_len = cache_len
        else:
            self._cache_len = 250

        # FIX: Initialize duplicate window (Missing in your file, causing the crash)
        self._duplicate_window = self._parse_float_env(
            "MDM_DUPLICATE_WINDOW_SEC", default=1.0, minimum=0.0
        )

        self._subscribers: dict[str, set[TickCallback]] = defaultdict(set)
        self._bar_subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._latest_ticks: dict[str, dict[str, Any]] = {}
        self._raw_tick_history: dict[str, Deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._cache_len)
        )
        self._token_by_symbol: dict[str, int] = {}
        self._symbol_by_token: dict[int, str] = {}
        self._desired_tokens: set[int] = set()
        self._symbol_to_token: dict[str, int] = {}
        self._token_to_symbol: dict[int, str] = {}
        self._last_signature: dict[
            str, tuple[tuple[float | None, float | None, float | None], float]
        ] = {}
        self._last_tick_wallclock: dict[str, float] = {}
        self._last_quote_ts_ms: dict[str, float] = {}
        self._last_mid: dict[str, tuple[float, float]] = {}
        self._lock = threading.RLock()
        self._authoritative_tick_lock = threading.Lock()
        self._account_lock = threading.RLock()
        self._last_tick_source: dict[str, str] = {}
        self._last_tick_hash: dict[str, int] = {}
        self._tick_cache: dict[str, dict[str, Any]] = {}
        self._tick_counter = 0
        self._tick_accounting_inflight_batch_size = 0
        self._mdm_selected_tick_count = 0
        self._last_mdm_selected_tick_at: float = 0.0
        self._last_tick_log_time = time.monotonic()
        self._last_tick_time: dict[str, float] = {}
        self._tick_bus: Any | None = None
        self._main_loop: asyncio.AbstractEventLoop | None = None
        self._async_dispatch_drops = 0
        self._last_async_drop_log = time.monotonic()
        self._ws_connected = False
        self._last_ws_tick_mono: float = 0.0
        self._last_raw_ws_receive_mono: float | None = None
        self._last_raw_ws_receive_by_token: dict[int, dict[str, Any] | float] = {}
        self._last_raw_ws_receive_by_symbol: dict[str, dict[str, Any] | float] = {}
        self._last_valid_live_tick_mono: dict[str, float] = {}
        self._live_ws_receipts_60s: dict[str, deque[float]] = {}
        self._required_symbol_since_mono: dict[str, float] = {}
        self._required_symbol_missing_grace_sec = self._parse_float_env(
            "MDM_REQUIRED_SYMBOL_MISSING_GRACE_SECONDS", default=15.0, minimum=0.0
        )
        self._symbol_recovery_cooldown_s = self._parse_float_env(
            "MDM_SYMBOL_RECOVERY_COOLDOWN_SECONDS", default=30.0, minimum=1.0
        )
        self._zombie_market_was_open: bool | None = None
        self._subscription_divergence_since_mono: float | None = None
        self._last_symbol_level_recovery_mono: float | None = None
        self._symbol_recovery_attempt_state: dict[str, dict[str, Any]] = {}
        self._global_restart_suppressed_last_mono: dict[str, float] = {}
        self._event_loop_lag_seconds: float = 0.0
        self._hydration_status: dict[str, str] = {}
        self._hydration_log_ts: dict[str, float] = {}
        self._last_hb_mono: float | None = None
        self._heartbeat_callbacks: list[Callable[[float], None]] = []
        self._fallback_enabled = False
        self.bus = None
        self._poll_jitter_pct = 0.0
        self._poll_batch_ceiling = 0
        # Read-only completed-candle projection derived exclusively from CandleEngine.
        self._ohlc: dict[str, Deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=self._cache_len)
        )
        self._engines: dict[str, CandleEngine] = {}
        self._candle_metrics: dict[str, float] = defaultdict(float)
        self._candle_queue_watermarks: dict[str, pd.Timestamp] = {}
        self._candle_projection_diagnostics: dict[
            str, dict[str, float | int | None]
        ] = {}
        self._last_history_import_result: HistoryImportResult | None = None
        self._last_history_import_result_by_symbol: dict[str, HistoryImportResult] = {}
        self._last_hydration_result_by_symbol: dict[str, HydrationResult] = {}
        self._last_historical_ts: dict[str, float] = {}
        self._last_tick_ts: dict[str, float] = {}
        self._last_cumulative_volume_by_symbol: dict[str, float] = {}
        self._volume_baseline_by_identity: dict[
            tuple[str, int | None, int, int], dict[str, Any]
        ] = {}
        self._last_tick_snapshot: dict[str, dict[str, Any]] = {}
        self._readiness_requirements: dict[str, Any] = {}
        self._last_readiness_state: dict[str, Any] = {
            "hard_ready": False,
            "spot_ready": False,
            "missing_hard": [],
        }
        self._quote_api_available = True
        self._quote_api_error: str | None = None
        self._quote_api_last_checked_at: float | None = None
        self._quote_direct_miss_count: dict[str, int] = {}
        self._quote_direct_miss_until: dict[str, float] = {}
        self._quote_direct_miss_reason: dict[str, str] = {}
        self._quote_direct_miss_cooldown_seconds = float(
            os.getenv("MDM_QUOTE_SYMBOL_MISS_COOLDOWN_SECONDS", "45") or "45"
        )
        self._spot_ready_logged = False
        self._spot_refresh_last_attempt_mono: float = 0.0
        # Bounded queue: drops oldest when full so a stall in the async
        # consumer never grows memory without bound. Size 10 000 is ~8 s
        # of headroom at 1 000 tps.
        self._tick_queue_maxsize = self._parse_int_env(
            "MDM_TICK_QUEUE_MAX", default=10_000, minimum=1_000
        )
        self._tick_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=self._tick_queue_maxsize
        )
        self._tick_queue_dropped = 0
        self._tick_queue_priority_drops: dict[str, int] = defaultdict(int)
        self._tick_queue_priority_coalesced: dict[str, int] = defaultdict(int)
        self._last_tick_queue_full_log = 0.0
        self._last_bus_priority_summary_ts = 0.0
        self._bus_priority_counts: dict[str, int] = defaultdict(int)
        self._bus_backpressure_counts: dict[str, int] = {}
        self._bus_backpressure_drops_by_priority: dict[str, int] = defaultdict(int)
        self._bus_backpressure_coalesced_by_priority: dict[str, int] = defaultdict(int)
        self._bus_latest_coalesced_ticks: dict[str, dict[str, Any]] = {}
        self._last_open_position_priority_log: dict[str, float] = {}
        self._position_manager: Any | None = None
        self._open_position_symbols: set[str] = set()
        self._active_bracket_symbols: set[str] = set()
        self._priority_context_cached_at = 0.0
        self._priority_context_ttl_s = self._parse_float_env(
            "MDM_PRIORITY_CONTEXT_TTL_SECONDS", default=0.25, minimum=0.01
        )
        self._cached_open_position_symbols: set[str] = set()
        self._cached_selected_option_symbols: set[str] = set()
        self._cached_near_atm_symbols: set[str] = set()
        self._cached_spot_future_symbols: set[str] = set()
        self._tick_consumer_task: asyncio.Task[None] | None = None
        self._candle_flush_task: asyncio.Task[None] | None = None
        self._candle_flush_interval_s = self._parse_float_env(
            "MDM_CANDLE_FLUSH_INTERVAL_SECONDS", default=1.0, minimum=0.25
        )
        self._candle_flush_grace_s = self._parse_float_env(
            "MDM_CANDLE_FLUSH_GRACE_SECONDS", default=1.5, minimum=0.0
        )
        self._last_candle_flush_log_mono = 0.0
        self._pending_tick_lock = threading.Lock()
        self._pending_tick_queues: dict[str, Deque[dict[str, Any]]] = defaultdict(deque)
        self._pending_far_ticks: dict[str, dict[str, Any]] = {}
        self._pending_tick_count = 0
        self._pending_tick_oldest_heap: list[tuple[float, int, str]] = []
        self._pending_tick_heap_seq = 0
        self._pending_heap_compactions_total = 0
        self._pending_heap_repairs_total = 0
        self._tick_drain_scheduled = False
        self._tick_drain_start_pending = False
        self._tick_drain_task: asyncio.Task[None] | None = None
        self._tick_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="nifty-mdm-tick"
        )
        self._tick_drain_stopping = False
        self._tick_drain_batch_size = self._parse_int_env(
            "MDM_TICK_DRAIN_BATCH", default=100, minimum=10
        )
        # Thread id of the loop that owns tick draining. Captured in
        # set_event_loop() and refreshed inside the drain, because
        # set_event_loop() may legitimately be called from a different thread
        # than the one that later runs the loop.
        self._event_loop_thread_id: int | None = None
        self._tick_drain_budget_s = self._parse_float_env(
            "MDM_TICK_DRAIN_BUDGET_SECONDS", default=0.008, minimum=0.001
        )
        # Total wall-clock budget for ONE drain invocation. The per-batch
        # budget above only yields with `await asyncio.sleep(0)`, which
        # re-queues this task immediately; under continuous tick inflow the
        # batch is never empty, so the task would never return and would
        # monopolise the event-loop ready queue, starving timers (observed as
        # EVENT_LOOP_LAG_HIGH up to ~2.3s with a drain active). Returning lets
        # the loop take a clean pass; the `finally` block below reschedules
        # immediately when ticks remain, so no tick is lost or delayed beyond
        # one loop iteration.
        self._tick_drain_invocation_budget_s = self._parse_float_env(
            "MDM_TICK_DRAIN_INVOCATION_BUDGET_SECONDS", default=0.05, minimum=0.005
        )
        # Bound per-invocation fanout regardless of the queue size. Scheduling
        # the next drain preserves ordered delivery and gives other callbacks
        # an opportunity to run even when each worker tick is expensive.
        self._tick_drain_invocation_max_ticks = self._parse_int_env(
            "MDM_TICK_DRAIN_INVOCATION_MAX_TICKS", default=3, minimum=1
        )
        self._tick_drain_callbacks_scheduled = 0
        self._tick_drain_callbacks_completed = 0
        self._tick_drain_callbacks_cancelled = 0
        self._last_drain_duration_ms = 0.0
        self._tick_pending_max_seen = 0
        self._tick_coalesced_total = 0
        self._tick_submitted_total = 0
        self._tick_processed_total = 0
        self._tick_dropped_total = 0
        self._slow_tick_stage_stats: dict[str, dict[str, Any]] = {}
        # Sample every processed tick, not just >50/100ms warnings; bounded,
        # thread-safe telemetry from the existing serial tick worker.
        self._tick_latency_lock = threading.Lock()
        self._tick_latency_samples: dict[str, deque[float]] = {}
        self._tick_coalesced_by_priority: dict[str, int] = defaultdict(int)
        self._tick_dropped_by_reason: dict[str, int] = defaultdict(int)
        self._tick_dropped_by_priority: dict[str, int] = defaultdict(int)
        self._tick_max_active_drains = 0
        self._tick_active_drains = 0
        # Canonical data-pipeline overload state (evidence: pending backlog +
        # oldest pending tick age). While overloaded, NEW ENTRIES are blocked
        # via the runner guard; protective exits, bracket monitoring and
        # reconciliation are untouched.
        self._overload_enter_pending = self._parse_int_env(
            "MDM_TICK_OVERLOAD_PENDING", default=1000, minimum=50
        )
        self._overload_exit_pending = max(10, int(self._overload_enter_pending * 0.5))
        self._overload_enter_oldest_ms = self._parse_float_env(
            "MDM_TICK_OVERLOAD_OLDEST_MS", default=2000.0, minimum=100.0
        )
        self._overload_exit_oldest_ms = max(50.0, self._overload_enter_oldest_ms * 0.4)
        self._pipeline_overloaded = False
        self._overload_since_mono: float | None = None
        # Deprecated compatibility hooks remain below; no OS thread consumes asyncio.Queue.
        self._account_snapshot: dict[str, float] = {}
        self._account_updated_at: float = 0.0
        self._tracked_symbols: set[str] = set()
        self._suspended_context_symbols: set[str] = set()
        self._suspended_context_symbol_until: dict[str, float] = {}
        self._active_subscribed_symbols: set[str] = set()
        self._active_contract_basket: Any | None = None
        self._active_basket_reseed_inflight: set[str] = set()
        self._symbols_with_tick: set[str] = set()
        self._ticks_received_per_symbol: dict[str, int] = defaultdict(int)
        self._tick_stats: dict[str, int] = defaultdict(int)
        self._last_tick_stats_log = time.monotonic()
        self._last_tick_rate_snapshot_at = time.monotonic()
        self._last_tick_rate_snapshot: dict[str, int] = {}
        self._account_cache_ttl = self._parse_float_env(
            "MDM_ACCOUNT_CACHE_TTL", default=60.0, minimum=1.0
        )
        self._account_segment = _resolve_account_segment()

        self._margin_lock = threading.RLock()
        self._margin_snapshot: dict[str, Any] | None = None
        self._last_margin_refresh: float = 0.0
        self.latest_ticks: list[dict[str, Any]] = []
        self.last_tick_time = 0.0
        self._stale_threshold_seconds = self._parse_float_env(
            "MDM_STALE_THRESHOLD_SECONDS", default=10.0, minimum=1.0
        )
        self._critical_symbol_stale_seconds = self._parse_float_env(
            "MDM_CRITICAL_SYMBOL_STALE_SECONDS", default=30.0, minimum=1.0
        )
        self._option_stale_seconds = self._parse_float_env(
            "MDM_OPTION_STALE_SECONDS", default=60.0, minimum=1.0
        )
        self._polling_policy = PollingPolicy.from_settings(settings)
        self._poll_error_last_log: dict[str, float] = {}
        self._canonical_history_lock = asyncio.Lock()
        self._canonical_history_inflight_lock = asyncio.Lock()
        self._canonical_history_inflight: dict[
            tuple[str, str], tuple[int, asyncio.Task[list[dict[str, Any]]]]
        ] = {}
        self._last_history_request_ts = 0.0
        self._canonical_history_min_interval_sec = float(
            getattr(settings, "history_min_interval_sec", 1.2)
            if settings is not None
            else 1.2
        )
        self._logger.info(
            "POLL_POLICY_READY context_stale=%s option_stale=%s interval=%s max_symbols=%s",
            self._polling_policy.context_stale_seconds,
            self._polling_policy.option_stale_seconds,
            self._polling_policy.interval_seconds,
            self._polling_policy.max_symbols,
            extra={"event": "POLL_POLICY_READY"},
        )
        self._poll_fallback_count = 0
        self._ltp_stale_seconds = self._parse_float_env(
            "MDM_LTP_STALE_SECONDS", default=5.0, minimum=1.0
        )
        self._index_ltp_stale_seconds = self._parse_float_env(
            "MDM_INDEX_LTP_STALE_SECONDS", default=120.0, minimum=1.0
        )
        self._offmarket_index_ltp_stale_seconds = self._parse_float_env(
            "MDM_OFFMARKET_INDEX_LTP_STALE_SECONDS", default=3600.0, minimum=60.0
        )
        self._option_ltp_stale_seconds = self._parse_float_env(
            "MDM_OPTION_LTP_STALE_SECONDS", default=30.0, minimum=1.0
        )
        self._future_ltp_stale_seconds = self._parse_float_env(
            "MDM_FUTURE_LTP_STALE_SECONDS", default=60.0, minimum=1.0
        )
        self._generic_ltp_stale_seconds = self._parse_float_env(
            "MDM_GENERIC_LTP_STALE_SECONDS", default=60.0, minimum=1.0
        )
        self._ltp_stale_warn_last: dict[str, float] = {}
        self._spot_ws_first_tick_seen = False
        self._spot_ws_first_tick_seen_logged = False
        self._last_spot_resubscribe_attempt = 0.0
        self._last_spot_stale_log = 0.0
        self._pending_subscription_tokens: set[int] = set()
        self._pending_subscriptions: set[int] = set()
        self._dispatched_subscriptions: set[int] = set()
        self._confirmed_subscriptions: set[int] = set()
        self._subscription_generation = 0
        self._symbol_subscription_generation: dict[str, int] = {}
        self._symbol_first_tick_generation: dict[str, int] = {}
        self._symbol_token_generation: dict[str, tuple[int, int]] = {}
        self._ws_restart_generation = 0
        self._ws_restart_inflight = False
        self._ws_restart_state = "idle"
        self._ws_restart_lock = threading.Lock()
        self._ws_restart_started_at: float | None = None
        self._ws_restart_deadline_mono: float | None = None
        self._ws_restart_affected: dict[str, int] = {}
        self._ws_restart_unresolved_tokens: set[int] = set()
        self._ws_restart_diagnostics: dict[str, Any] = {}
        self._ws_recovery_timeout_sec = self._parse_float_env(
            "MDM_WS_RECOVERY_TIMEOUT_SECONDS", default=15.0, minimum=1.0
        )
        self._ws_restart_fail_reason: str | None = None
        self._mismatched_generation_tick_counts: dict[str, int] = defaultdict(int)
        self._last_rest_refresh_attempt: dict[str, float] = {}
        self._tick_warn_last: dict[str, float] = (
            {}
        )  # ✅ FIX: rate-limit cache-miss warnings
        self._ws_raw_tick_log_at: dict[str, float] = {}
        self._ws_stored_tick_log_at: dict[str, float] = {}
        self._seed_attempt_last: dict[str, float] = {}
        self._seed_completed = False
        self._seeded_symbols: set[str] = set()
        self.ready: bool = False
        self.degraded: bool = False
        # True once at least one symbol has successfully passed the readiness
        # gate.  The DEGRADED mode transition in wait_until_ready() is only
        # armed after hydration has completed at least once so that a cold
        # startup that never receives data does not immediately enter DEGRADED.
        self.hydration_complete: bool = False
        self._margin_cache_ttl = self._parse_float_env(
            "MDM_MARGIN_TTL_SEC", default=15.0, minimum=1.0
        )
        self._unified_manager: Any | None = None
        margin_segment = (
            (
                get_str(
                    "ZERODHA_MARGIN_SEGMENT", "BROKER_MARGIN_SEGMENT", default="equity"
                )
                or "equity"
            )
            .strip()
            .lower()
        )
        if margin_segment not in {"equity", "commodity"}:
            margin_segment = "equity"
        self._margin_segment = margin_segment

        ws_disabled = os.getenv("WEBSOCKET__DISABLED", "false").lower() == "true"
        poll_src = os.getenv("DATA_READINESS_SOURCE", "").upper() == "POLL"
        poll_fallback_env = os.getenv("MDM_POLL_FALLBACK", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self._rest_poll_enabled = ws_disabled or poll_src or poll_fallback_env
        self._rest_poll_interval = self._parse_float_env(
            "MDM_POLL_INTERVAL_SECONDS", default=1.5, minimum=0.5
        )
        configured_poll_max = self._parse_int_env(
            "MDM_POLL_MAX_SYMBOLS", default=50, minimum=1
        )
        self._rest_poll_max_symbols = (
            configured_poll_max if self._rest_poll_enabled else 0
        )
        self._fallback_enabled = self._rest_poll_enabled
        # REST fallback quotes are ticks only; CandleEngine owns candle formation.
        self._rest_poll_stop = threading.Event()
        self._rest_poll_thread: threading.Thread | None = None
        self._health_monitor_stop = threading.Event()
        self._health_monitor_thread: threading.Thread | None = None
        self._zombie_tick_threshold_sec = self._parse_float_env(
            "ZOMBIE_TICK_THRESHOLD_SEC", default=60.0, minimum=10.0
        )
        self._zombie_restart_failures = 0
        self._zombie_restart_attempts: Deque[float] = deque()
        self._zombie_restart_window = self._parse_float_env(
            "ZOMBIE_RESTART_WINDOW_SEC", default=120.0, minimum=1.0
        )
        self._zombie_restart_limit = self._parse_int_env(
            "ZOMBIE_RESTART_LIMIT", default=3, minimum=1
        )
        self._zombie_breaker_open_until = 0.0
        self._zombie_last_restart_attempt_at: float = 0.0
        self._zombie_restart_cooldown_sec = self._parse_float_env(
            "ZOMBIE_RESTART_COOLDOWN_SEC", default=30.0, minimum=5.0
        )
        # Exponential-backoff ceiling for consecutive zombie restarts.
        # Each successive attempt doubles the cooldown (with full
        # jitter) up to this ceiling; success resets it.
        self._zombie_restart_cooldown_max_sec = self._parse_float_env(
            "ZOMBIE_RESTART_COOLDOWN_MAX_SEC", default=300.0, minimum=30.0
        )
        self._zombie_restart_consecutive = 0
        self._zombie_stale_logged = False
        self._rest_refresh_inflight: set[str] = set()
        self._polling_fallback_streamer: Any | None = None
        self._tick_stale_threshold_ms = self._parse_int_env(
            "TICK_STALE_MS", default=2_000, minimum=0
        )
        self._min_required_bars = self._parse_int_env(
            "MIN_INDICATOR_BARS", default=20, minimum=1
        )

        # Load optional settings overrides
        if settings is not None:
            try:
                jitter_pct = max(
                    0.0, float(getattr(settings, "poll_interval_ms_jitter_pct", 0.0))
                )
            except Exception:  # noqa: BLE001
                jitter_pct = 0.0
            self._poll_jitter_pct = jitter_pct
            try:
                ceiling = int(getattr(settings, "poll_batch_size", 0))
            except Exception:  # noqa: BLE001
                ceiling = 0
            if ceiling > 0:
                self._poll_batch_ceiling = ceiling
                self._rest_poll_max_symbols = min(self._rest_poll_max_symbols, ceiling)

        # NOTE: WebSocketManager._on_ticks already invokes
        # market_data_manager.process_ticks(ticks) on every batch (see
        # streaming/websocket_manager.py::_on_ticks).  Previously MDM
        # *also* installed self._enqueue_tick_threadsafe as the per-tick
        # _on_tick_callback which caused every tick to be enqueued
        # twice (the duplicates were silently dropped by the
        # non-monotonic timestamp filter in _process_queued_tick, but
        # they still consumed queue slots and CPU).  We no longer reach
        # for the callback slot here — process_ticks is the single
        # ingress for WS ticks.
        self._m_ticks = Counter("mdm_ticks_total", "Normalized ticks processed")
        self._m_subs = Counter(
            "mdm_subscriptions_total", "Market data subscriptions registered"
        )
        self._last_balance_log_time = 0.0
        self._started = False
        if self._ws is not None and hasattr(self._ws, "on_tick"):
            try:
                self._ws.on_tick = self._on_tick
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("websocket on_tick binding skipped: %s", exc)

    def _initialize_instruments(self) -> None:
        """Load instrument token mappings from broker with transient retry.

        Transient Zerodha REST failures on boot used to leave the
        token↔symbol map empty, which then cascaded into "Token missing
        for NSE:NIFTY" errors and DEGRADED mode.  We now retry each
        exchange up to 3 times with exponential backoff before giving
        up, and a failure to load ANY exchange is loudly logged.

        Args: none. Returns: None. Raises: None.
        """

        if self._broker is None or not hasattr(self._broker, "instruments"):
            return
        loaded = 0
        any_success = False
        # Load NFO (derivatives) first, then NSE (index tokens like
        # NIFTY 50). Previously the call had no exchange argument which
        # defaulted to NSE, leaving all NFO futures/options tokens
        # missing from the mapping.
        for exchange in ("NFO", "NSE"):
            exchange_instruments: Any = None
            for attempt in range(3):
                try:
                    exchange_instruments = self._broker.instruments(exchange)
                    break
                except Exception as exc:  # noqa: BLE001
                    delay = min(8.0, 2.0**attempt)
                    self._logger.warning(
                        "instrument load %s attempt %d failed: %s — " "retry in %.1fs",
                        exchange,
                        attempt + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
            if not exchange_instruments:
                self._logger.error(
                    "Could not load instruments for %s after 3 attempts",
                    exchange,
                    extra={"event": "mdm_instrument_load_failed", "exchange": exchange},
                )
                continue
            any_success = True
            with self._lock:
                for ins in exchange_instruments:
                    try:
                        token = int(ins["instrument_token"])
                        symbol = str(ins["tradingsymbol"]).strip()
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not symbol:
                        continue
                    canonical_symbol = normalize_symbol(symbol)
                    try:
                        self.register_symbol(canonical_symbol, token)
                        loaded += 1
                    except Exception as exc:  # noqa: BLE001
                        self._logger.debug(
                            "register_symbol skipped %s (%s): %s",
                            canonical_symbol,
                            token,
                            exc,
                        )
        if not any_success:
            # Downstream zombie checker + polling fallback will still
            # work for explicitly-registered symbols (NIFTY /
            # BANKNIFTY, plus anything resolver injects at runtime).
            self._logger.error(
                "Instrument load failed for all exchanges — running with "
                "seeded token map only",
                extra={"event": "mdm_instrument_load_empty"},
            )
        self._logger.info(
            f"Loaded {loaded} instruments (NFO + NSE)",
            extra={"event": "mdm_instruments_loaded", "count": loaded},
        )

    def validate_token_symbol_mappings(self) -> None:
        """Args: none; Returns: None; Raises: RuntimeError on mapping mismatch."""

        with self._lock:
            symbol_by_token = dict(self._symbol_by_token)
            token_by_symbol = dict(self._token_by_symbol)
            symbol_to_token = dict(self._symbol_to_token)
            token_to_symbol = dict(self._token_to_symbol)
        mismatches: list[str] = []
        for symbol, token in token_by_symbol.items():
            if symbol_to_token.get(symbol) != token:
                mismatches.append(
                    f"symbol missing/mismatch in _symbol_to_token {symbol}:{token}->{symbol_to_token.get(symbol)}"
                )
        for token, symbol in symbol_by_token.items():
            if token_to_symbol.get(token) != symbol:
                mismatches.append(
                    f"token missing/mismatch in _token_to_symbol {token}:{symbol}->{token_to_symbol.get(token)}"
                )
            reverse = token_by_symbol.get(symbol)
            if reverse != token:
                mismatches.append(f"reverse mismatch {symbol}:{token}->{reverse}")
        for symbol, token in symbol_to_token.items():
            if token_by_symbol.get(symbol) != token:
                mismatches.append(
                    f"compat symbol mismatch {symbol}:{token}->{token_by_symbol.get(symbol)}"
                )
        for token, symbol in token_to_symbol.items():
            if symbol_by_token.get(token) != symbol:
                mismatches.append(
                    f"compat token mismatch {token}:{symbol}->{symbol_by_token.get(token)}"
                )
        if mismatches:
            raise RuntimeError(
                f"Token/symbol mapping mismatch detected ({len(mismatches)}): {mismatches[:5]}"
            )

    def ingest_rest_quote(self, symbol: str, quote: Mapping[str, Any]) -> None:
        """Ingest a REST/polling quote for symbol.

        Used by _rest_poll_loop as a WebSocket fallback.  DataHub.ingest_tick
        deduplicates poll ticks against live WS ticks, so this will be
        suppressed automatically when WebSocket is healthy.

        Args: symbol, quote. Returns: None. Raises: None.
        """
        if not symbol or not quote:
            return
        try:
            symbol = normalize_symbol(str(symbol))
            source = str(quote.get("source") or "poll").lower()
            prepared = self._prepare_rest_tick(quote, source=source)
            with self._lock:
                previous = self._latest_ticks.get(symbol)
            normalized = self._normalize_tick(symbol, prepared, previous)
            if normalized is None:
                return
            poll_ts = normalized.get("timestamp")
            if isinstance(poll_ts, (int, float)):
                poll_bucket = int(float(poll_ts) // 60)
                current_live_bucket = int(time.time() // 60)
                if poll_bucket > current_live_bucket:
                    return
            if self._is_duplicate(symbol, normalized):
                self._candle_metrics["fallback_quote_tick_duplicate_total"] += 1
                self._store_tick(symbol, normalized)
            else:
                normalized["source"] = source or "rest_poll"
                normalized["timestamp_source"] = "rest_poll"
                normalized["_volume_delta_normalized"] = True
                self._candle_metrics["fallback_quote_tick_total"] += 1
                self._enqueue_tick_threadsafe(dict(normalized))
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("ingest_rest_quote failed for %s: %s", symbol, exc)

    def ingest_historical_bar(self, bar: Mapping[str, Any]) -> None:
        """Import one broker-completed OHLC bar through CandleEngine."""
        symbol = normalize_symbol(str(bar.get("symbol") or ""))
        if not symbol:
            return
        self.ingest_historical_ohlc(symbol, [bar])

    def ingest_historical_ohlc(
        self, symbol: str, bars: Sequence[Mapping[str, Any]]
    ) -> int:
        """Compatibility API returning accepted row count."""
        return self.import_historical_ohlc(symbol, bars).accepted_rows

    def import_historical_ohlc(
        self,
        symbol: str,
        bars: Sequence[Mapping[str, Any]],
        *,
        reason: HistoryImportReason = "hydration",
    ) -> HistoryImportResult:
        """Import sorted historical OHLC bars through CandleEngine.

        MDM fetches/transports history, but CandleEngine is the only writer that
        validates, reconciles, conflicts, and commits completed candles. The
        MDM ``_ohlc`` cache is refreshed only after CandleEngine acceptance.
        """
        normalized_symbol = shared_canonical_symbol(symbol)
        raw_row_count = len(bars or ())
        normalized_row_count = 0
        malformed_row_count = raw_row_count
        offsession_rejected_rows = 0
        if not hasattr(self, "_lock"):
            self._lock = threading.RLock()
        with self._lock:
            if not hasattr(self, "_candle_metrics"):
                self._candle_metrics = defaultdict(float)
            if not hasattr(self, "_engines"):
                self._engines = {}
            if not hasattr(self, "_candle_queue_watermarks"):
                self._candle_queue_watermarks = {}
            if not hasattr(self, "_last_history_import_result_by_symbol"):
                self._last_history_import_result_by_symbol = {}
            self._candle_metrics["history_hydration_request_total"] += 1
            gap_metric_import = reason in {"live_gap_fill", "recovery_gap_fill"}
            if gap_metric_import:
                self._candle_metrics["historical_gap_fill_request_total"] += 1
        before = (
            self.get_ohlc_bars(normalized_symbol)
            if hasattr(self, "get_ohlc_bars")
            else []
        )
        try:
            normalized_rows: list[dict[str, Any]] = []
            for row in bars or ():
                normalized = self.normalize_history_row(
                    normalized_symbol, row, source="historical"
                )
                if normalized is None:
                    continue
                ts = normalized.get("timestamp")
                if isinstance(ts, datetime):
                    if _should_skip_live_nifty_candle(normalized_symbol, ts):
                        offsession_rejected_rows += 1
                        continue
                    normalized["timestamp"] = ts.astimezone(timezone.utc).replace(
                        microsecond=0
                    )
                normalized["symbol"] = normalized_symbol
                normalized_rows.append(normalized)
            normalized_row_count = len(normalized_rows)
            malformed_row_count = max(0, raw_row_count - normalized_row_count)
            if offsession_rejected_rows:
                with self._lock:
                    self._candle_metrics[
                        "history_offsession_rows_quarantined_total"
                    ] += offsession_rejected_rows
                self._logger.info(
                    "MDM_HISTORICAL_OFFSESSION_QUARANTINED symbol=%s rows=%d",
                    normalized_symbol,
                    offsession_rejected_rows,
                )
            if not normalized_rows and bars:
                raise DataIntegrityError("no valid historical OHLC rows to import")
            if normalized_rows:
                frame = pd.DataFrame(normalized_rows)
            else:
                frame = pd.DataFrame(
                    columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
            engine = self.get_candle_engine(normalized_symbol)
            diag_before = engine.diagnostics() if hasattr(engine, "diagnostics") else {}
            engine.import_history(frame, mode="incremental", source="historical")
            diag_after = engine.diagnostics() if hasattr(engine, "diagnostics") else {}
            self._refresh_candle_projection(
                normalized_symbol, source="historical_import"
            )
            after = self.get_ohlc_bars(normalized_symbol)
            self.update_hydration_status(normalized_symbol, after)
            latest = engine.latest_finalized_minute()
            if latest is not None:
                with self._lock:
                    self._last_historical_ts[normalized_symbol] = latest.timestamp()
                    self._candle_metrics["history_hydration_last_success_timestamp"] = (
                        latest.timestamp()
                    )
            accepted = max(
                0,
                int(diag_after.get("history_import_new_bar_total", 0) or 0)
                - int(diag_before.get("history_import_new_bar_total", 0) or 0),
            )
            idempotent_rows = max(
                0,
                int(diag_after.get("history_import_idempotent_total", 0) or 0)
                - int(diag_before.get("history_import_idempotent_total", 0) or 0),
            )
            status: Literal["success_new_bars", "success_idempotent"] = (
                "success_new_bars" if accepted > 0 else "success_idempotent"
            )
            reconciled = int(
                diag_after.get("history_import_reconciled_total", 0) or 0
            ) > int(diag_before.get("history_import_reconciled_total", 0) or 0)
            with self._lock:
                if accepted or reconciled:
                    # A basket can remain unchanged while REST hydration adds
                    # or corrects finalized history. Refresh its next snapshot.
                    self._replay_history_revision = (
                        getattr(self, "_replay_history_revision", 0) + 1
                    )
                if status == "success_idempotent" and normalized_rows:
                    self._candle_metrics["history_hydration_idempotent_total"] += 1
                self._candle_metrics["history_hydration_success_total"] += 1
            result = HistoryImportResult(
                symbol=normalized_symbol,
                status=status,
                accepted_rows=accepted,
                returned_rows=raw_row_count,
                stored_rows=len(after),
                idempotent_rows=idempotent_rows,
                validation_rejected_rows=malformed_row_count,
                imported_at=datetime.now(timezone.utc),
                final_cache_rows=len(after),
                reason=reason,
            )
            with self._lock:
                self._last_history_import_result = result
                self._last_history_import_result_by_symbol[normalized_symbol] = result
            if gap_metric_import:
                with self._lock:
                    self._candle_metrics["historical_gap_fill_success_total"] += 1
            self._record_queue_watermark_after_hydration(normalized_symbol)
            self._logger.info(
                "HYDRATION_INGEST_RESULT symbol=%s returned_rows=%s accepted_rows=%s final_mdm_bars=%s first_ts=%s last_ts=%s",
                normalized_symbol,
                len(bars or ()),
                accepted,
                len(after),
                normalized_rows[0].get("timestamp") if normalized_rows else None,
                normalized_rows[-1].get("timestamp") if normalized_rows else None,
                extra={
                    "event": "HYDRATION_INGEST_RESULT",
                    "symbol": normalized_symbol,
                    "returned_rows": len(bars or ()),
                    "accepted_rows": accepted,
                    "final_mdm_bars": len(after),
                },
            )
            return result
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._candle_metrics["history_hydration_failure_total"] += 1
            status: Literal["failed_validation", "finalized_candle_conflict"] = (
                "finalized_candle_conflict"
                if isinstance(exc, CandleHistoryConflictError)
                else "failed_validation"
            )
            if isinstance(exc, CandleHistoryConflictError):
                with self._lock:
                    self._candle_metrics["history_hydration_conflict_total"] += 1
            conflict = isinstance(exc, CandleHistoryConflictError)
            result = HistoryImportResult(
                symbol=normalized_symbol,
                status=status,
                accepted_rows=0,
                returned_rows=raw_row_count,
                stored_rows=len(before),
                idempotent_rows=0,
                validation_rejected_rows=malformed_row_count,
                conflicting_rows=1 if conflict else 0,
                imported_at=datetime.now(timezone.utc),
                final_cache_rows=len(before),
                error=(
                    "finalized_candle_conflict" if conflict else "history_import_failed"
                ),
                reason=reason,
            )
            with self._lock:
                self._last_history_import_result = result
                self._last_history_import_result_by_symbol[normalized_symbol] = result
            if gap_metric_import:
                with self._lock:
                    self._candle_metrics["historical_gap_fill_failure_total"] += 1
            self._logger.error(
                "Failure in ingest_historical_ohlc: %s", exc, exc_info=exc
            )
            return result

    def get_last_history_import_result(
        self, symbol: str | None = None
    ) -> HistoryImportResult | None:
        """Return a defensive snapshot of the last historical import result."""
        with self._lock:
            if symbol is None:
                return self._last_history_import_result
            normalized = shared_canonical_symbol(symbol)
            return self._last_history_import_result_by_symbol.get(normalized)

    def _refresh_candle_projection(
        self,
        symbol: str,
        *,
        source: str | None = None,
        live_append: bool = False,
    ) -> list[dict[str, Any]]:
        """Refresh MDM's read-only OHLC projection from CandleEngine.

        Live candle closes use an O(1) append fast path only when the existing
        projection is exactly one authoritative CandleEngine bar behind. Any
        mismatch falls back to the full projection rebuild and divergence
        checks used by hydration and repair paths.
        """
        normalized = (
            self._canonical_symbol(symbol)
            if hasattr(self, "_canonical_symbol")
            else str(symbol)
        )
        key = (
            self._bar_symbol_key(normalized)
            if hasattr(self, "_bar_symbol_key")
            else normalized
        )
        engine = self.get_candle_engine(normalized)
        with self._lock:
            previous = list(self._ohlc.get(key, ()) or ())

        fast_requested = bool(live_append or source == "clock_flush_candle")
        incremental_used = False
        divergence = False
        projected: Deque[dict[str, Any]]
        canonical_latest_ts: pd.Timestamp | None
        previous_latest: pd.Timestamp | None
        refreshed_latest: pd.Timestamp | None
        lag_before_seconds: float
        lag_before_bars: float
        lag_after_seconds: float
        lag_after_bars: float

        if fast_requested:
            completed_count = engine.completed_bar_count()
            tail = engine.get_completed_tail(2)
            expected_previous_len = min(
                int(self._cache_len),
                max(0, completed_count - 1),
            )
            latest_row = tail[-1] if tail else None
            previous_matches = expected_previous_len == 0 and completed_count == 1
            if expected_previous_len > 0 and len(tail) >= 2 and previous:
                projection_tail = self._candle_projection_fingerprint([previous[-1]])
                engine_previous = self._candle_projection_fingerprint([tail[-2]])
                previous_matches = (
                    len(previous) == expected_previous_len
                    and projection_tail == engine_previous
                )
            elif len(previous) != expected_previous_len:
                previous_matches = False

            if latest_row is not None and previous_matches:
                latest_fingerprint = self._candle_projection_fingerprint([latest_row])
                latest_key = latest_fingerprint[0][0] if latest_fingerprint else None
                if latest_key is not None:
                    canonical_latest_ts = pd.Timestamp(latest_key)
                    previous_latest = None
                    if previous:
                        previous_fingerprint = self._candle_projection_fingerprint(
                            [previous[-1]]
                        )
                        previous_key = (
                            previous_fingerprint[0][0] if previous_fingerprint else None
                        )
                        if previous_key is not None:
                            previous_latest = pd.Timestamp(previous_key)

                    projected = deque(
                        (dict(row) for row in previous),
                        maxlen=self._cache_len,
                    )
                    bar = dict(latest_row)
                    bar["symbol"] = normalized
                    bar["source"] = source or bar.get("source") or "candle_engine"
                    projected.append(bar)

                    refreshed_latest = canonical_latest_ts
                    if previous_latest is None:
                        lag_before_seconds = 60.0
                    else:
                        lag_before_seconds = max(
                            0.0,
                            (canonical_latest_ts - previous_latest).total_seconds(),
                        )
                    lag_before_bars = 1.0
                    lag_after_seconds = 0.0
                    lag_after_bars = 0.0
                    incremental_used = True

        if not incremental_used:
            completed = engine.get_completed_bars()
            previous_fingerprint = self._candle_projection_fingerprint(previous)
            canonical_fingerprint = self._candle_projection_fingerprint(completed)
            engine_latest = engine.latest_finalized_minute()
            canonical_latest_ts = (
                pd.Timestamp(engine_latest) if engine_latest is not None else None
            )
            previous_latest = self._latest_projection_timestamp(
                previous, fingerprint=previous_fingerprint
            )
            lag_before_seconds, lag_before_bars = self._projection_lag(
                completed,
                canonical_latest_ts,
                previous_latest,
                completed_fingerprint=canonical_fingerprint,
            )
            divergence = bool(
                previous
                and not self._projection_matches_canonical_slice(
                    previous_fingerprint, canonical_fingerprint
                )
            )

            projected = deque(maxlen=self._cache_len)
            for row in completed[-self._cache_len :]:
                bar = dict(row)
                bar["symbol"] = normalized
                bar["source"] = source or bar.get("source") or "candle_engine"
                projected.append(bar)

            projected_fingerprint = canonical_fingerprint[-self._cache_len :]
            refreshed_latest = self._latest_projection_timestamp(
                projected, fingerprint=projected_fingerprint
            )
            lag_after_seconds, lag_after_bars = self._projection_lag(
                completed,
                canonical_latest_ts,
                refreshed_latest,
                completed_fingerprint=canonical_fingerprint,
            )

        refreshed_at = time.time()
        canonical_latest_value = (
            canonical_latest_ts.timestamp() if canonical_latest_ts is not None else None
        )
        previous_latest_value = (
            previous_latest.timestamp() if previous_latest is not None else None
        )
        refreshed_latest_value = (
            refreshed_latest.timestamp() if refreshed_latest is not None else None
        )
        with self._lock:
            self._ohlc[key] = projected
            self._candle_metrics["candle_projection_refresh_total"] += 1
            if incremental_used:
                self._candle_metrics["candle_projection_incremental_total"] += 1
            else:
                self._candle_metrics["candle_projection_full_refresh_total"] += 1
                if fast_requested:
                    self._candle_metrics[
                        "candle_projection_incremental_fallback_total"
                    ] += 1
            self._candle_metrics["candle_projection_last_refresh"] = refreshed_at
            self._candle_metrics["candle_projection_size"] = float(len(projected))
            if canonical_latest_value is not None:
                self._candle_metrics["candle_engine_latest_finalized_timestamp"] = (
                    canonical_latest_value
                )
            if refreshed_latest_value is not None:
                self._candle_metrics["candle_projection_latest_timestamp"] = (
                    refreshed_latest_value
                )
            self._candle_metrics["candle_projection_lag_before_refresh_seconds"] = (
                lag_before_seconds
            )
            self._candle_metrics["candle_projection_lag_before_refresh_bars"] = (
                lag_before_bars
            )
            self._candle_metrics["candle_projection_lag_after_refresh_seconds"] = (
                lag_after_seconds
            )
            self._candle_metrics["candle_projection_lag_after_refresh_bars"] = (
                lag_after_bars
            )
            self._candle_metrics["candle_projection_lag_seconds"] = lag_after_seconds
            self._candle_metrics["candle_projection_lag_bars"] = lag_after_bars
            if divergence:
                self._candle_metrics["candle_projection_divergence_total"] += 1
            if not hasattr(self, "_candle_projection_diagnostics"):
                self._candle_projection_diagnostics = {}
            previous_divergence_total = float(
                (self._candle_projection_diagnostics.get(normalized, {}) or {}).get(
                    "divergence_total", 0.0
                )
                or 0.0
            )
            diagnostics = {
                "canonical_latest_timestamp": canonical_latest_value,
                "previous_projection_latest_timestamp": previous_latest_value,
                "refreshed_projection_latest_timestamp": refreshed_latest_value,
                "lag_before_refresh_seconds": lag_before_seconds,
                "lag_before_refresh_bars": lag_before_bars,
                "lag_after_refresh_seconds": lag_after_seconds,
                "lag_after_refresh_bars": lag_after_bars,
                "projection_size": len(projected),
                "refreshed_at": refreshed_at,
                "incremental": incremental_used,
                "divergence_total": previous_divergence_total
                + (1.0 if divergence else 0.0),
            }
            self._candle_projection_diagnostics[normalized] = diagnostics
        if divergence:
            # Historical REST may revise an already completed live candle
            # without changing its count. The import caller explicitly owns
            # this provenance, so equal-length reconciliations are expected
            # too. Unattributed live mismatches remain warnings.
            historical_refresh = lag_after_bars == 0.0 and (
                source == "historical_import"
                or (source == "historical" and len(previous) != len(projected))
            )
            classification = (
                "history_reconciliation" if historical_refresh else "live_mismatch"
            )
            if historical_refresh:
                with self._lock:
                    self._candle_metrics[
                        "candle_projection_history_reconciled_total"
                    ] += 1
            log_fn = self._logger.info if historical_refresh else self._logger.warning
            log_fn(
                "CANDLE_PROJECTION_DIVERGENCE symbol=%s previous=%s "
                "projected=%s classification=%s lag_after_bars=%s",
                normalized,
                len(previous),
                len(projected),
                classification,
                lag_after_bars,
                extra={
                    "event": "CANDLE_PROJECTION_DIVERGENCE",
                    "symbol": normalized,
                    "classification": classification,
                },
            )
        return [dict(row) for row in projected]

    def _latest_projection_timestamp(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        fingerprint: (
            Sequence[tuple[Any, float, float, float, float, float]] | None
        ) = None,
    ) -> pd.Timestamp | None:
        if fingerprint is not None:
            latest_key = max(
                (item[0] for item in fingerprint if item[0] is not None),
                default=None,
            )
            return pd.Timestamp(latest_key) if latest_key is not None else None
        latest: pd.Timestamp | None = None
        for row in rows:
            normalized_ts = self._normalize_bar_timestamp(row)
            if normalized_ts is None:
                continue
            candidate = pd.Timestamp(normalized_ts[0])
            if latest is None or candidate > latest:
                latest = candidate
        return latest

    def _projection_lag(
        self,
        completed: Sequence[Mapping[str, Any]],
        canonical_latest: pd.Timestamp | None,
        projection_latest: pd.Timestamp | None,
        *,
        completed_fingerprint: (
            Sequence[tuple[Any, float, float, float, float, float]] | None
        ) = None,
    ) -> tuple[float, float]:
        if canonical_latest is None:
            return 0.0, 0.0
        if projection_latest is None:
            return (60.0 * len(completed), float(len(completed)))
        lag_seconds = max(0.0, (canonical_latest - projection_latest).total_seconds())
        if lag_seconds <= 0.0:
            return 0.0, 0.0
        projection_dt = projection_latest.to_pydatetime()
        if completed_fingerprint is not None:
            bars = sum(
                1
                for item in completed_fingerprint
                if item[0] is not None and item[0] > projection_dt
            )
            return lag_seconds, float(bars)
        bars = 0
        for row in completed:
            normalized_ts = self._normalize_bar_timestamp(row)
            if normalized_ts is not None and normalized_ts[0] > projection_dt:
                bars += 1
        return lag_seconds, float(bars)

    @staticmethod
    def _projection_matches_canonical_slice(
        projection: list[tuple[Any, float, float, float, float, float]],
        canonical: list[tuple[Any, float, float, float, float, float]],
    ) -> bool:
        """Return True when retained projection data agrees with canonical OHLC.

        A bounded CandleEngine window may legitimately roll older bars out between
        projection refreshes. In that case the old projection is no longer wholly
        contained in the new canonical window, but its retained suffix must equal
        the new canonical prefix. Any mismatch in the overlapping OHLCV rows still
        represents genuine projection divergence.
        """
        if not projection:
            return True
        if not canonical:
            return False

        if len(projection) <= len(canonical):
            width = len(projection)
            if any(
                canonical[start : start + width] == projection
                for start in range(len(canonical) - width + 1)
            ):
                return True

        max_overlap = min(len(projection), len(canonical))
        return any(
            projection[-overlap:] == canonical[:overlap]
            for overlap in range(max_overlap, 0, -1)
        )

    def _candle_projection_fingerprint(
        self, rows: Iterable[Mapping[str, Any]]
    ) -> list[tuple[Any, float, float, float, float, float]]:
        """Return bounded canonical OHLCV identity for projection comparisons."""
        fingerprint: list[tuple[Any, float, float, float, float, float]] = []
        for row in rows:
            normalized_ts = self._normalize_bar_timestamp(row)
            if normalized_ts is None:
                fingerprint.append((None, 0.0, 0.0, 0.0, 0.0, 0.0))
                continue
            ts_key, _market_ts = normalized_ts
            try:
                fingerprint.append(
                    (
                        ts_key,
                        float(row.get("open", 0.0) or 0.0),
                        float(row.get("high", 0.0) or 0.0),
                        float(row.get("low", 0.0) or 0.0),
                        float(row.get("close", 0.0) or 0.0),
                        float(row.get("volume", 0.0) or 0.0),
                    )
                )
            except (TypeError, ValueError):
                fingerprint.append((ts_key, 0.0, 0.0, 0.0, 0.0, 0.0))
        return fingerprint

    def _record_queue_watermark_after_hydration(self, symbol: str) -> None:
        """Record consumer-enforced stale-tick watermark after history import."""
        normalized = (
            self._canonical_symbol(symbol)
            if hasattr(self, "_canonical_symbol")
            else str(symbol)
        )
        watermark = self.get_candle_engine(normalized).latest_finalized_minute()
        if watermark is None:
            return
        try:
            watermark_utc = pd.Timestamp(watermark).tz_convert("UTC").floor("min")
        except Exception:
            return
        retained = self._tick_queue.qsize() if hasattr(self, "_tick_queue") else 0
        with self._lock:
            if not hasattr(self, "_candle_queue_watermarks"):
                self._candle_queue_watermarks = {}
            self._candle_queue_watermarks[normalized] = watermark_utc
            self._candle_metrics["queued_ticks_retained_after_hydration"] += retained
            self._candle_metrics["queue_watermark_timestamp"] = (
                watermark_utc.timestamp()
            )
        self._logger.info(
            "MDM_QUEUE_WATERMARK_ARMED symbol=%s retained=%s watermark=%s",
            normalized,
            retained,
            watermark_utc.isoformat(),
            extra={
                "event": "MDM_QUEUE_WATERMARK_ARMED",
                "symbol": normalized,
                "purged": 0,
                "retained": retained,
                "watermark": watermark_utc.isoformat(),
            },
        )

    def _queued_tick_at_or_before_watermark(self, raw: Mapping[str, Any]) -> bool:
        """Return True when a queued tick is stale under a hydration watermark."""
        raw_symbol = str(raw.get("symbol") or raw.get("tradingsymbol") or "")
        if not raw_symbol:
            return False
        normalized = (
            self._canonical_symbol(raw_symbol)
            if hasattr(self, "_canonical_symbol")
            else raw_symbol
        )
        with self._lock:
            watermark = (getattr(self, "_candle_queue_watermarks", {}) or {}).get(
                normalized
            )
        if watermark is None:
            return False
        raw_ts = (
            raw.get("timestamp")
            or raw.get("exchange_timestamp")
            or raw.get("last_trade_time")
        )
        tick_minute = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        if pd.isna(tick_minute):
            return False
        return tick_minute.floor("min") <= watermark

    def subscribe_bars(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Args: callback. Returns: None. Raises: None."""
        if callback not in self._bar_subscribers:
            self._bar_subscribers.append(callback)

    def _push_bar_to_pipeline(self, bar: dict[str, Any]) -> None:
        """Sync one CLOSED MDM bar into the deterministic pipeline store.

        MDM is the single runtime candle builder; the pipeline store is a
        validated view of MDM's closed bars (store.push dedupes equal-minute
        bars and rejects out-of-order ones). Errors never break publishing.
        """
        try:
            from nifty_scalper_bot.data.pipeline import (
                Candle,
                get_pipeline,
            )  # noqa: PLC0415

            get_pipeline().store.push(
                Candle(
                    symbol=str(bar.get("symbol") or ""),
                    timestamp=bar.get("timestamp") or bar.get("date"),
                    open=float(bar.get("open") or bar.get("close") or 0.0),
                    high=float(bar.get("high") or bar.get("close") or 0.0),
                    low=float(bar.get("low") or bar.get("close") or 0.0),
                    close=float(bar.get("close") or 0.0),
                    volume=float(bar.get("volume") or 0.0),
                )
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 - pipeline sync must not break bar publish
            log_throttled(
                self._logger,
                f"pipeline_bar_sync_failed:{bar.get('symbol')}",
                "PIPELINE_BAR_SYNC_FAILED symbol=%s error=%s"
                % (bar.get("symbol"), exc),
                interval_sec=60,
                level=logging.WARNING,
                extra={
                    "event": "PIPELINE_BAR_SYNC_FAILED",
                    "symbol": str(bar.get("symbol") or ""),
                },
            )

    def _publish_closed_bar(self, bar: dict[str, Any]) -> None:
        """Args: bar. Returns: None. Raises: None."""
        symbol = str(bar.get("symbol") or "")
        stage_started = time.perf_counter()
        self._push_bar_to_pipeline(bar)
        duration_ms = (time.perf_counter() - stage_started) * 1000.0
        self._record_tick_latency("closed_bar_pipeline_push", duration_ms)
        if duration_ms >= 50.0:
            self._log_slow_tick_stage(
                stage="closed_bar_pipeline_push",
                symbol=symbol,
                duration_ms=duration_ms,
                source=str(bar.get("source") or "ws_candle"),
            )
        for cb in list(self._bar_subscribers):
            try:
                stage_started = time.perf_counter()
                try:
                    cb(dict(bar))
                finally:
                    duration_ms = (time.perf_counter() - stage_started) * 1000.0
                    self._record_tick_latency(
                        "closed_bar_subscriber_callback", duration_ms
                    )
                    if duration_ms >= 50.0:
                        self._log_slow_tick_stage(
                            stage="closed_bar_subscriber_callback",
                            symbol=symbol,
                            duration_ms=duration_ms,
                            source=str(bar.get("source") or "ws_candle"),
                            callback=cb,
                        )
            except Exception as exc:
                callback_name = getattr(cb, "__qualname__", repr(cb))
                log_throttled(
                    self._logger,
                    f"bar_subscriber_failed:{symbol}:{callback_name}:{type(exc).__name__}",
                    "BAR_SUBSCRIBER_FAILED symbol=%s callback=%s error=%s"
                    % (symbol, callback_name, exc),
                    interval_sec=60,
                    level=logging.ERROR,
                    exc_info=True,
                    extra={
                        "event": "BAR_SUBSCRIBER_FAILED",
                        "symbol": symbol,
                        "callback": callback_name,
                        "error": str(exc),
                    },
                )

    def set_readiness_requirements(
        self,
        *,
        spot_symbol: str,
        futures_symbol: str,
        atm_ce_symbol: str | None,
        atm_pe_symbol: str | None,
        option_symbols: Sequence[str],
    ) -> None:
        """Set explicit required-symbol/quorum readiness rules.

        Args: canonical symbols and option set.
        Returns: None.
        Raises: None.
        """
        self._readiness_requirements = {
            "spot": normalize_symbol(spot_symbol),
            "futures": normalize_symbol(futures_symbol),
            "atm_ce": normalize_symbol(atm_ce_symbol or "") if atm_ce_symbol else None,
            "atm_pe": normalize_symbol(atm_pe_symbol or "") if atm_pe_symbol else None,
            "options": [normalize_symbol(s) for s in option_symbols if s],
        }

    def set_unified_manager(self, manager: Any | None) -> None:
        """Retain compatibility hook. Args: manager. Returns: None. Raises: None."""
        self._unified_manager = manager

    @staticmethod
    def _bar_symbol_key(symbol: str) -> str:
        """Return normalized bar key for *symbol*."""

        return normalize_symbol(symbol)

    def _now_ms(self) -> float:
        """Return the current wall-clock timestamp in milliseconds.

        Returns:
            Floating-point millisecond timestamp.

        Raises:
            None.
        """

        return time.time() * 1000.0

    # ------------------------------------------------------------------
    # Option chain helpers
    def get_option_chain(
        self,
        expiry: str,
        *,
        underlying: str = "NIFTY",
        limit: int = 60,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Return resolver-owned option chain projection; MDM does not select contracts."""
        normalized_underlying = (underlying or "").strip().upper()
        option_contracts = []
        try:
            if self._resolver and hasattr(self._resolver, "option_contracts"):
                option_contracts = self._resolver.option_contracts(
                    normalized_underlying
                )
            if not option_contracts:
                basket = getattr(self, "_active_contract_basket", None)
                token_map = self._basket_token_map(basket)
                symbols = list(self._basket_value(basket, "option_symbols", []) or [])
                option_contracts = [
                    {
                        "symbol": sym,
                        "tradingsymbol": str(sym).split(":", 1)[-1],
                        "exchange": "NFO",
                        "instrument_token": token_map.get(sym)
                        or token_map.get(str(sym).split(":", 1)[-1]),
                        "instrument_type": "CE" if str(sym).endswith("CE") else "PE",
                        "expiry": self._basket_value(basket, "option_expiry", expiry),
                    }
                    for sym in symbols
                    if str(sym).endswith(("CE", "PE"))
                ]
        except Exception as exc:
            self._logger.error(f"Option chain recovery failed: {exc}")
            return None

        parsed_contracts: list[dict[str, Any]] = []
        expiries: set[datetime] = set()
        for contract in option_contracts:
            if not isinstance(contract, Mapping):
                continue
            expiry_value = contract.get("expiry")
            expiry_dt = _parse_expiry(expiry_value)
            if expiry_dt is None:
                continue
            instrument_token = contract.get("instrument_token")
            try:
                token = int(instrument_token)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            option_type = str(
                contract.get("option_type")
                or contract.get("instrument_type")
                or contract.get("type")
                or ""
            ).upper()
            if option_type not in {"CE", "PE"}:
                continue
            tradingsymbol = str(
                contract.get("tradingsymbol") or contract.get("symbol") or ""
            ).strip()
            if not tradingsymbol:
                continue
            strike = _coerce_float(contract.get("strike"))
            parsed_contracts.append(
                {
                    "instrument_token": token,
                    "tradingsymbol": tradingsymbol,
                    "expiry": expiry_dt,
                    "option_type": option_type,
                    "strike": strike,
                    "lot_size": _coerce_int(contract.get("lot_size")),
                    "tick_size": _coerce_float(contract.get("tick_size")),
                    "raw": contract,
                }
            )
            expiries.add(expiry_dt)

        if not parsed_contracts:
            return None

        now = datetime.now(timezone.utc)
        target_expiry = _select_expiry(expiry, sorted(expiries), now)
        if target_expiry is None:
            return None

        target_contracts = [
            contract
            for contract in parsed_contracts
            if contract["expiry"].date() == target_expiry.date()
        ]
        if not target_contracts:
            return None

        underlying_price = self._resolve_underlying_price(normalized_underlying)
        if underlying_price is None:
            strikes = sorted(
                strike
                for strike in (c["strike"] for c in target_contracts)
                if strike is not None
            )
            if strikes:
                underlying_price = strikes[len(strikes) // 2]
        if underlying_price is None:
            return None

        def _contract_sort_key(contract: dict[str, Any]) -> tuple[float, str, float]:
            strike_value = cast(float | None, contract.get("strike"))
            distance = float("inf")
            strike_sort = float("inf")
            if strike_value is not None:
                distance = abs(strike_value - underlying_price)
                strike_sort = strike_value
            option_type_value = cast(str, contract.get("option_type", ""))
            return (distance, option_type_value, strike_sort)

        ranked = sorted(target_contracts, key=_contract_sort_key)
        if limit > 0:
            ranked = ranked[: max(1, int(limit))]

        tokens = [contract["instrument_token"] for contract in ranked]
        quotes = self._fetch_option_quotes(tokens)

        chain: list[dict[str, Any]] = []
        for contract in ranked:
            token = contract["instrument_token"]
            quote = quotes.get(token, {})
            chain.append(_compose_chain_entry(contract, quote))

        chain.sort(
            key=lambda row: (
                row.get("strike", float("inf")),
                row.get("option_type", ""),
            )
        )
        return chain

    # ------------------------------------------------------------------
    # Lifecycle helpers
    def start(self, *, defer_ws: bool = False) -> None:
        """Start the market data manager.

        Args:
            defer_ws: When ``True`` the WebSocket transport is **not** started
                here.  Callers must invoke :meth:`start_websocket` later once
                the token universe has been resolved — this guarantees the
                initial ``_on_connect`` handshake observes a populated
                ``_tokens`` set instead of subscribing with the single spot
                token only.
        """

        if self._started:
            if not defer_ws:
                self.start_websocket()
            return
        self._started = True
        self._initialize_instruments()
        if not defer_ws:
            self.start_websocket()
        self._ensure_tick_consumer(reason="mdm_start")
        self._start_health_monitor()
        if self._rest_poll_enabled:
            self._start_rest_poll()

    def start_websocket(self) -> None:
        """Start the websocket transport if present.

        Separated from :meth:`start` so that callers can first populate the
        token universe (spot + futures + ATM options) and then bring the WS
        online — this avoids the misleading ``tokens=1`` banner at connect
        time and ensures the very first subscribe already covers every token
        of interest.
        """

        if self._ws is None:
            return
        status = self.ws_status_snapshot()
        if bool(getattr(self, "_ws_start_requested", False)) and bool(
            status.get("connect_task_alive")
        ):
            return
        self._ws_start_requested = True
        try:
            self._reconcile_ws_subscriptions()
            desired_tokens = len(self._desired_tokens)
            ws_token_count = int(status.get("tokens", 0))
            self._logger.info(
                "MDM_WS_START_REQUESTED desired_token_count=%s ws_token_count=%s",
                desired_tokens,
                ws_token_count,
                extra={
                    "event": "MDM_WS_START_REQUESTED",
                    "desired_token_count": desired_tokens,
                    "ws_token_count": ws_token_count,
                },
            )
            self._start_raw_ingress_capture()
            self._ws.start()
            post_status = self.ws_status_snapshot()
            self._ws_connect_task_started = bool(post_status.get("connect_task_alive"))
            self._ws_connected = bool(post_status.get("connected"))
            if not self._ws_connected:
                self._logger.info(
                    "MDM_WS_START_PENDING_CONNECTION connect_task_alive=%s desired_token_count=%s ws_token_count=%s",
                    self._ws_connect_task_started,
                    len(self._desired_tokens),
                    post_status.get("tokens"),
                    extra={
                        "event": "MDM_WS_START_PENDING_CONNECTION",
                        "connect_task_alive": self._ws_connect_task_started,
                        "desired_token_count": len(self._desired_tokens),
                        "ws_token_count": post_status.get("tokens"),
                    },
                )
            if not self._ws_connect_task_started and not self._ws_connected:
                self._ws_start_requested = False
                self._logger.warning(
                    "MDM_WS_START_NO_CONNECT_TASK desired_token_count=%s ws_token_count=%s",
                    len(self._desired_tokens),
                    post_status.get("tokens"),
                    extra={
                        "event": "MDM_WS_START_NO_CONNECT_TASK",
                        "desired_token_count": len(self._desired_tokens),
                        "ws_token_count": post_status.get("tokens"),
                    },
                )
        except Exception:
            self._ws_start_requested = False
            self._logger.exception("Failure in ws.start")

    def _capture_tick_shutdown_tasks(
        self,
    ) -> tuple[asyncio.Task[Any] | None, asyncio.Task[Any] | None]:
        with self._pending_tick_lock:
            self._tick_drain_stopping = True
            return self._tick_drain_task, self._tick_consumer_task

    def _stop_worker_threads_for_shutdown(self) -> None:
        # Deprecated tick worker removed: only the owning asyncio loop drains ticks.
        if self._rest_poll_thread is not None:
            self._rest_poll_stop.set()
            self._rest_poll_thread.join(timeout=2.0)
            self._rest_poll_thread = None
            self._rest_poll_stop.clear()
        if self._health_monitor_thread is not None:
            self._health_monitor_stop.set()
            self._health_monitor_thread.join(timeout=2.0)
            self._health_monitor_thread = None
            self._health_monitor_stop.clear()

    def _prepare_stop_state(self) -> bool:
        if not self._started:
            return False
        self._started = False
        with self._ws_restart_lock:
            self._ws_restart_inflight = False
            self._ws_restart_state = "failed"
            self._ws_restart_started_at = None
            self._ws_restart_deadline_mono = None
            self._ws_restart_fail_reason = "shutdown"
        if self._ws is not None:
            try:
                self._ws.stop()
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("ws.stop() raised: %s", exc)
        self._stop_raw_ingress_capture()
        return True

    async def async_stop(self) -> None:
        """Stop MDM and await owned asyncio tick tasks to terminal state."""
        should_stop = self._prepare_stop_state()
        tick_drain_task, tick_consumer_task = self._capture_tick_shutdown_tasks()
        candle_flush_task = getattr(self, "_candle_flush_task", None)
        tasks = [
            task
            for task in (tick_drain_task, tick_consumer_task, candle_flush_task)
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for task in (tick_drain_task, tick_consumer_task, candle_flush_task):
            if task is not None and task.done():
                with suppress(asyncio.CancelledError, Exception):
                    task.result()
        self._tick_drain_task = None
        self._tick_consumer_task = None
        if hasattr(self, "_candle_flush_task"):
            self._candle_flush_task = None
        self._event_loop_thread_id = None
        self._main_loop = None
        self._tick_executor.shutdown(wait=False, cancel_futures=False)
        stop_fallback_worker = getattr(self, "_stop_fallback_tick_worker", None)
        if callable(stop_fallback_worker):
            stop_fallback_worker()
        if should_stop:
            self._stop_worker_threads_for_shutdown()
        # The production lifecycle awaits async_stop rather than stop().
        # Flush the normalized tape after its tick producers have settled.
        archive = getattr(self, "_replay_archive", None)
        if archive is not None:
            await asyncio.to_thread(archive.close)

    def _settle_cancelled_tick_task(
        self, task: asyncio.Task[Any] | None, *, name: str
    ) -> bool:
        if task is None:
            return True
        if task.done():
            with suppress(asyncio.CancelledError, Exception):
                task.result()
            return True
        try:
            task.cancel()
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("%s cancel raised: %s", name, exc)
            return False
        loop = task.get_loop()
        if loop.is_closed():
            self._logger.warning(
                "MDM_TICK_TASK_UNSETTLED_ON_CLOSED_LOOP name=%s",
                name,
                extra={"event": "MDM_TICK_TASK_UNSETTLED_ON_CLOSED_LOOP", "task": name},
            )
            return False
        if loop.is_running():

            def _consume_terminal_result(done: asyncio.Task[Any]) -> None:
                with suppress(asyncio.CancelledError, Exception):
                    done.result()

            task.add_done_callback(_consume_terminal_result)
            self._logger.warning(
                "MDM_TICK_TASK_CANCEL_DEFERRED_RUNNING_LOOP name=%s",
                name,
                extra={
                    "event": "MDM_TICK_TASK_CANCEL_DEFERRED_RUNNING_LOOP",
                    "task": name,
                },
            )
            return False
        with suppress(asyncio.CancelledError, Exception):
            loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        return task.done()

    def stop(self) -> None:
        archive = getattr(self, "_replay_archive", None)
        if archive is not None:
            archive.close()
        self._stop_candle_flush_task()
        stop_fallback_worker = getattr(self, "_stop_fallback_tick_worker", None)
        if callable(stop_fallback_worker):
            stop_fallback_worker()
        should_stop = self._prepare_stop_state()
        tick_drain_task, tick_consumer_task = self._capture_tick_shutdown_tasks()
        drain_settled = self._settle_cancelled_tick_task(
            tick_drain_task, name="tick drain"
        )
        consumer_settled = self._settle_cancelled_tick_task(
            tick_consumer_task, name="tick consumer"
        )
        if not drain_settled or not consumer_settled:
            self._logger.warning(
                "MDM_TICK_TASK_SHUTDOWN_UNSETTLED drain_settled=%s consumer_settled=%s",
                drain_settled,
                consumer_settled,
                extra={
                    "event": "MDM_TICK_TASK_SHUTDOWN_UNSETTLED",
                    "drain_settled": drain_settled,
                    "consumer_settled": consumer_settled,
                },
            )
        self._tick_drain_task = None
        self._tick_consumer_task = None
        self._event_loop_thread_id = None
        self._main_loop = None
        self._tick_executor.shutdown(wait=False, cancel_futures=False)
        if should_stop:
            self._stop_worker_threads_for_shutdown()

    def set_ws_connected(self, connected: bool) -> None:
        """Record WebSocket connectivity state for health reporting."""

        self._ws_connected = bool(connected)
        self._ws_connect_task_started = bool(
            self.ws_status_snapshot().get("connect_task_alive")
        )
        self._ws_started = bool(connected)
        if not connected and not self._ws_connect_task_started:
            self._ws_start_requested = False
        if self._ws_connected:
            pending_tokens = sorted(
                self._pending_subscriptions or self._pending_subscription_tokens
            )
            if pending_tokens:
                self._logger.info(
                    "WS_PENDING_SUBSCRIPTION_FLUSH count=%s",
                    len(pending_tokens),
                    extra={
                        "event": "WS_PENDING_SUBSCRIPTION_FLUSH",
                        "count": len(pending_tokens),
                    },
                )
            self._reconcile_ws_subscriptions()
            self._pending_subscription_tokens.clear()
            self._pending_subscriptions.clear()

    def register_heartbeat_callback(self, callback: Callable[[float], None]) -> None:
        """Register callback invoked whenever a heartbeat is recorded.

        Args:
            callback: Callable receiving the heartbeat timestamp.

        Returns:
            None.

        Raises:
            ValueError: If *callback* is not callable.
        """

        self._logger.debug(
            "Entered MarketDataManager.register_heartbeat_callback",
            extra={"event": "market_data_register_heartbeat"},
        )
        if not callable(callback):
            self._logger.error(
                (
                    "Failure in MarketDataManager.register_heartbeat_callback: "
                    "invalid callback"
                ),
                extra={"event": "market_data_register_heartbeat_invalid"},
            )
            raise ValueError("callback must be callable")
        with self._lock:
            if callback in self._heartbeat_callbacks:
                self._logger.info(
                    "Condition met: market_data_register_heartbeat_duplicate",
                    extra={"event": "market_data_register_heartbeat_duplicate"},
                )
                return
            self._heartbeat_callbacks.append(callback)

    def bump_heartbeat(self, ts: float | None = None) -> None:
        """Update the last heartbeat timestamp for stale detection.

        Args:
            ts: Optional monotonic timestamp provided by caller.

        Returns:
            None.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketDataManager.bump_heartbeat",
            extra={"event": "market_data_bump_heartbeat"},
        )

        self._last_hb_mono = float(ts) if ts is not None else time.monotonic()
        callbacks: list[Callable[[float], None]]
        with self._lock:
            callbacks = list(self._heartbeat_callbacks)
        if not callbacks:
            return
        for callback in callbacks:
            try:
                callback(self._last_hb_mono)
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in MarketDataManager.bump_heartbeat callback: %s",
                    exc,
                    extra={"event": "market_data_heartbeat_callback_error"},
                )

    def heartbeat_age(self) -> float | None:
        """Return the seconds elapsed since the last recorded heartbeat."""

        if self._last_hb_mono is None:
            return None
        return max(0.0, time.monotonic() - self._last_hb_mono)

    # ------------------------------------------------------------------
    # Broker account snapshot accessors
    async def get_account_snapshot(self, *, force: bool = False) -> dict[str, float]:
        """Return cached broker margin snapshot sourced via the MDM.

        Args:
            force: Force refresh from the broker when ``True``.

        Returns:
            dict[str, float]: Normalized margin snapshot keyed by broker fields.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketDataManager.get_account_snapshot",
            extra={"event": "mdm_account_snapshot_enter", "force": force},
        )

        now = time.time()
        with self._account_lock:
            cache_age = now - self._account_updated_at
            cache_valid = (
                bool(self._account_snapshot)
                and cache_age < self._account_cache_ttl
                and not force
            )
            if cache_valid:
                self._logger.debug(
                    "Condition met: mdm_account_cache_hit",
                    extra={
                        "event": "mdm_account_cache_hit",
                        "age": round(cache_age, 2),
                        "ttl": self._account_cache_ttl,
                    },
                )
                return dict(self._account_snapshot)

        segment = self._account_segment
        snapshot: dict[str, float] = {}
        response: Any | None = None
        try:
            balance_fetcher = getattr(self._broker, "get_available_balance", None)
            if callable(balance_fetcher):
                available = await balance_fetcher(segment=segment)
                if available is not None:
                    numeric_available = float(available)
                    if math.isfinite(numeric_available) and numeric_available >= 0.0:
                        snapshot = {"available": numeric_available}

            if snapshot:
                with self._account_lock:
                    self._account_snapshot = snapshot
                    self._account_updated_at = time.time()
                self._logger.info(
                    "mdm_account_snapshot_updated",
                    extra={
                        "event": "mdm_account_snapshot_updated",
                        "segment": segment,
                        "available": snapshot.get("available"),
                        "net": snapshot.get("net"),
                        "used": snapshot.get("used"),
                    },
                )
                return dict(snapshot)

            self._logger.error(
                "mdm_account_snapshot_empty",
                extra={"event": "mdm_account_snapshot_empty", "segment": segment},
            )
        except BrokerAuthenticationError:
            with self._account_lock:
                self._account_snapshot = {}
                self._account_updated_at = 0.0
            raise
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in MarketDataManager.get_account_snapshot: %s",
                exc,
                extra={"event": "mdm_account_snapshot_error", "segment": segment},
                exc_info=exc,
            )

        with self._account_lock:
            fallback = dict(self._account_snapshot)
        if fallback:
            self._logger.info(
                "Condition met: mdm_account_snapshot_fallback",
                extra={
                    "event": "mdm_account_snapshot_fallback",
                    "segment": segment,
                    "available": fallback.get("available"),
                },
            )
        return fallback

    def get_available_balance(self, *, force: bool = False) -> float | None:
        """Return latest available margin balance from cached snapshot.

        Args:
            force: Force refresh of the underlying account snapshot when ``True``.

        Returns:
            float | None: Positive available margin balance when present.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketDataManager.get_available_balance",
            extra={"event": "mdm_available_balance_enter", "force": force},
        )
        try:
            broker = getattr(self, "_broker_client", None) or getattr(
                self, "_broker", None
            )
            if broker is not None:
                segment = _resolve_account_segment()
                if hasattr(broker, "get_available_balance"):
                    try:
                        live_balance = broker.get_available_balance(segment=segment)  # type: ignore[call-arg]
                        numeric_live = (
                            float(live_balance) if live_balance is not None else None
                        )
                        if numeric_live is not None and not math.isfinite(numeric_live):
                            numeric_live = None
                        if numeric_live is not None:
                            resolved_balance = float(numeric_live)
                            # [FIX] Throttled INFO log
                            if time.time() - self._last_balance_log_time >= 60.0:
                                self._logger.debug(
                                    "mdm_available_balance_resolved",
                                    extra={
                                        "event": "mdm_available_balance_resolved",
                                        "key": "available",
                                        "balance": round(resolved_balance, 2),
                                        "source": "broker_available",
                                    },
                                )
                                self._last_balance_log_time = time.time()
                            return resolved_balance
                    except BrokerAuthenticationError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        self._logger.error(
                            "mdm_available_balance_direct_error: %s",
                            exc,
                            extra={"event": "mdm_available_balance_direct_error"},
                            exc_info=exc,
                        )
                return None
        except BrokerAuthenticationError:
            with self._account_lock:
                self._account_snapshot = {}
                self._account_updated_at = 0.0
            raise
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "mdm_available_balance_margin_error: %s",
                exc,
                extra={"event": "mdm_available_balance_margin_error"},
                exc_info=exc,
            )

        snapshot = self.get_account_snapshot(force=force)
        if not isinstance(snapshot, Mapping):
            self._logger.error(
                "mdm_available_balance_missing_snapshot",
                extra={"event": "mdm_available_balance_missing_snapshot"},
            )
            return None

        candidate_keys = (
            "available",
            "available_cash",
            "live_balance",
            "cash",
            "net",
        )
        for key in candidate_keys:
            value = snapshot.get(key)
            numeric = _coerce_positive_float(value)
            if numeric is not None:
                self._logger.debug(
                    "mdm_available_balance_resolved",
                    extra={
                        "event": "mdm_available_balance_resolved",
                        "key": key,
                        "balance": round(numeric, 2),
                        "source": "account_snapshot",
                    },
                )
                return float(numeric)

        self._logger.error(
            "mdm_available_balance_unavailable",
            extra={"event": "mdm_available_balance_unavailable"},
        )
        return None

    # ------------------------------------------------------------------
    # Public API
    def _canonical_symbol(self, symbol: str) -> str:
        requested = str(symbol or "")
        value = canonical_symbol(requested)
        if value.count(":") != 1:
            raise RuntimeError(f"Malformed canonical symbol: {value}")
        if requested.strip().upper() != value:
            self._logger.info(
                "SYMBOL_CANONICALIZED requested=%s canonical=%s",
                requested,
                value,
                extra={
                    "event": "SYMBOL_CANONICALIZED",
                    "requested": requested,
                    "canonical": value,
                },
            )
        return value

    def _resolve_instrument(self, symbol: str) -> ResolvedInstrument:
        """Resolve canonical and broker symbols. Args: symbol; Returns: resolved instrument; Raises: none."""
        canonical_value = self._canonical_symbol(symbol)
        exchange, tradingsymbol = canonical_value.split(":", 1)
        broker_symbol = canonical_value
        token = self._symbol_to_token.get(canonical_value) or self._token_by_symbol.get(
            canonical_value
        )
        resolver = getattr(self, "_resolver", None)
        if resolver is not None and hasattr(resolver, "resolve_symbol"):
            try:
                resolved = resolver.resolve_symbol(canonical_value)
                if resolved:
                    broker_symbol = str(
                        resolved.get("broker_symbol")
                        or resolved.get("exchange_symbol")
                        or f"{resolved.get('exchange', exchange)}:{resolved.get('tradingsymbol', tradingsymbol)}"
                    )
                    token = (
                        int(
                            resolved.get("instrument_token")
                            or resolved.get("token")
                            or token
                            or 0
                        )
                        or None
                    )
                    exchange = str(resolved.get("exchange") or exchange)
                    tradingsymbol = str(resolved.get("tradingsymbol") or tradingsymbol)
            except Exception as exc:  # noqa: BLE001
                self._logger.error("Failure in _resolve_instrument: %s", exc)
        if canonical_value == "NSE:NIFTY":
            if token is None:
                self._logger.error(
                    "SPOT_TOKEN_RESOLUTION_FAILED symbol=NSE:NIFTY reason=token_not_found"
                )
            else:
                self._logger.info(
                    "SPOT_BROKER_SYMBOL_RESOLVED canonical=NSE:NIFTY broker_symbol=%s token=%s",
                    broker_symbol,
                    token,
                )
        return ResolvedInstrument(
            canonical_symbol=canonical_value,
            broker_symbol=broker_symbol,
            instrument_token=token,
            exchange=exchange,
            tradingsymbol=tradingsymbol,
        )

    def _reconcile_ws_subscriptions(self) -> None:
        """Apply desired token set to websocket transport. Args: none. Returns: none. Raises: none."""

        ws = self._ws
        if ws is None or not hasattr(ws, "set_tokens"):
            return

        try:
            desired_snapshot = set(self._desired_tokens)
            dispatched_snapshot = set(
                getattr(self, "_dispatched_subscriptions", set()) or set()
            )
            undispatched = sorted(desired_snapshot - dispatched_snapshot)
            changed = ws.set_tokens(sorted(self._desired_tokens))
            if not changed and undispatched:
                resubscribe = getattr(ws, "resubscribe", None)
                subscribe = getattr(ws, "subscribe", None)
                if callable(resubscribe):
                    resubscribe(undispatched)
                elif callable(subscribe):
                    result = subscribe(undispatched)
                    if inspect.isawaitable(result):
                        self._dispatch_awaitable_callback_result(
                            result,
                            symbol=",".join(str(t) for t in undispatched),
                            callback=subscribe,
                        )
            self._dispatched_subscriptions.update(desired_snapshot)
            connected = self._is_ws_connected()
            self._logger.debug(
                "ws_tokens_reconciled desired=%d changed=%s connected=%s",
                len(desired_snapshot),
                changed,
                connected,
                extra={
                    "event": "ws_tokens_reconciled",
                    "desired_tokens": len(desired_snapshot),
                    "changed": changed,
                    "connected": connected,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("ws token reconcile deferred: %s", exc)

        if hasattr(ws, "is_connected") and not self._is_ws_connected():
            self._pending_subscription_tokens.update(self._desired_tokens)
            self._pending_subscriptions.update(self._desired_tokens)
            return

    def reconcile_active_subscriptions(
        self, desired_tokens: set[int]
    ) -> dict[str, int]:
        """Reconcile WebSocket subscriptions to exactly the desired token set.

        Replaces the futures-specific purge model with a generic set-difference
        approach:
            to_add    = desired_tokens - current_ws_tokens
            to_remove = current_ws_tokens - desired_tokens

        The basket token list is supplemented by live bracket/open-position
        tokens before any removal. A selected-ATM rotation may remove context
        contracts, but must not remove a held position's tick/depth feed.

        Args:
            desired_tokens: Complete set of int tokens the bot should subscribe
                to — typically active_basket_tokens from BotContext.

        Returns:
            dict with keys: desired, before, added, removed, after
            (all int counts — safe to log directly).

        Raises:
            None — all errors caught internally.
        """
        desired = {int(t) for t in desired_tokens if t and int(t) > 0}
        external_protected, protection_complete = self._external_protected_symbols()

        with self._lock:
            # An ATM basket is NOT the full protected subscription universe.
            # A newly selected strike must never unsubscribe an open option,
            # active bracket, pending order, or unresolved broker exposure.
            protected_symbols = self._protected_live_symbols_locked(external_protected)
            protected_tokens, unresolved_protected = self._protected_tokens_locked(
                protected_symbols
            )
            preserved = len(protected_tokens - desired)
            desired.update(protected_tokens)
            ws = self._ws
            if ws is not None:
                snapshot_fn = getattr(ws, "tokens_snapshot", None)
                if callable(snapshot_fn):
                    try:
                        current_ws: set[int] = {int(t) for t in snapshot_fn()}
                    except Exception:
                        current_ws = set(self._desired_tokens)
                else:
                    current_ws = {int(t) for t in getattr(ws, "_tokens", set())}
            else:
                current_ws = set(self._desired_tokens)

            # An incomplete ownership snapshot is not proof that existing
            # subscriptions are safe to remove. Still admit new basket tokens.
            if not protection_complete or unresolved_protected:
                desired.update(self._desired_tokens)
                desired.update(current_ws)
            before = len(current_ws)
            to_add = desired - current_ws
            to_remove = current_ws - desired

            # Update canonical desired-token set
            self._desired_tokens = set(desired)

            # Remove stale tokens from all internal maps (never protected symbols)
            for token in to_remove:
                self._desired_tokens.discard(token)
                self._pending_subscription_tokens.discard(token)
                self._pending_subscriptions.discard(token)
                self._dispatched_subscriptions.discard(token)
                self._confirmed_subscriptions.discard(token)
                # Remove stale symbol mappings if they are not in desired
                mapped_sym = self._symbol_by_token.get(
                    token
                ) or self._token_to_symbol.get(token)
                if mapped_sym:
                    canonical_mapped = self._canonical_symbol(str(mapped_sym))
                    if canonical_mapped in protected_symbols:
                        continue
                    self._cleanup_noncritical_live_symbol(canonical_mapped)
                    token_for_sym = self._current_symbol_token_locked(canonical_mapped)
                    # Only remove mapping if this token is the canonical one
                    if token_for_sym == token:
                        self._symbol_by_token.pop(token, None)
                        self._token_to_symbol.pop(token, None)

            for token in sorted(desired):
                mapped_sym = self._symbol_by_token.get(
                    token
                ) or self._token_to_symbol.get(token)
                if not mapped_sym:
                    continue
                self._ensure_symbol_subscription_generation_locked(
                    str(mapped_sym),
                    token,
                    was_active=(token in current_ws),
                    reason="reconcile_active_subscriptions",
                )

        # Apply to WebSocket transport (outside lock)
        try:
            if ws is not None and hasattr(ws, "set_tokens"):
                ws.set_tokens(sorted(desired))
                with self._lock:
                    self._dispatched_subscriptions.update(desired)
        except Exception as exc:  # noqa: BLE001
            self._logger.warning(
                "reconcile_active_subscriptions ws.set_tokens failed: %s", exc
            )

        after = len(desired)
        result = {
            "desired": len(desired),
            "before": before,
            "added": len(to_add),
            "removed": len(to_remove),
            "after": after,
            "protected_tokens_retained": preserved,
            "protected_symbols_unresolved": len(unresolved_protected),
            "protected_snapshot_complete": int(protection_complete),
        }
        if preserved or unresolved_protected:
            self._logger.warning(
                "PROTECTED_SUBSCRIPTIONS_RETAINED retained=%s "
                "unresolved_count=%s held_symbols=%s",
                preserved,
                len(unresolved_protected),
                sorted(protected_symbols)[:8],
            )
        self._logger.info(
            "SUBSCRIPTION_RECONCILED desired=%d current_before=%d added=%d removed=%d current_after=%d",
            result["desired"],
            result["before"],
            result["added"],
            result["removed"],
            result["after"],
            extra={"event": "SUBSCRIPTION_RECONCILED", **result},
        )
        return result

    def _required_live_symbols(self) -> set[str]:
        """Return symbols that are currently critical for live WS health."""
        # Keep this ownership boundary safe during early lifecycle diagnostics
        # and lightweight construction. Normal production instances already
        # initialize the mapping in __init__.
        required_since = getattr(self, "_required_symbol_since_mono", None)
        if not isinstance(required_since, dict):
            required_since = {}
            self._required_symbol_since_mono = required_since
        required: set[str] = set()

        def add(value: Any) -> None:
            if value is None:
                return
            if isinstance(value, str):
                text = value.strip()
                if text:
                    required.add(self._canonical_symbol(text))
                return
            if isinstance(value, Mapping):
                return
            if isinstance(value, Iterable) and not isinstance(
                value, (bytes, bytearray)
            ):
                for item in value:
                    add(item)

        basket = getattr(self, "_active_contract_basket", None)
        add(self._basket_value(basket, "spot_symbol", None) or "NSE:NIFTY")
        add(self._basket_value(basket, "futures_symbol", None))
        add(self._basket_value(basket, "active_futures_symbol", None))
        add(self._basket_value(basket, "selected_ce", None))
        add(self._basket_value(basket, "selected_pe", None))
        # Nearby option strikes are context-only; the selected pair owns recovery.
        add(getattr(self, "_open_position_symbols", set()))
        add(getattr(self, "_active_bracket_symbols", set()))
        current = {sym for sym in required if sym}
        now = time.monotonic()
        for sym in current:
            self._required_symbol_since_mono.setdefault(sym, now)
        for sym in list(self._required_symbol_since_mono):
            if sym not in current:
                self._required_symbol_since_mono.pop(sym, None)
        return current

    def _cleanup_noncritical_live_symbol(self, symbol: str) -> None:
        """Drop no-longer-required live/watchdog state while preserving history."""
        canonical = self._canonical_symbol(symbol)
        if canonical in self._required_live_symbols():
            return
        self._active_subscribed_symbols.discard(canonical)
        self._tracked_symbols.discard(canonical)
        self._suspended_context_symbols.discard(canonical)
        self._suspended_context_symbol_until.pop(canonical, None)
        self._symbols_with_tick.discard(canonical)
        self._last_valid_live_tick_mono.pop(canonical, None)
        self._live_ws_receipts_60s.pop(canonical, None)
        self._required_symbol_since_mono.pop(canonical, None)

    def _resolve_symbol_for_token(self, token: int) -> str | None:
        """Best-effort reverse token lookup for subscription safety."""
        token_int = int(token)
        mapped = self._symbol_by_token.get(token_int) or self._token_to_symbol.get(
            token_int
        )
        if mapped:
            return self._canonical_symbol(str(mapped))
        resolver = getattr(self, "_resolver", None)
        for method_name in (
            "get_symbol",
            "resolve_token_to_symbol",
            "symbol_for_token",
        ):
            method = getattr(resolver, method_name, None)
            if callable(method):
                try:
                    symbol = method(token_int)
                except Exception:
                    symbol = None
                if symbol:
                    return self._canonical_symbol(str(symbol))
        for method_name in ("lookup", "get_instrument"):
            method = getattr(resolver, method_name, None)
            if callable(method):
                try:
                    row = method(token_int)
                except Exception:
                    row = None
                if isinstance(row, Mapping):
                    symbol = row.get("symbol") or row.get("tradingsymbol")
                    exchange = row.get("exchange") or "NFO"
                    if symbol:
                        raw = str(symbol).upper()
                        return self._canonical_symbol(
                            raw if ":" in raw else f"{exchange}:{raw}"
                        )
        return None

    def _is_stale_nifty_future_subscription(
        self, symbol: str | None, active_future: str | None
    ) -> bool:
        canonical = canonical_nifty_future_symbol(symbol)
        active = canonical_nifty_future_symbol(active_future)
        return bool(canonical and active and canonical != active)

    def _basket_value(self, basket: Any, key: str, default: Any = None) -> Any:
        if isinstance(basket, Mapping):
            return basket.get(key, default)
        return getattr(basket, key, default)

    def _safe_canonical_for_basket(self, symbol: Any) -> str:
        text = str(symbol or "").strip()
        if not text:
            return ""
        try:
            return self._canonical_symbol(text)
        except Exception:
            try:
                return canonical_symbol(text)
            except Exception:
                normalized = enforce_canonical(normalize_symbol(text))
                alias = normalized.replace(" ", "")
                if alias in {"NSE:NIFTY50", "NIFTY50"} or normalized in {
                    "NSE:NIFTY 50",
                    "NIFTY 50",
                }:
                    return "NSE:NIFTY"
                return normalized

    def _basket_token_map(self, basket: Any) -> dict[str, int]:
        token_map: dict[str, int] = {}
        raw_map = self._basket_value(basket, "token_by_symbol", {}) or {}
        if isinstance(raw_map, Mapping):
            for sym, tok in raw_map.items():
                try:
                    token = int(tok)
                except Exception:
                    continue
                if token <= 0:
                    continue
                text = str(sym or "").strip()
                canonical = self._safe_canonical_for_basket(text)
                for key in {
                    text,
                    text.upper(),
                    canonical,
                    canonical.split(":", 1)[-1] if ":" in canonical else canonical,
                }:
                    if key:
                        token_map[key] = token
        symbols = list(
            self._basket_value(basket, "all_symbols", None)
            or self._basket_value(basket, "symbols", [])
            or []
        )
        tokens = list(self._basket_value(basket, "all_tokens", []) or [])
        for sym, tok in zip(symbols, tokens, strict=False):
            try:
                token = int(tok)
            except Exception:
                continue
            text = str(sym or "").strip()
            canonical = self._safe_canonical_for_basket(text)
            for key in {
                text,
                text.upper(),
                canonical,
                canonical.split(":", 1)[-1] if ":" in canonical else canonical,
            }:
                if key:
                    token_map.setdefault(key, token)
        return token_map

    def _clamp_option_tokens(
        self,
        tokens: list[int],
        token_map: Mapping[str, int],
        selected_ce: str,
        selected_pe: str,
    ) -> list[int]:
        """Args: token list, symbol->token map, selected pair. Returns: tokens
        with option tokens clamped to MAX_ACTIVE_OPTION_SYMBOLS (alias
        MAX_LIVE_OPTION_SYMBOLS, default 8); selected CE/PE always kept; non
        option tokens (spot/futures) never clamped. DIAGNOSTIC_FULL_UNIVERSE
        bypasses. Raises: none.
        """
        max_options = parse_int_env(
            os.getenv("MAX_ACTIVE_OPTION_SYMBOLS")
            or os.getenv("MAX_LIVE_OPTION_SYMBOLS"),
            8,
        )
        diagnostic = str(
            os.getenv("DIAGNOSTIC_FULL_UNIVERSE", "false") or "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        if diagnostic or max_options <= 0:
            return tokens
        symbol_by_token: dict[int, str] = {}
        for sym, tok in (token_map or {}).items():
            try:
                symbol_by_token.setdefault(int(tok), str(sym))
            except (TypeError, ValueError):
                continue

        def _is_option(tok: int) -> bool:
            sym = symbol_by_token.get(tok, "")
            return sym.endswith(("CE", "PE"))

        option_tokens = [t for t in tokens if _is_option(t)]
        if len(option_tokens) <= max_options:
            return tokens
        priority: list[int] = []
        for sel in (selected_ce, selected_pe):
            tok = token_map.get(sel) or token_map.get(
                sel.split(":", 1)[-1] if ":" in sel else sel
            )
            if tok:
                try:
                    priority.append(int(tok))
                except (TypeError, ValueError):
                    pass
        kept: list[int] = list(dict.fromkeys(priority))
        for tok in option_tokens:
            if len(kept) >= max_options:
                break
            if tok not in kept:
                kept.append(tok)
        kept_set = set(kept)
        clamped = [t for t in tokens if (not _is_option(t)) or t in kept_set]
        self._logger.warning(
            "MDM_OPTION_TOKENS_CLAMPED full_option_count=%d capped_option_count=%d max_options=%d",
            len(option_tokens),
            len(kept),
            max_options,
            extra={
                "event": "MDM_OPTION_TOKENS_CLAMPED",
                "full_option_count": len(option_tokens),
                "capped_option_count": len(kept),
                "max_options": max_options,
            },
        )
        return clamped

    def set_active_contract_basket(self, basket: Any) -> None:
        """Commit active basket tokens/subscriptions without clearing on incomplete payloads."""
        tokens = [
            int(tok)
            for tok in (self._basket_value(basket, "all_tokens", []) or [])
            if tok
        ]
        if not tokens:
            # all_tokens absent — reconstruct from token_by_symbol if available.
            token_map_raw = self._basket_value(basket, "token_by_symbol", {}) or {}
            if isinstance(token_map_raw, Mapping):
                tokens = list(
                    dict.fromkeys(
                        int(t) for t in token_map_raw.values() if t and int(t) > 0
                    )
                )
        if not tokens:
            selected_ce = str(self._basket_value(basket, "selected_ce", "") or "")
            selected_pe = str(self._basket_value(basket, "selected_pe", "") or "")
            self._logger.warning(
                "MDM_ACTIVE_BASKET_IGNORED reason=missing_tokens selected_ce=%s selected_pe=%s",
                selected_ce,
                selected_pe,
                extra={
                    "event": "MDM_ACTIVE_BASKET_IGNORED",
                    "reason": "missing_tokens",
                    "selected_ce": selected_ce,
                    "selected_pe": selected_pe,
                },
            )
            return
        token_map = self._basket_token_map(basket)
        selected_ce = str(self._basket_value(basket, "selected_ce", "") or "")
        selected_pe = str(self._basket_value(basket, "selected_pe", "") or "")
        # Hard fail-safe: regardless of which path built this basket (SSOT,
        # dynamic refresh, legacy), the option token set is clamped to the
        # canonical cap before any WS/MDM/polling subscription derives from it.
        tokens = self._clamp_option_tokens(tokens, token_map, selected_ce, selected_pe)
        selected_ce_token = (
            self._basket_value(basket, "selected_ce_token", None)
            or token_map.get(selected_ce)
            or token_map.get(
                selected_ce.split(":", 1)[-1] if ":" in selected_ce else selected_ce
            )
        )
        selected_pe_token = (
            self._basket_value(basket, "selected_pe_token", None)
            or token_map.get(selected_pe)
            or token_map.get(
                selected_pe.split(":", 1)[-1] if ":" in selected_pe else selected_pe
            )
        )
        self._logger.info(
            "MDM_ACTIVE_BASKET_ACCEPTED token_count=%d selected_ce=%s selected_ce_token=%s selected_pe=%s selected_pe_token=%s",
            len(tokens),
            selected_ce,
            selected_ce_token,
            selected_pe,
            selected_pe_token,
            extra={
                "event": "MDM_ACTIVE_BASKET_ACCEPTED",
                "token_count": len(tokens),
                "selected_ce": selected_ce,
                "selected_ce_token": selected_ce_token,
                "selected_pe": selected_pe,
                "selected_pe_token": selected_pe_token,
            },
        )
        with self._lock:
            self._active_contract_basket = basket
            self._invalidate_priority_context_cache()
            previous_tokens: dict[str, int | None] = {}
            for sym, tok in token_map.items():
                canonical = self._safe_canonical_for_basket(sym)
                if canonical:
                    previous_tokens[canonical] = self._current_symbol_token_locked(
                        canonical
                    )
                    self._set_symbol_token_mapping(
                        canonical, int(tok), source="active_contract_basket"
                    )
        self._replace_desired_tokens_from_basket(
            tokens,
            reason="active_contract_basket",
            previous_tokens=previous_tokens,
        )

    def _persistent_context_tokens(self) -> set[int]:
        """Return tokens that should persist outside active option rotations."""
        return set()

    def _external_protected_symbols(self) -> tuple[set[str], bool]:
        """Read protected symbols unlocked; distinguish failed and empty snapshots."""
        symbols: set[str] = set()
        complete = True
        manager = getattr(self, "_position_manager", None)
        if manager is None:
            return symbols, complete

        def _add_symbol(raw_symbol: Any) -> None:
            nonlocal complete
            if isinstance(raw_symbol, str) and raw_symbol.strip():
                symbols.add(self._canonical_symbol(raw_symbol.strip()))
            else:
                complete = False

        def _read_rows(method_name: str) -> Any:
            nonlocal complete
            getter = getattr(manager, method_name, None)
            try:
                if not callable(getter):
                    raise TypeError("snapshot getter unavailable")
                rows = getter()
                if (
                    not isinstance(rows, Iterable)
                    or isinstance(rows, (str, bytes, bytearray))
                    or (
                        isinstance(rows, Mapping)
                        and method_name != "get_quarantined_broker_exposures"
                    )
                ):
                    raise TypeError("snapshot shape unavailable")
                return rows
            except Exception as exc:  # noqa: BLE001 - never block ticks/rotations
                complete = False
                log_throttled(
                    self._logger,
                    f"mdm_protected_lookup_failed:{method_name}",
                    f"MDM_PROTECTED_SYMBOLS_LOOKUP_FAILED source={method_name} "
                    f"error={exc}",
                    interval_sec=60.0,
                    level=logging.WARNING,
                )
                return ()

        for pos in _read_rows("get_open_positions"):
            raw = getattr(pos, "symbol", None)
            if raw is None and isinstance(pos, Mapping):
                raw = pos.get("symbol")
            _add_symbol(raw)

        for order in _read_rows("get_pending_orders"):
            raw = getattr(order, "symbol", None)
            if raw is None and isinstance(order, Mapping):
                raw = order.get("symbol")
            _add_symbol(raw)

        quarantined = _read_rows("get_quarantined_broker_exposures")
        if isinstance(quarantined, Mapping):
            for key, row in quarantined.items():
                _add_symbol(key)
                if isinstance(row, Mapping) and row.get("symbol"):
                    _add_symbol(row.get("symbol"))
        elif isinstance(quarantined, Iterable) and not isinstance(
            quarantined, (str, bytes, bytearray)
        ):
            for row in quarantined:
                if isinstance(row, Mapping):
                    _add_symbol(row.get("symbol"))
                else:
                    _add_symbol(row)

        return symbols, complete

    def _protected_live_symbols_locked(
        self, external_symbols: Iterable[str] = ()
    ) -> set[str]:
        """Union MDM-owned and externally fetched protected canonical symbols."""
        protected: set[str] = set()
        for source in (
            getattr(self, "_active_bracket_symbols", set()) or set(),
            getattr(self, "_open_position_symbols", set()) or set(),
            external_symbols,
        ):
            for symbol in source:
                text = str(symbol or "").strip()
                if text:
                    protected.add(self._canonical_symbol(text))
        return protected

    def _protected_tokens_locked(
        self, protected_symbols: Iterable[str]
    ) -> tuple[set[int], list[str]]:
        """Resolve canonical tokens for protected symbols under self._lock."""
        protected_tokens: set[int] = set()
        unresolved: list[str] = []
        for symbol in sorted(set(protected_symbols)):
            token_num = self._current_symbol_token_locked(symbol) or 0
            if token_num > 0:
                protected_tokens.add(token_num)
            else:
                unresolved.append(symbol)
        return protected_tokens, unresolved

    def _replace_desired_tokens_from_basket(
        self,
        tokens: Iterable[int],
        *,
        reason: str,
        previous_tokens: Mapping[str, int | None] | None = None,
    ) -> None:
        new_tokens = {int(t) for t in tokens if t and int(t) > 0}
        new_tokens |= self._persistent_context_tokens()
        external_protected, protection_complete = self._external_protected_symbols()
        preserved = 0
        unresolved_protected: list[str] = []
        protected_symbols: set[str] = set()
        with self._lock:
            protected_symbols = self._protected_live_symbols_locked(external_protected)
            protected_tokens, unresolved_protected = self._protected_tokens_locked(
                protected_symbols
            )
            preserved = len(protected_tokens - new_tokens)
            new_tokens.update(protected_tokens)
            old_tokens = set(self._desired_tokens)
            if not protection_complete or unresolved_protected:
                new_tokens.update(old_tokens)
                new_tokens.update(self._dispatched_subscriptions)
                new_tokens.update(self._confirmed_subscriptions)
            removed = old_tokens - new_tokens
            added = new_tokens - old_tokens
            self._desired_tokens = set(new_tokens)
            for token in removed:
                self._pending_subscription_tokens.discard(token)
                self._pending_subscriptions.discard(token)
                self._dispatched_subscriptions.discard(token)
                self._confirmed_subscriptions.discard(token)
                self._remove_symbol_token_mapping(
                    token=token,
                    reason=reason,
                    protected_symbols=protected_symbols,
                )
            for token in sorted(new_tokens):
                mapped_sym = self._symbol_by_token.get(
                    token
                ) or self._token_to_symbol.get(token)
                if not mapped_sym:
                    continue
                canonical = self._canonical_symbol(str(mapped_sym))
                prev_tok = (
                    previous_tokens.get(canonical)
                    if isinstance(previous_tokens, Mapping)
                    else None
                )
                self._ensure_symbol_subscription_generation_locked(
                    canonical,
                    token,
                    previous_token=prev_tok,
                    was_active=(token in old_tokens),
                    reason=reason,
                )
        self._reconcile_ws_subscriptions()
        if preserved or unresolved_protected:
            self._logger.warning(
                "PROTECTED_SUBSCRIPTIONS_RETAINED retained=%s "
                "unresolved_count=%s held_symbols=%s",
                preserved,
                len(unresolved_protected),
                sorted(protected_symbols)[:8],
            )
        self._logger.info(
            "MDM_DESIRED_TOKENS_REPLACED added_count=%d removed_count=%d total_count=%d",
            len(added),
            len(removed),
            len(new_tokens),
            extra={
                "event": "MDM_DESIRED_TOKENS_REPLACED",
                "added_count": len(added),
                "removed_count": len(removed),
                "total_count": len(new_tokens),
                "protected_tokens_retained": preserved,
                "protected_symbols_unresolved": len(unresolved_protected),
                "reason": reason,
            },
        )

    def _selected_option_history_required_bars(self) -> int:
        def _env_int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)) or default)
            except (TypeError, ValueError):
                return default

        return max(
            int(getattr(self, "_min_required_bars", 0) or 0),
            _env_int("MIN_INDICATOR_BARS", 20),
            _env_int("HISTORY_REQUIRED_BARS", 30),
            _env_int("HYDRATION_SELECTED_OPTION_MIN_BARS", 30),
        )

    def get_active_contract_basket(self) -> Any | None:
        return self._active_contract_basket

    def hydrate_active_contract_basket(
        self, basket: Any | None = None
    ) -> dict[str, Any]:
        """Validate quote/OHLC hydration for the active basket with explicit blockers."""
        basket = basket if basket is not None else self._active_contract_basket
        token_map = self._basket_token_map(basket)
        selected = {
            str(self._basket_value(basket, "selected_ce", "") or ""),
            str(self._basket_value(basket, "selected_pe", "") or ""),
        }
        symbols = list(
            self._basket_value(basket, "all_symbols", None)
            or self._basket_value(basket, "symbols", None)
            or []
        )
        if not symbols:
            symbols = [
                self._basket_value(basket, "spot_symbol", "NSE:NIFTY"),
                *list(self._basket_value(basket, "option_symbols", []) or []),
            ]
        min_bars = self._selected_option_history_required_bars()
        report: dict[str, Any] = {
            "hard_ready": True,
            "missing": [],
            "symbols": {},
            "hydration_min_bars_required": min_bars,
            "retry_scheduled": False,
        }
        for raw_sym in symbols:
            sym = str(raw_sym or "")
            if not sym:
                continue
            canonical = self._safe_canonical_for_basket(sym)
            is_option = canonical.startswith("NFO:NIFTY") and (
                canonical.endswith("CE") or canonical.endswith("PE")
            )
            is_future = canonical.startswith("NFO:NIFTY") and canonical.endswith("FUT")
            role = (
                "tradable_option"
                if is_option
                else "futures_context" if is_future else "spot_context"
            )
            if is_future and raw_sym != self._basket_value(
                basket, "futures_symbol", None
            ):
                self._logger.warning(
                    "MDM_BASKET_ROLE_INCONSISTENCY symbol=%s role=%s",
                    canonical,
                    role,
                    extra={
                        "event": "MDM_BASKET_ROLE_INCONSISTENCY",
                        "symbol": canonical,
                        "role": role,
                    },
                )
            token = (
                token_map.get(sym)
                or token_map.get(sym.upper())
                or token_map.get(canonical)
                or token_map.get(
                    canonical.split(":", 1)[-1] if ":" in canonical else canonical
                )
            )
            entry = {
                "role": role,
                "token": token,
                "ltp_ready": False,
                "depth_available": False,
                "bid_ask_available": False,
                "tradable_quote_ready": False,
                "quote_ready": False,
                "quote_ready_alias": "ltp_ready_compat_only",
                "quote_ready_reason": "quote_missing",
                "ohlc_ready": False,
                "bars_count": 0,
                "oi_ready": False,
                "ohlc_provisional": False,
            }
            if is_option and token is None:
                report["missing"].append(f"{sym}:token_missing")
                report["hard_ready"] = False
            quote = (
                self.get_latest_tick(sym)
                or self.get_latest_tick(canonical)
                or self.get_quote(sym)
                or self.get_quote(canonical)
            )
            if (
                isinstance(quote, dict)
                and quote.get("tick_age_s") is None
                and quote.get("age_s") is None
                and not quote.get("timestamp_ms")
                and not quote.get("last_tick_ts_ms")
            ):
                # The tick/quote dict may carry bid/ask but no age field, which makes
                # evaluate_quote_readiness report quote_age_unknown and wrongly block a
                # selected option. MDM already tracks the last quote timestamp, so
                # surface it (read-only copy) to let freshness be evaluated.
                _ts_ms = self._last_quote_ts_ms.get(
                    canonical
                ) or self._last_quote_ts_ms.get(sym)
                if _ts_ms:
                    quote = {**quote, "timestamp_ms": float(_ts_ms)}
            qr = evaluate_quote_readiness(
                canonical,
                quote,
                max_spread_pct=float(os.getenv("OPTION_MAX_SPREAD_PCT", "10") or 10),
                max_age_s=self._option_stale_seconds,
            )
            entry["ltp_ready"] = qr.ltp_ready
            entry["depth_available"] = qr.depth_available
            entry["bid_ask_available"] = qr.bid_ask_available
            entry["tradable_quote_ready"] = qr.tradable_quote_ready
            entry["quote_ready"] = qr.ltp_ready
            entry["quote_ready_reason"] = qr.reason
            if is_option and not qr.ltp_ready:
                report["missing"].append(f"{sym}:quote_missing:{qr.reason}")
                report["hard_ready"] = False
            if is_option and sym in selected and not qr.tradable_quote_ready:
                report["missing"].append(f"{sym}:tradable_quote_not_ready:{qr.reason}")
                report["hard_ready"] = False
            bars = self.get_ohlc_bars(sym) or self.get_ohlc_bars(canonical) or []
            entry["bars_count"] = len(bars)
            if is_option and sym in selected and len(bars) < min_bars:
                hydrate = getattr(self, "hydrate_symbol_history", None)
                if callable(hydrate):
                    result = hydrate(
                        sym,
                        interval="minute",
                        max_bars=min_bars,
                        reason="active_basket_hydration",
                    )
                    if inspect.isawaitable(result):
                        entry["reseed_deferred"] = True
                        entry["last_error"] = "reseed_deferred"
                        report["retry_scheduled"] = True
                        if sym not in self._active_basket_reseed_inflight:
                            self._active_basket_reseed_inflight.add(sym)
                            try:
                                loop = asyncio.get_running_loop()
                                task = loop.create_task(result)
                                task.add_done_callback(
                                    lambda _task, _sym=sym: self._active_basket_reseed_inflight.discard(
                                        _sym
                                    )
                                )
                            except RuntimeError:
                                self._active_basket_reseed_inflight.discard(sym)
                    elif isinstance(result, list) and result:
                        bars = result
                        entry["bars_count"] = len(bars)
                if entry["bars_count"] < min_bars:
                    entry["ohlc_ready"] = False
                    report["missing"].append(f"{sym}:ohlc_insufficient")
                    report["hard_ready"] = False
                elif (
                    0
                    < entry["bars_count"]
                    < int(getattr(self, "_min_required_bars", 20) or 20)
                ):
                    entry["ohlc_provisional"] = True
            elif entry["bars_count"] > 0:
                entry["ohlc_ready"] = True
            report["symbols"][sym] = entry
        return report

    def request_token_subscription(
        self,
        token: int,
        symbol: str | None = None,
    ) -> bool:
        """Ensure token subscription intent is recorded and reconciled. Args: token/symbol. Returns: success flag. Raises: none."""
        try:
            token_int = int(token)
        except Exception:
            return False
        if token_int <= 0:
            return False
        active_future = self.get_active_nifty_future_symbol_cached()
        normalized_symbol: str | None = None
        previous_token: int | None = None
        if symbol:
            normalized_symbol = self._canonical_symbol(symbol)
            if self._is_stale_nifty_future_subscription(
                normalized_symbol, active_future
            ):
                self._logger.warning(
                    "STALE_FUTURE_TOKEN_SUBSCRIPTION_REJECTED symbol=%s token=%s active=%s",
                    normalized_symbol,
                    token_int,
                    active_future,
                    extra={
                        "event": "STALE_FUTURE_TOKEN_SUBSCRIPTION_REJECTED",
                        "symbol": normalized_symbol,
                        "token": token_int,
                        "active_symbol": active_future,
                    },
                )
                self.purge_stale_nifty_futures(
                    active_future, reason="stale_future_subscription_rejected"
                )
                return False
            with self._lock:
                previous_token = self._symbol_to_token.get(normalized_symbol)
            self.register_symbol(normalized_symbol, token_int)
            if normalized_symbol.endswith(("CE", "PE")):
                self._logger.info(
                    "MDM_OPTION_SUBSCRIPTION_REQUESTED symbol=%s token=%s",
                    normalized_symbol,
                    token_int,
                )

        if active_future:
            self.purge_stale_nifty_futures(
                active_future, reason="request_token_subscription_pre"
            )
        with self._lock:
            was_desired = token_int in self._desired_tokens
            self._desired_tokens.add(token_int)
            if normalized_symbol:
                missing_generation = (
                    normalized_symbol not in self._symbol_subscription_generation
                )
                material_transition = (
                    (not was_desired)
                    or previous_token != token_int
                    or missing_generation
                )
                self._set_symbol_token_mapping(
                    normalized_symbol, token_int, source="request_token_subscription"
                )
                if material_transition:
                    if previous_token not in (None, token_int):
                        self._desired_tokens.discard(int(previous_token))
                        self._pending_subscription_tokens.discard(int(previous_token))
                        self._pending_subscriptions.discard(int(previous_token))
                        self._dispatched_subscriptions.discard(int(previous_token))
                        self._confirmed_subscriptions.discard(int(previous_token))
                    self._begin_subscription_generation_locked(
                        normalized_symbol,
                        token_int,
                        reason=(
                            "token_changed"
                            if previous_token not in (None, token_int)
                            else "new_symbol_token"
                        ),
                    )
        if active_future:
            self.purge_stale_nifty_futures(
                active_future, reason="request_token_subscription_post"
            )
        self._reconcile_ws_subscriptions()
        if normalized_symbol and normalized_symbol.endswith(("CE", "PE")):
            self._logger.info(
                "MDM_OPTION_SUBSCRIPTION_REQUEST_RECORDED symbol=%s token=%s",
                normalized_symbol,
                token_int,
            )
        return True

    def request_token_subscriptions(self, tokens: Iterable[int]) -> int:
        """Record token subscription intents. Args: tokens. Returns: number of newly added tokens. Raises: none."""

        normalized: set[int] = set()
        for token in tokens:
            try:
                token_int = int(token)
            except Exception:
                continue
            if token_int > 0:
                normalized.add(token_int)
        if not normalized:
            return 0
        active_future = self.get_active_nifty_future_symbol_cached()
        if active_future:
            self.purge_stale_nifty_futures(
                active_future, reason="request_token_subscriptions_pre"
            )
        accepted: set[int] = set()
        for token_int in sorted(normalized):
            symbol = self._resolve_symbol_for_token(token_int)
            if self._is_stale_nifty_future_subscription(symbol, active_future):
                self._logger.warning(
                    "STALE_FUTURE_TOKEN_SUBSCRIPTION_REJECTED symbol=%s token=%s active=%s",
                    symbol,
                    token_int,
                    active_future,
                    extra={
                        "event": "STALE_FUTURE_TOKEN_SUBSCRIPTION_REJECTED",
                        "symbol": symbol,
                        "token": token_int,
                        "active_symbol": active_future,
                    },
                )
                continue
            if active_future and symbol is None:
                self._logger.warning(
                    "UNKNOWN_TOKEN_IN_DESIRED_SUBSCRIPTIONS token=%s",
                    token_int,
                    extra={
                        "event": "UNKNOWN_TOKEN_IN_DESIRED_SUBSCRIPTIONS",
                        "token": token_int,
                    },
                )
            accepted.add(token_int)
        if not accepted:
            return 0
        with self._lock:
            before = len(self._desired_tokens)
            self._desired_tokens.update(accepted)
            added_count = len(self._desired_tokens) - before
            if added_count:
                self._subscription_generation += 1
        if active_future:
            self.purge_stale_nifty_futures(
                active_future, reason="request_token_subscriptions_post"
            )
        self._reconcile_ws_subscriptions()
        return added_count

    def request_token_unsubscriptions(self, tokens: Iterable[int]) -> int:
        """Record token removal intents. Args: tokens. Returns: number of removed tokens. Raises: none."""

        normalized: set[int] = set()
        for token in tokens:
            try:
                token_int = int(token)
            except Exception:
                continue
            if token_int > 0:
                normalized.add(token_int)
        if not normalized:
            return 0
        with self._lock:
            before = len(self._desired_tokens)
            self._desired_tokens.difference_update(normalized)
            removed_count = before - len(self._desired_tokens)
            for token in normalized:
                mapped_symbol = self._token_to_symbol.pop(token, None)
                if mapped_symbol is not None:
                    current = self._symbol_to_token.get(mapped_symbol)
                    if current == token:
                        self._symbol_to_token.pop(mapped_symbol, None)
        if removed_count > 0:
            self._reconcile_ws_subscriptions()
        return removed_count

    def request_token_unsubscription(
        self,
        token: int,
        symbol: str | None = None,
    ) -> bool:
        """Record token removal intent. Args: token/symbol. Returns: changed flag. Raises: none."""

        token_int = int(token)
        if token_int <= 0:
            return False
        normalized_symbol: str | None = None
        if symbol:
            normalized_symbol = self._canonical_symbol(symbol)

        changed = False
        with self._lock:
            if token_int in self._desired_tokens:
                self._desired_tokens.discard(token_int)
                changed = True
            if normalized_symbol:
                current = self._symbol_to_token.get(normalized_symbol)
                if current == token_int:
                    self._symbol_to_token.pop(normalized_symbol, None)
                    changed = True
            mapped_symbol = self._token_to_symbol.pop(token_int, None)
            if mapped_symbol is not None:
                current = self._symbol_to_token.get(mapped_symbol)
                if current == token_int:
                    self._symbol_to_token.pop(mapped_symbol, None)
                changed = True
        if changed:
            self._reconcile_ws_subscriptions()
        return changed

    def desired_token_count(self) -> int:
        """Return desired token count. Args: none. Returns: token count. Raises: none."""

        with self._lock:
            return len(self._desired_tokens)

    def desired_tokens_snapshot(self) -> list[int]:
        """Return sorted desired tokens. Args: none. Returns: tokens list. Raises: none."""

        with self._lock:
            return sorted(self._desired_tokens)

    def ws_token_count(self) -> int | None:
        """Return websocket token count if websocket exists. Args: none. Returns: token count or None. Raises: none."""
        ws = self._ws
        if ws is None:
            return None
        tokens = getattr(ws, "_tokens", None)
        if tokens is None:
            return None
        try:
            return len(tokens)
        except Exception:
            return None

    def request_symbol_unsubscription(self, symbol: str) -> bool:
        """Record symbol removal intent. Args: symbol. Returns: changed flag. Raises: none."""

        normalized = self._canonical_symbol(symbol)
        token = self._symbol_to_token.get(normalized) or self._token_by_symbol.get(
            normalized
        )
        if token is None:
            return False
        return self.request_token_unsubscription(token, symbol=normalized)

    def request_symbol_subscription(self, symbol: str) -> bool:
        """Record symbol subscription intent. Args: symbol. Returns: changed flag. Raises: none."""

        normalized = self._canonical_symbol(symbol)
        token = self._resolve_token(normalized)
        if token is None:
            return False
        return self.request_token_subscription(token, symbol=normalized)

    def request_symbol_subscriptions(self, symbols: Iterable[str]) -> int:
        """Record symbol subscription intents. Args: symbols. Returns: newly added token count. Raises: none."""

        changed = 0
        for symbol in symbols:
            if self.request_symbol_subscription(symbol):
                changed += 1
        return changed

    def disable_rest_polling(self, *, reason: str | None = None) -> None:
        """Disable the background REST poller when another component owns fallback."""

        self._rest_poll_enabled = False
        self._fallback_enabled = False
        self._rest_poll_max_symbols = 0
        if self._rest_poll_thread is not None:
            self._rest_poll_stop.set()
            self._rest_poll_thread.join(timeout=2.0)
            self._rest_poll_thread = None
            self._rest_poll_stop.clear()
        if reason:
            self._logger.info(
                "mdm_internal_rest_poller_disabled",
                extra={"event": "mdm_internal_rest_poller_disabled", "reason": reason},
            )

    def set_polling_fallback_streamer(self, streamer: Any) -> None:
        """Attach polling fallback owner. Args: streamer; Returns: none; Raises: none."""
        self._polling_fallback_streamer = streamer

    def request_fallback_refresh(self, symbol: str, *, reason: str) -> bool:
        """Request a fallback refresh. Args: symbol/reason; Returns: dispatched flag; Raises: none."""
        resolved = self._resolve_instrument(symbol)
        streamer = self._polling_fallback_streamer
        owner = "polling_streamer" if streamer is not None else "mdm_rest"
        self._logger.info(
            "MDM_FALLBACK_REFRESH_REQUESTED symbol=%s owner=%s reason=%s",
            resolved.canonical_symbol,
            owner,
            reason,
        )
        if streamer is not None:
            token = resolved.instrument_token
            if token is None:
                self._logger.info(
                    "MDM_FALLBACK_REFRESH_SKIPPED symbol=%s reason=missing_token",
                    resolved.canonical_symbol,
                )
                return False
            try:
                if hasattr(streamer, "subscribe"):
                    streamer.subscribe([int(token)])
                if hasattr(streamer, "start") and hasattr(streamer, "is_running"):
                    if not bool(streamer.is_running()):
                        streamer.start()
                return True
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "MDM_FALLBACK_REFRESH_SKIPPED symbol=%s reason=%s",
                    resolved.canonical_symbol,
                    exc,
                )
                return False
        if not self._should_refresh_symbol(resolved.canonical_symbol):
            self._logger.info(
                "MDM_FALLBACK_REFRESH_SKIPPED symbol=%s reason=rate_limited",
                resolved.canonical_symbol,
            )
            return False
        self._schedule_rest_refresh(resolved.canonical_symbol)
        return True

    def request_depth_refresh(self, symbol: str, *, reason: str) -> bool:
        """Recover executable depth for a protected instrument."""
        resolved = self._resolve_instrument(symbol)
        canonical = resolved.canonical_symbol
        mode_dispatched = False
        reassert = getattr(self._ws, "reassert_full_mode", None)
        if resolved.instrument_token is not None and callable(reassert):
            with suppress(Exception):
                mode_dispatched = bool(reassert([int(resolved.instrument_token)]))

        rest_dispatched = False
        if not mode_dispatched and self._should_refresh_symbol(canonical):
            self._schedule_rest_refresh(canonical)
            rest_dispatched = True

        self._logger.info(
            "MDM_DEPTH_REFRESH_REQUESTED symbol=%s reason=%s full_mode=%s rest=%s",
            canonical,
            reason,
            mode_dispatched,
            rest_dispatched,
            extra={
                "event": "MDM_DEPTH_REFRESH_REQUESTED",
                "symbol": canonical,
                "reason": reason,
                "full_mode_reasserted": mode_dispatched,
                "rest_refresh_dispatched": rest_dispatched,
            },
        )
        return mode_dispatched or rest_dispatched

    def subscribe(self, symbol: str, callback: TickCallback) -> None:
        """Subscribe *callback* to receive normalized ticks for *symbol*."""

        symbol = self._canonical_symbol(symbol)
        with self._lock:
            subscribers = self._subscribers[symbol]
            subscribers.add(callback)
            latest = self._latest_ticks.get(symbol)
            cached_token = self._token_by_symbol.get(symbol)
            self._active_subscribed_symbols.add(symbol)

        if latest is not None:
            try:
                callback(dict(latest))
            except Exception as exc:  # noqa: BLE001
                self._logger.debug(
                    "Warm push callback failed",
                    extra={"symbol": symbol, "error": str(exc)},
                )

        token: int | None = cached_token
        if token is None and self._resolver is not None:
            try:
                token = self._resolver.resolve(symbol)
            except Exception as exc:  # noqa: BLE001
                self._logger.debug(
                    "Resolver lookup failed",
                    extra={"symbol": symbol, "error": str(exc)},
                )
        self._seed_mapping(symbol, token)

        self._ensure_subscription(symbol)
        try:
            self._m_subs.inc()
        except Exception:  # pragma: no cover - optional metrics
            pass

    def has_subscription(self, symbol: str, callback: TickCallback) -> bool:
        """Return whether the exact callback is registered for canonical symbol ticks."""
        symbol = self._canonical_symbol(symbol)
        with self._lock:
            return callback in self._subscribers.get(symbol, set())

    def unsubscribe(self, symbol: str, callback: TickCallback) -> None:
        """Remove *callback* from subscribers of *symbol*."""

        symbol = self._canonical_symbol(symbol)
        should_unsubscribe = False
        with self._lock:
            callbacks = self._subscribers.get(symbol)
            if callbacks is None:
                return
            callbacks.discard(callback)
            if not callbacks:
                self._subscribers.pop(symbol, None)
                self._active_subscribed_symbols.discard(symbol)
                should_unsubscribe = True

        if should_unsubscribe:
            self._release_subscription(symbol)

    def get_latest_tick(self, symbol: str | int) -> dict[str, Any] | None:
        """Args: symbol; Returns: cached tick snapshot; Raises: none."""
        resolved_symbol: str | None
        if isinstance(symbol, int):
            with self._lock:
                resolved_symbol = self._symbol_by_token.get(symbol)
            if not resolved_symbol:
                return None
        else:
            if str(symbol).strip().isdigit():
                with self._lock:
                    resolved_symbol = self._symbol_by_token.get(
                        int(str(symbol).strip())
                    )
                if not resolved_symbol:
                    return None
            else:
                resolved_symbol = self._canonical_symbol(symbol)

        with self._lock:
            tick = self._tick_cache.get(resolved_symbol)
            return dict(tick) if tick is not None else None

    def get_last_tick(self, symbol: str | int) -> dict[str, Any] | None:
        """Return the most recent cached tick for *symbol*.

        Alias for :meth:`get_latest_tick` — provided so callers that use the
        ``get_last_tick`` convention work without modification.

        Args:
            symbol: Instrument identifier (symbol string or integer token).

        Returns:
            dict snapshot of the latest tick, or ``None`` if not yet received.

        Raises:
            None.
        """
        return self.get_latest_tick(symbol)

    async def ensure_fresh_tick(self, symbol: str) -> dict[str, Any] | None:
        """Args: symbol; Returns: cached tick; Raises: none."""

        normalized_symbol = self._canonical_symbol(symbol)
        tick = self.get_latest_tick(normalized_symbol)
        stale_threshold = self._ltp_stale_threshold_for_symbol(normalized_symbol)
        tick_age = self.time_since_last_tick(normalized_symbol)
        tick_stale = tick is None or (
            tick_age is not None
            and stale_threshold > 0.0
            and tick_age > stale_threshold
        )
        if tick_stale:
            self.request_fallback_refresh(normalized_symbol, reason="stale_tick")
        return tick

    def time_since_last_tick(self, symbol: str) -> float | None:
        """Args: symbol; Returns: seconds since last tick; Raises: none."""

        normalized_symbol = self._canonical_symbol(symbol)
        with self._lock:
            wallclock = self._last_tick_time.get(normalized_symbol)
            if wallclock is None:
                tick = self._tick_cache.get(normalized_symbol)
                if tick is None:
                    return None
                wallclock = self._tick_wallclock(tick)
        if not wallclock:
            return None
        return max(time.time() - float(wallclock), 0.0)

    def time_since_last_any_tick(self, symbol: str) -> float | None:
        """Return seconds since any accepted tick/quote, including REST fallback."""
        return self.time_since_last_tick(symbol)

    def time_since_last_live_ws_tick(self, symbol: str) -> float | None:
        """Return seconds since the last accepted real WebSocket tick."""
        normalized_symbol = self._canonical_symbol(symbol)
        with self._lock:
            mono = self._last_valid_live_tick_mono.get(normalized_symbol)
        if mono is None:
            return None
        return max(time.monotonic() - float(mono), 0.0)

    def _attempt_symbol_subscription_recovery(
        self, symbol: str, *, reason: str, now_mono: float | None = None
    ) -> dict[str, Any]:
        """Resubscribe one expected active symbol without mutating the basket."""
        now_value = time.monotonic() if now_mono is None else float(now_mono)
        canonical = self._canonical_symbol(symbol)
        token = self.current_live_token(canonical)
        active_future = self.get_active_nifty_future_symbol_cached()
        if active_future and canonical != active_future and canonical.endswith("FUT"):
            return {
                "attempted": False,
                "reason": "not_active_futures_symbol",
                "symbol": canonical,
                "expected_symbol": active_future,
            }
        if token is None:
            return {
                "attempted": False,
                "reason": "symbol_token_missing",
                "symbol": canonical,
            }
        with self._lock:
            current_token = self._current_symbol_token_locked(canonical)
            if current_token != int(token):
                return {
                    "attempted": False,
                    "reason": "symbol_token_mismatch",
                    "symbol": canonical,
                    "expected_token": token,
                    "actual_token": current_token,
                }
            previous_started = float(
                self._symbol_recovery_attempt_state.get(canonical, {}).get(
                    "attempt_started_mono", 0.0
                )
                or 0.0
            )
            previous_attempts = int(
                self._symbol_recovery_attempt_state.get(canonical, {}).get(
                    "attempts", 0
                )
                or 0
            )
            verification_timeout = float(
                getattr(self, "_ws_recovery_timeout_sec", 15.0) or 15.0
            )
            if previous_started and now_value - previous_started < verification_timeout:
                return {
                    "attempted": False,
                    "pending": True,
                    "reason": "verification_pending",
                    "symbol": canonical,
                    "attempts": previous_attempts,
                }
            attempts = previous_attempts + 1
            generation = self._begin_subscription_generation_locked(
                canonical, int(token), reason=reason
            )
            self._desired_tokens.add(int(token))
            self._pending_subscription_tokens.discard(int(token))
            self._pending_subscriptions.discard(int(token))
            self._dispatched_subscriptions.discard(int(token))
            self._confirmed_subscriptions.discard(int(token))
            self._symbol_recovery_attempt_state[canonical] = {
                "expected_symbol": canonical,
                "expected_token": int(token),
                "expected_subscription_generation": generation,
                "attempt_started_mono": now_value,
                "last_valid_tick_monotonic": self._last_valid_live_tick_mono.get(
                    canonical
                ),
                "attempts": attempts,
            }
        self._reconcile_ws_subscriptions()
        self._last_symbol_level_recovery_mono = now_value
        return {
            "attempted": True,
            "reason": reason,
            "symbol": canonical,
            "expected_token": int(token),
            "expected_subscription_generation": generation,
            "attempt_started_mono": now_value,
            "attempts": attempts,
        }

    def verify_symbol_subscription_recovery(self, symbol: str) -> dict[str, Any]:
        """Verify recovery only from a new expected-token, expected-generation tick."""
        canonical = self._canonical_symbol(symbol)
        with self._lock:
            state = dict(self._symbol_recovery_attempt_state.get(canonical) or {})
            token = self._current_symbol_token_locked(canonical)
            tick_gen = self._symbol_first_tick_generation.get(canonical)
            tick_mono = self._last_valid_live_tick_mono.get(canonical)
            tick_ts = self._last_tick_ts.get(canonical)
            if not state:
                return {
                    "ok": False,
                    "reason": "recovery_not_attempted",
                    "symbol": canonical,
                }
            ok = bool(
                canonical == state.get("expected_symbol")
                and token == state.get("expected_token")
                and tick_gen == state.get("expected_subscription_generation")
                and tick_ts is not None
                and tick_mono is not None
                and tick_mono > float(state.get("attempt_started_mono") or 0.0)
            )
            if ok:
                self._symbol_recovery_attempt_state.pop(canonical, None)
        return {
            "ok": ok,
            "reason": "recovered" if ok else "waiting_for_current_generation_tick",
            "symbol": canonical,
            **state,
            "actual_token": token,
            "tick_generation": tick_gen,
            "tick_monotonic": tick_mono,
            "tick_timestamp": tick_ts,
        }

    def _begin_subscription_generation_locked(
        self, symbol: str, token: int, *, reason: str
    ) -> int:
        """Advance symbol lifecycle generation and invalidate old live state."""
        canonical = self._canonical_symbol(symbol)
        token_int = int(token)
        self._subscription_generation += 1
        generation = self._subscription_generation
        self._symbol_subscription_generation[canonical] = generation
        self._symbol_token_generation[canonical] = (token_int, generation)
        self._symbol_first_tick_generation.pop(canonical, None)
        self._last_valid_live_tick_mono.pop(canonical, None)
        self._live_ws_receipts_60s.pop(canonical, None)
        self._last_tick_ts.pop(canonical, None)
        self._last_tick_snapshot.pop(canonical, None)
        self._last_cumulative_volume_by_symbol.pop(canonical, None)
        self._logger.info(
            "MDM_SUBSCRIPTION_GENERATION_ADVANCED symbol=%s token=%s generation=%s reason=%s",
            canonical,
            token_int,
            generation,
            reason,
            extra={
                "event": "MDM_SUBSCRIPTION_GENERATION_ADVANCED",
                "symbol": canonical,
                "token": token_int,
                "subscription_generation": generation,
                "reason": reason,
            },
        )
        return generation

    def _ensure_symbol_subscription_generation_locked(
        self,
        symbol: str,
        token: int,
        *,
        previous_token: int | None = None,
        was_active: bool = True,
        reason: str,
    ) -> int | None:
        """Ensure *symbol* has a verified token-bound generation under self._lock."""
        canonical = self._canonical_symbol(symbol)
        token_int = int(token)
        if self._current_symbol_token_locked(canonical) != token_int:
            return None
        sub_gen = self._symbol_subscription_generation.get(canonical)
        token_gen = self._symbol_token_generation.get(canonical)
        if (
            (not was_active)
            or previous_token not in (None, token_int)
            or sub_gen is None
            or token_gen != (token_int, sub_gen)
        ):
            gen_reason = (
                "token_changed"
                if previous_token not in (None, token_int)
                else (
                    "generation_token_mismatch"
                    if sub_gen is not None and token_gen != (token_int, sub_gen)
                    else reason
                )
            )
            return self._begin_subscription_generation_locked(
                canonical, token_int, reason=gen_reason
            )
        return int(sub_gen)

    def _current_symbol_token_locked(self, symbol: str) -> int | None:
        canonical = self._canonical_symbol(symbol)
        symbol_to_token = getattr(self, "_symbol_to_token", {}) or {}
        token_by_symbol = getattr(self, "_token_by_symbol", {}) or {}
        token = symbol_to_token.get(canonical) or token_by_symbol.get(canonical)
        try:
            return int(token) if token is not None else None
        except (TypeError, ValueError):
            return None

    def is_symbol_tracked(self, symbol: str) -> bool:
        """Return whether MDM is tracking *symbol* in its authoritative live set."""
        canonical = self._canonical_symbol(symbol)
        with self._lock:
            return canonical in self._tracked_symbols

    def current_live_token(self, symbol: str) -> int | None:
        """Return the current canonical live token under MDM lock."""
        with self._lock:
            return self._current_symbol_token_locked(symbol)

    def classify_live_tick_readiness(
        self,
        symbol: str,
        token: int | None,
        *,
        max_age_s: float,
    ) -> dict[str, Any]:
        """Classify current-generation live tick readiness for execution gates."""
        canonical = self._canonical_symbol(symbol)
        try:
            token_int = int(token) if token is not None else None
        except (TypeError, ValueError):
            token_int = None
        with self._lock:
            desired = set(getattr(self, "_desired_tokens", set()) or set())
            confirmed = set(getattr(self, "_confirmed_subscriptions", set()) or set())
            dispatched = set(getattr(self, "_dispatched_subscriptions", set()) or set())
            sub_gen = (getattr(self, "_symbol_subscription_generation", {}) or {}).get(
                canonical
            )
            tick_gen = (getattr(self, "_symbol_first_tick_generation", {}) or {}).get(
                canonical
            )
            tick_mono = (getattr(self, "_last_valid_live_tick_mono", {}) or {}).get(
                canonical
            )
            current_token = self._current_symbol_token_locked(canonical)
            tracked = canonical in (getattr(self, "_tracked_symbols", set()) or set())
        subscription_requested = (
            token_int in desired if token_int is not None else False
        )
        dispatch_attempted = token_int in dispatched if token_int is not None else False
        # Kite does not provide an independent per-token subscription ACK here;
        # confirmation means the requested token has at least been dispatched or
        # has produced a valid current-generation tick in this process.
        subscription_confirmed = (
            token_int in confirmed or token_int in dispatched
            if token_int is not None
            else False
        )
        token_matches = bool(token_int is not None and token_int == current_token)
        current_generation_tick_received = bool(
            tick_gen is not None and sub_gen is not None and tick_gen == sub_gen
        )
        age_s = (
            None if tick_mono is None else max(time.monotonic() - float(tick_mono), 0.0)
        )
        if token_int is None:
            reason = "subscription_missing"
        elif not token_matches:
            reason = "subscription_token_mismatch"
        elif not subscription_requested:
            reason = "symbol_not_expected_live"
        elif not dispatch_attempted and not subscription_confirmed:
            reason = (
                "subscription_pending"
                if token_int in desired
                else "subscription_missing"
            )
        elif not subscription_confirmed:
            reason = "subscription_not_confirmed"
        elif tick_gen is not None and not current_generation_tick_received:
            reason = "subscription_generation_mismatch"
        elif not current_generation_tick_received:
            reason = "current_generation_tick_pending"
        elif tick_mono is None:
            reason = "never_received_tick"
        elif age_s is None:
            reason = "tick_timestamp_missing"
        elif age_s > max_age_s:
            reason = "tick_stale"
        else:
            reason = "ready"
        fresh = bool(age_s is not None and age_s <= max_age_s)
        return {
            "symbol": canonical,
            "token": token_int,
            "tracked": bool(tracked),
            "subscription_requested": bool(subscription_requested),
            "subscription_confirmed": bool(subscription_confirmed),
            "token_matches": token_matches,
            "expected_generation": sub_gen,
            "tick_generation": tick_gen,
            "current_generation_tick_received": current_generation_tick_received,
            "tick_age_s": age_s,
            "fresh": fresh,
            "ready": reason == "ready",
            "reason": reason,
        }

    async def _rest_refresh(self, symbol: str) -> None:
        """Args: symbol; Returns: none; Raises: none."""
        resolved = self._resolve_instrument(symbol)
        canonical = resolved.canonical_symbol
        broker_symbol = resolved.broker_symbol
        broker = (
            self._broker
            or getattr(self, "_kite", None)
            or getattr(self, "_client", None)
        )
        if broker is None:
            self._logger.debug(
                "MDM_REST_REFRESH_SKIPPED symbol=%s reason=no_broker", canonical
            )
            return None
        try:
            quote_payload: Any = None
            if canonical.endswith(("CE", "PE")):
                quote_payload = self._broker_quote(broker, broker_symbol)
            elif hasattr(broker, "ltp"):
                quote_payload = broker.ltp([broker_symbol])
            elif hasattr(broker, "get_ltp"):
                quote_payload = {
                    broker_symbol: {"last_price": broker.get_ltp(broker_symbol)}
                }
            elif hasattr(broker, "get_quote"):
                quote_payload = {broker_symbol: broker.get_quote(broker_symbol)}
            else:
                self._logger.debug(
                    "MDM_REST_REFRESH_SKIPPED symbol=%s reason=no_ltp_method",
                    canonical,
                )
                return None

            quote = quote_payload
            if isinstance(quote_payload, Mapping):
                quote = (
                    quote_payload.get(broker_symbol)
                    or quote_payload.get(canonical)
                    or quote_payload.get(f"NSE:{canonical.split(':')[-1]}")
                )
            if not isinstance(quote, Mapping):
                self._logger.info(
                    "MDM_REST_QUOTE_FALLBACK_SKIPPED symbol=%s reason=invalid_quote_payload",
                    canonical,
                )
                return None
            ltp = _coerce_positive_float(quote.get("ltp") or quote.get("last_price"))
            if ltp is None:
                self._logger.info(
                    "MDM_REST_QUOTE_FALLBACK_SKIPPED symbol=%s reason=invalid_ltp",
                    canonical,
                )
                return None
            source = "rest_quote" if canonical.endswith(("CE", "PE")) else "rest_ltp"
            tick = {
                **dict(quote),
                "symbol": canonical,
                "ltp": float(ltp),
                "last_price": float(ltp),
            }
            prepared = self._prepare_rest_tick(tick, source=source)
            with self._lock:
                previous = self._latest_ticks.get(canonical)
            normalized = self._normalize_tick(canonical, prepared, previous)
            if normalized is None:
                self._logger.info(
                    "MDM_REST_QUOTE_FALLBACK_SKIPPED symbol=%s reason=normalization_failed",
                    canonical,
                )
                return None
            self._emit_tick(canonical, normalized, source="rest")
            if canonical.endswith(("CE", "PE")):
                self._logger.info(
                    "MDM_REST_QUOTE_FALLBACK_USED symbol=%s bid=%s ask=%s",
                    canonical,
                    normalized.get("bid"),
                    normalized.get("ask"),
                )
            else:
                self._logger.info(
                    "MDM_REST_FALLBACK_USED symbol=%s ltp=%s",
                    canonical,
                    float(ltp),
                )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "MDM_REST_REFRESH_FAILED symbol=%s error=%s", canonical, exc
            )
        finally:
            with suppress(KeyError):
                self._rest_refresh_inflight.remove(canonical)
        return None

    def _schedule_rest_refresh(self, symbol: str) -> None:
        """Args: symbol; Returns: none; Raises: none."""

        canonical = self._canonical_symbol(symbol)
        if canonical in self._rest_refresh_inflight:
            return
        self._rest_refresh_inflight.add(canonical)
        try:
            asyncio.get_running_loop()
            safe_task(self._rest_refresh(canonical))
        except RuntimeError:
            thread = threading.Thread(
                target=lambda: asyncio.run(self._rest_refresh(canonical)),
                name=f"mdm-rest-refresh-{canonical}",
                daemon=True,
            )
            thread.start()

    def _should_refresh_symbol(self, symbol: str, interval_sec: float = 5.0) -> bool:
        """Rate-limit REST refresh attempts per symbol."""
        canonical = self._canonical_symbol(symbol)
        now = time.monotonic()
        with self._lock:
            last = self._last_rest_refresh_attempt.get(canonical, 0.0)
            if now - last < max(interval_sec, 0.0):
                return False
            self._last_rest_refresh_attempt[canonical] = now
        return True

    async def wait_for_live_tick(
        self, token: int, timeout: float = 5
    ) -> dict[str, Any]:
        """Args: token, timeout; Returns: fresh tick; Raises: RuntimeError."""
        start = time.time()
        while time.time() - start < timeout:
            tick = self.get_latest_tick(token)
            if tick:
                return tick
            await asyncio.sleep(0.1)
        raise RuntimeError("Live tick unavailable")

    def suspend_context_symbol(
        self, symbol: str, *, reason: str, ttl_s: float = 300.0
    ) -> None:
        canonical = self._canonical_symbol(symbol)
        ttl = max(1.0, float(ttl_s or 300.0))
        self._suspended_context_symbols.add(canonical)
        self._suspended_context_symbol_until[canonical] = time.monotonic() + ttl
        self._logger.warning(
            "CONTEXT_SYMBOL_SUSPENDED symbol=%s reason=%s ttl_s=%.1f",
            canonical,
            reason,
            ttl,
            extra={
                "event": "CONTEXT_SYMBOL_SUSPENDED",
                "symbol": canonical,
                "reason": reason,
                "ttl_s": ttl,
            },
        )

    def is_context_symbol_suspended(self, symbol: str) -> bool:
        canonical = self._canonical_symbol(symbol)
        until = self._suspended_context_symbol_until.get(canonical)
        if until is None:
            return canonical in self._suspended_context_symbols
        if time.monotonic() >= until:
            self._suspended_context_symbol_until.pop(canonical, None)
            self._suspended_context_symbols.discard(canonical)
            return False
        return True

    def _extract_ltp_from_quote(self, quote: Mapping[str, Any]) -> float | None:
        for key in ("ltp", "last_price", "price", "close"):
            try:
                value = quote.get(key)
                if value is not None:
                    parsed = float(value)
                    if parsed > 0:
                        return parsed
            except (TypeError, ValueError):
                continue
        return None

    def get_cached_ltp(
        self,
        symbol: str,
        *,
        max_age_seconds: float | None = None,
        require_ws: bool = False,
    ) -> float | None:
        """Cached-only LTP accessor. Args: symbol/guards. Returns: ltp. Raises: none."""
        canonical_symbol = self._canonical_symbol(symbol)
        if self._is_nifty_future_symbol_expired(canonical_symbol):
            active = self.get_active_nifty_future_symbol_cached()
            if active and self._canonical_symbol(active) != canonical_symbol:
                self.rotate_active_nifty_future_context(
                    canonical_symbol, active, reason="get_cached_ltp_expired_future"
                )
            self._logger.warning(
                "EXPIRED_FUTURE_SUPPRESSED symbol=%s active=%s stage=get_cached_ltp",
                canonical_symbol,
                active,
                extra={
                    "event": "EXPIRED_FUTURE_SUPPRESSED",
                    "symbol": canonical_symbol,
                    "active_symbol": active,
                    "stage": "get_cached_ltp",
                },
            )
            return None
        if self.is_context_symbol_suspended(canonical_symbol):
            with self._lock:
                tick = self._latest_ticks.get(canonical_symbol)
        else:
            tick = self.get_latest_tick(canonical_symbol)
        if not isinstance(tick, Mapping):
            return None
        if max_age_seconds is not None:
            age = self.time_since_last_tick(canonical_symbol)
            if age is None or age > float(max_age_seconds):
                return None
        source = str(
            tick.get("source") or self._last_tick_source.get(canonical_symbol) or ""
        ).lower()
        if require_ws and source not in {"ws", "ws_full", "full"}:
            return None
        return self._extract_ltp_from_quote(tick)

    def get_ltp(
        self,
        symbol: str,
        *,
        allow_rest_fallback: bool | None = None,
    ) -> float | None:
        """Return latest traded price for symbol with 2-second stale guard.

        If the cached tick is older than 2 seconds, falls back to broker REST
        quote to guarantee a fresh price is always available.

        Args:
            symbol: Trading symbol identifier.

        Returns:
            float | None: Latest price or None if unavailable from all sources.
        """
        canonical_symbol = self._canonical_symbol(symbol)
        stale_seconds = self._ltp_stale_threshold_for_symbol(canonical_symbol)
        now = time.time()
        cached = self.get_cached_ltp(
            canonical_symbol,
            max_age_seconds=stale_seconds,
            require_ws=False,
        )
        if cached is not None:
            return cached

        # 1. Try tick cache with freshness check
        tick = self.get_latest_tick(canonical_symbol)
        tick_age: float | None = None
        if tick is not None:
            last_ts = self._last_tick_time.get(canonical_symbol)
            if last_ts is not None:
                tick_age = now - last_ts
            try:
                ltp = float(tick["ltp"])
                if ltp > 0:
                    if tick_age is None or tick_age <= stale_seconds:
                        return ltp
                    # Tick exists but is stale — log and fall through to broker
                    market_state = get_market_state()
                    log_interval = 900.0 if market_state != MarketState.OPEN else 60.0
                    if market_state == MarketState.OPEN:
                        log_on_change(
                            self._logger,
                            key=f"STALE_DATA:{canonical_symbol}",
                            state=("STALE", round(float(stale_seconds), 0)),
                            message="STALE_DATA symbol=%s age=%.2fs threshold=%.2fs — falling back to broker REST"
                            % (canonical_symbol, tick_age, stale_seconds),
                            reminder_seconds=log_interval,
                            level=logging.WARNING,
                            extra={
                                "event": "STALE_DATA",
                                "symbol": canonical_symbol,
                                "age_s": round(float(tick_age), 3),
                                "threshold_s": stale_seconds,
                            },
                        )
                    else:
                        log_throttled_live(
                            self._logger,
                            logging.DEBUG,
                            "OFF_MARKET_LTP_STALE",
                            f"OFF_MARKET_LTP_STALE:{canonical_symbol}:{market_state.value}",
                            log_interval,
                            "OFF_MARKET_LTP_STALE symbol=%s age=%.2fs threshold=%.2fs state=%s",
                            canonical_symbol,
                            tick_age,
                            stale_seconds,
                            market_state.value,
                            extra={
                                "event": "OFF_MARKET_LTP_STALE",
                                "symbol": canonical_symbol,
                                "age_s": round(float(tick_age), 3),
                                "threshold_s": stale_seconds,
                                "state": market_state.value,
                            },
                        )
            except (KeyError, TypeError, ValueError):
                pass

        # 2. Broker REST fallback
        policy = getattr(self, "_md_policy", MarketDataPolicy.from_env())
        ws_started = bool(
            getattr(self, "_ws_started", False)
            or getattr(self, "_websocket_started", False)
            or getattr(self, "ws_connected", False)
        )
        fallback_active = bool(
            getattr(self, "_polling_fallback_active", False)
            or getattr(self, "_rest_fallback_active", False)
            or getattr(self, "_fallback_active", False)
        )
        if policy.should_suppress_rest_quote(
            symbol=canonical_symbol,
            ws_started=ws_started,
            fallback_active=fallback_active,
            explicit_allow_rest=allow_rest_fallback,
        ):
            self._logger.debug(
                "MDM_REST_QUOTE_SUPPRESSED symbol=%s ws_started=%s fallback_active=%s allow_rest_fallback=%s",
                canonical_symbol,
                ws_started,
                fallback_active,
                allow_rest_fallback,
                extra={
                    "event": "MDM_REST_QUOTE_SUPPRESSED",
                    "symbol": canonical_symbol,
                    "ws_started": ws_started,
                    "fallback_active": fallback_active,
                    "allow_rest_fallback": allow_rest_fallback,
                },
            )
            return None

        broker = getattr(self, "_broker", None)
        if broker:
            try:
                t_before_rest = time.time()
                broker_symbol = policy.to_broker_quote_symbol(canonical_symbol)
                quote = broker.get_quote(broker_symbol)
                if isinstance(quote, dict):
                    price = quote.get("last_price") or quote.get("ltp")
                    if price:
                        p = float(price)
                        if p > 0:
                            self._logger.info(
                                "MDM_REST_FALLBACK_USED symbol=%s reason=stale_ws_tick price=%.2f",
                                canonical_symbol,
                                p,
                                extra={
                                    "event": "MDM_REST_FALLBACK_USED",
                                    "symbol": canonical_symbol,
                                    "reason": "stale_ws_tick",
                                    "price": p,
                                },
                            )
                            # Repair symbol-level cache so the next call to
                            # get_ltp does not hit the stale guard again.
                            # Skip if a live tick arrived while the REST call
                            # was in flight — that tick is already fresher.
                            try:
                                with self._lock:
                                    live_tick_arrived = (
                                        self._last_tick_time.get(canonical_symbol, 0)
                                        > t_before_rest
                                    )
                                if not live_tick_arrived:
                                    prepared = self._prepare_rest_tick(
                                        quote, source="rest"
                                    )
                                    with self._lock:
                                        prev = self._latest_ticks.get(canonical_symbol)
                                    normalized_repair = self._normalize_tick(
                                        canonical_symbol, prepared, prev
                                    )
                                    if normalized_repair is not None:
                                        self._store_tick(
                                            canonical_symbol, normalized_repair
                                        )
                                        try:
                                            self.update_authoritative_ticks(
                                                [normalized_repair]
                                            )
                                        except Exception:
                                            pass
                                    else:
                                        # A direct price may be returned to
                                        # this explicit caller, but a quote
                                        # rejected by normalization must not
                                        # overwrite canonical WS FULL state or
                                        # reset the quote's freshness clock.
                                        self._logger.warning(
                                            "MDM_REST_LTP_UNCACHED_INVALID_TICK "
                                            "symbol=%s",
                                            canonical_symbol,
                                        )
                            except Exception:  # noqa: BLE001
                                pass
                            return p
            except Exception as exc:
                self._logger.warning(
                    "broker.get_quote failed for %s: %s", canonical_symbol, exc
                )

        self._logger.warning("get_ltp: no price available for %s", canonical_symbol)
        return None

    def get_latest_price(
        self,
        symbol: str,
        *,
        allow_rest_fallback: bool | None = None,
    ) -> float | None:
        """Alias for get_ltp — preserves backward compatibility."""
        return self.get_ltp(symbol, allow_rest_fallback=allow_rest_fallback)

    def get_fresh_spot_tick(
        self,
        symbol: str = "NSE:NIFTY",
        *,
        max_age_seconds: float | None = None,
        require_ws: bool = True,
    ) -> dict[str, Any] | None:
        """Return the cached spot tick if it satisfies freshness/source guards.

        In live startup we must avoid building the option universe from a stale
        REST quote.  This helper enforces a tick age window and (optionally) a
        WebSocket-source requirement so callers can prove fresh exchange data
        before arming live trading.

        Args:
            symbol: Spot symbol to inspect (default ``NSE:NIFTY``).
            max_age_seconds: Maximum acceptable tick age in seconds.  When
                ``None`` the per-symbol stale threshold is used.
            require_ws: When ``True``, only WebSocket-sourced ticks are
                accepted; REST/polling ticks are rejected.

        Returns:
            A copy of the latest tick dict that passes all guards, or ``None``
            when no fresh proof is available.
        """

        canonical = self._canonical_symbol(symbol)
        tick = self.get_latest_tick(canonical)
        if not isinstance(tick, Mapping):
            return None

        age = self.time_since_last_tick(canonical)
        threshold = (
            float(max_age_seconds)
            if max_age_seconds is not None
            else float(self._ltp_stale_threshold_for_symbol(canonical) or 120.0)
        )
        if age is None or threshold <= 0 or age > threshold:
            return None

        source = str(
            tick.get("source") or self._last_tick_source.get(canonical) or ""
        ).lower()
        if require_ws and source not in {"ws", "ws_full", "full"}:
            return None

        price = _coerce_positive_float(
            tick.get("last_price")
            or tick.get("ltp")
            or tick.get("price")
            or tick.get("close")
        )
        if price is None or price <= 0:
            return None

        return dict(tick)

    async def wait_for_fresh_spot_tick(
        self,
        symbol: str = "NSE:NIFTY",
        *,
        timeout: float = 15.0,
        max_age_seconds: float | None = None,
        require_ws: bool = True,
        poll_interval: float = 0.25,
    ) -> dict[str, Any] | None:
        """Block until ``symbol`` has a fresh spot tick or ``timeout`` elapses.

        Args:
            symbol: Spot symbol to wait on.
            timeout: Maximum wait in seconds.
            max_age_seconds: Override per-symbol stale threshold.
            require_ws: Require a WebSocket-sourced tick when ``True``.
            poll_interval: Seconds between checks while waiting.

        Returns:
            The fresh tick dict, or ``None`` if no fresh tick arrived in time.
        """

        deadline = time.monotonic() + max(0.0, float(timeout))
        interval = max(0.05, float(poll_interval))
        while True:
            tick = self.get_fresh_spot_tick(
                symbol,
                max_age_seconds=max_age_seconds,
                require_ws=require_ws,
            )
            if tick is not None:
                return tick
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(interval)

    def _resolve_underlying_price(self, symbol: str) -> float | None:
        canonical_symbol = self._canonical_symbol(symbol)
        tick_price = self.get_latest_price(canonical_symbol)
        if tick_price is not None:
            return tick_price
        broker = getattr(self, "_broker", None)
        if broker is None or not hasattr(broker, "get_quote"):
            return None
        try:
            quote = broker.get_quote(canonical_symbol)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(quote, Mapping):
            price_value = _coerce_float(
                quote.get("ltp")
                or quote.get("last_price")
                or quote.get("close")
                or quote.get("price")
            )
            if price_value is not None:
                return price_value
        return None

    def _fetch_option_quotes(self, tokens: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not tokens:
            return {}
        broker = getattr(self, "_broker", None)
        results: dict[int, dict[str, Any]] = {}
        if broker is None:
            return results
        if hasattr(broker, "get_quote_bulk"):
            try:
                payload = broker.get_quote_bulk(list(tokens))
            except Exception:  # noqa: BLE001
                payload = {}
            if isinstance(payload, Mapping):
                for key, value in payload.items():
                    token: int | None = None
                    if isinstance(key, (int, float)):
                        token = int(key)
                    elif isinstance(key, str):
                        key_candidate = key.strip()
                        if key_candidate:
                            try:
                                token = int(float(key_candidate))
                            except (TypeError, ValueError):
                                token = None
                    if token is None and isinstance(value, Mapping):
                        token = _coerce_int(value.get("instrument_token"))
                    if token is None or token <= 0:
                        continue
                    if isinstance(value, Mapping):
                        results[token] = dict(value)
        missing = [token for token in tokens if token not in results]
        if missing and hasattr(broker, "get_quote_by_token"):
            for token in missing:
                try:
                    quote = broker.get_quote_by_token(int(token))
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(quote, Mapping):
                    results[int(token)] = dict(quote)
        return results

    def get_tick_history(self, symbol: str) -> list[dict[str, Any]]:
        with self._lock:
            history = self._raw_tick_history.get(symbol)
            if history is None:
                return []
            return [dict(item) for item in history]

    def wait_for_symbol(
        self,
        symbol: str,
        *,
        timeout: float = 5.0,
        poll_interval: float = 0.05,
    ) -> bool:
        """Block until *symbol* has a cached tick or timeout.

        Parameters
        ----------
        symbol:
            Trading symbol to wait for.
        timeout:
            Maximum number of seconds to wait for a cached tick.
        poll_interval:
            Sleep interval between cache checks. Clamped to a sensible minimum
            to avoid busy looping.

        Returns
        -------
        bool
            ``True`` if the symbol already had or received a tick before the
            timeout elapsed, ``False`` otherwise.
        """

        if self.get_latest_tick(symbol) is not None:
            return True

        deadline = time.monotonic() + max(timeout, 0.0)
        interval = max(poll_interval, 0.01)

        while True:
            now = time.monotonic()
            if now >= deadline:
                break
            time.sleep(min(interval, max(deadline - now, 0.0)))
            if self.get_latest_tick(symbol) is not None:
                return True

        return False

    def pull_quote(self, symbol: str) -> dict[str, Any]:
        """Fetch a broker quote for *symbol* and update caches.

        Args:
            symbol: Trading symbol identifier used for the request.

        Returns:
            dict[str, Any]: Normalized quote when available; otherwise a
            best-effort payload containing the raw broker response.

        Raises:
            None.
        """

        def _clear_quote_direct_miss(symbol_key: str) -> None:
            self._quote_direct_miss_count.pop(symbol_key, None)
            self._quote_direct_miss_until.pop(symbol_key, None)
            self._quote_direct_miss_reason.pop(symbol_key, None)

        canonical_symbol = self._canonical_symbol(symbol)
        if self._is_nifty_future_symbol_expired(canonical_symbol):
            active = self.get_active_nifty_future_symbol_cached()
            already_suspended = self.is_context_symbol_suspended(canonical_symbol)
            if (
                active
                and self._canonical_symbol(active) != canonical_symbol
                and not already_suspended
            ):
                self.rotate_active_nifty_future_context(
                    canonical_symbol,
                    active,
                    reason="pull_quote_expired_future",
                )
            log_throttled(
                self._logger,
                f"expired_future_suppressed:{canonical_symbol}:pull_quote",
                "EXPIRED_FUTURE_SUPPRESSED symbol=%s active=%s stage=pull_quote already_suspended=%s",
                canonical_symbol,
                active,
                already_suspended,
                interval_sec=60.0,
                level=logging.WARNING,
                extra={
                    "event": "EXPIRED_FUTURE_SUPPRESSED",
                    "symbol": canonical_symbol,
                    "active_symbol": active,
                    "stage": "pull_quote",
                    "already_suspended": already_suspended,
                },
            )
            self.purge_stale_nifty_futures(active, reason="pull_quote_expired_future")
            return {}
        if self.is_context_symbol_suspended(canonical_symbol):
            with self._lock:
                cached_tick = self._latest_ticks.get(canonical_symbol)
            if isinstance(cached_tick, Mapping) and cached_tick:
                cached_quote = dict(cached_tick)
                cached_quote.setdefault("source", "cache")
                return cached_quote
            return {}
        candidates: list[str | int] = self._candidate_quote_keys(canonical_symbol)
        if not candidates:
            candidates = [canonical_symbol]
        quote: dict[str, Any] | None = None
        cooldown_until = float(
            self._quote_direct_miss_until.get(canonical_symbol, 0.0) or 0.0
        )
        now_mono = time.monotonic()
        if cooldown_until > now_mono:
            remaining = max(0.0, cooldown_until - now_mono)
            with self._lock:
                cached_tick = self._latest_ticks.get(canonical_symbol)
            if isinstance(cached_tick, Mapping) and cached_tick:
                cached_quote = dict(cached_tick)
                cached_quote.setdefault("source", "cache")
                return cached_quote
            return {
                "symbol": canonical_symbol,
                "quote_unavailable_reason": "quote_symbol_missing_cooldown",
                "cooldown_remaining_s": round(remaining, 3),
            }
        for key in candidates:
            broker_key: str | int
            if isinstance(key, int):
                broker_key = int(key)
            else:
                broker_key = key
            fetched = self._broker_quote_any(broker_key)
            if fetched:
                quote = fetched
                _clear_quote_direct_miss(canonical_symbol)
                break
        if quote is None:
            try:
                raw_quote = self._broker.get_quote(canonical_symbol)
            except Exception as exc:  # noqa: BLE001
                if self._is_quote_access_denied(exc):
                    self._mark_quote_api_status(available=False, error="access_denied")
                error_text = str(exc)
                is_recoverable_miss = "Quote data missing" in error_text
                if is_recoverable_miss:
                    miss_count = (
                        int(self._quote_direct_miss_count.get(canonical_symbol, 0) or 0)
                        + 1
                    )
                    self._quote_direct_miss_count[canonical_symbol] = miss_count
                    self._quote_direct_miss_reason[canonical_symbol] = (
                        "quote_data_missing"
                    )
                    self._quote_direct_miss_until[canonical_symbol] = (
                        time.monotonic() + self._quote_direct_miss_cooldown_seconds
                    )
                    self._logger.warning(
                        "MDM_PULL_QUOTE_SYMBOL_MISSING symbol=%s miss_count=%s",
                        canonical_symbol,
                        miss_count,
                        extra={
                            "event": "MDM_PULL_QUOTE_SYMBOL_MISSING",
                            "symbol": symbol,
                            "canonical_symbol": canonical_symbol,
                            "candidate_keys": [str(item) for item in candidates],
                            "miss_count": miss_count,
                            "cooldown_remaining_s": self._quote_direct_miss_cooldown_seconds,
                            "reason": "quote_data_missing",
                        },
                    )
                if not is_recoverable_miss:
                    self._logger.error(
                        "Failure in pull_quote direct get_quote: %s",
                        exc,
                        extra={
                            "event": (
                                "mdm_pull_quote_direct_miss"
                                if is_recoverable_miss
                                else "mdm_pull_quote_direct_error"
                            ),
                            "symbol": canonical_symbol,
                            "error": error_text,
                        },
                        exc_info=exc,
                    )
                raw_quote = None
            else:
                _clear_quote_direct_miss(canonical_symbol)
            if isinstance(raw_quote, Mapping):
                self._mark_quote_api_status(available=True)
                quote = dict(raw_quote)
        if quote is None:
            with self._lock:
                cached_tick = self._latest_ticks.get(canonical_symbol)
            if isinstance(cached_tick, Mapping) and cached_tick:
                cached_quote = dict(cached_tick)
                cached_quote.setdefault("source", "cache")
                return cached_quote
            if canonical_symbol == "NSE:NIFTY":
                self._logger.warning(
                    "nifty_quote_pull_failed",
                    extra={
                        "event": "nifty_quote_pull_failed",
                        "symbol": canonical_symbol,
                        "reason": "no_quote_from_broker_or_cache",
                    },
                )
            miss_count = int(
                self._quote_direct_miss_count.get(canonical_symbol, 0) or 0
            )
            if miss_count > 0:
                return {
                    "symbol": canonical_symbol,
                    "quote_unavailable_reason": "quote_data_missing",
                    "quote_miss_count": miss_count,
                    "cooldown_remaining_s": self._quote_direct_miss_cooldown_seconds,
                }
            return {"symbol": canonical_symbol}
        quote = self._prepare_rest_tick(quote, source="rest")
        with self._lock:
            previous = self._latest_ticks.get(canonical_symbol)

        normalized = self._normalize_tick(canonical_symbol, quote, previous)
        if normalized is not None:
            accepted = self._store_tick(canonical_symbol, normalized)
            _clear_quote_direct_miss(canonical_symbol)
            if accepted:
                return normalized
        # A rejected or unnormalizable REST reply cannot bypass cache authority.
        return self.get_latest_tick(canonical_symbol) or {
            "symbol": canonical_symbol,
            "quote_unavailable_reason": "rest_quote_not_accepted",
        }

    def probe_quote(self, symbol: str) -> dict[str, Any]:
        """Run a deep quote diagnostic across resolver, broker, and cache.

        Args:
            symbol: Symbol or token string to inspect.

        Returns:
            dict[str, Any]: Structured diagnostic snapshot.

        Raises:
            None.
        """

        normalized_symbol = (symbol or "").strip().upper()
        self._logger.debug(
            "Entered probe_quote",
            extra={
                "event": "mdm_probe_quote_enter",
                "symbol": normalized_symbol,
            },
        )
        report: dict[str, Any] = {
            "symbol": normalized_symbol,
            "resolver": {},
            "cache": {},
            "broker_raw": {},
            "normalized": {},
            "transport": {},
            "hints": [],
        }
        if not normalized_symbol:
            self._logger.info(
                "Condition met: mdm_probe_quote_blank_symbol",
                extra={"event": "mdm_probe_quote_blank_symbol"},
            )
            report["hints"] = ["Symbol is empty; provide a valid option or token."]
            return report

        token: int | str | None = None
        exchange: str | None = None
        segment = self._margin_segment
        try:
            token = self._token_by_symbol.get(normalized_symbol)
        except Exception as token_exc:  # noqa: BLE001
            self._logger.error(
                "Failure in probe_quote token lookup: %s",
                token_exc,
                extra={"event": "mdm_probe_quote_token_error"},
                exc_info=token_exc,
            )
            token = None
        if token is None and self._resolver is not None:
            try:
                token = self._resolver.resolve(normalized_symbol)
            except Exception as resolve_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote resolver: %s",
                    resolve_exc,
                    extra={"event": "mdm_probe_quote_resolver_error"},
                    exc_info=resolve_exc,
                )
                token = None
        if self._resolver is not None:
            try:
                exchange = getattr(
                    self._resolver, "exchange_for_symbol", lambda _: None
                )(normalized_symbol)
            except Exception as exchange_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote exchange lookup: %s",
                    exchange_exc,
                    extra={"event": "mdm_probe_quote_exchange_error"},
                    exc_info=exchange_exc,
                )
                exchange = None
        report["resolver"] = {
            "ok": bool(token) or bool(exchange),
            "token": token,
            "exchange": exchange,
            "segment": segment,
        }

        candidate_keys = self._candidate_quote_keys(normalized_symbol)

        latest: Mapping[str, Any] | None = None
        try:
            latest = self.get_latest_tick(normalized_symbol)
        except Exception as cache_exc:  # noqa: BLE001
            self._logger.error(
                "Failure in probe_quote cache fetch: %s",
                cache_exc,
                extra={"event": "mdm_probe_quote_cache_error"},
                exc_info=cache_exc,
            )
            latest = None
        ltp = latest.get("ltp") if isinstance(latest, Mapping) else None
        bid = latest.get("bid") if isinstance(latest, Mapping) else None
        ask = latest.get("ask") if isinstance(latest, Mapping) else None
        ts_value = latest.get("timestamp") if isinstance(latest, Mapping) else None
        age_seconds: float | None = None
        if isinstance(ts_value, (int, float)) and ts_value > 0:
            try:
                age_seconds = max(
                    0.0, datetime.now(timezone.utc).timestamp() - float(ts_value)
                )
            except Exception as age_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote cache age: %s",
                    age_exc,
                    extra={"event": "mdm_probe_quote_age_error"},
                    exc_info=age_exc,
                )
                age_seconds = None
        try:
            source = self._last_tick_source.get(normalized_symbol)
        except Exception as source_exc:  # noqa: BLE001
            self._logger.error(
                "Failure in probe_quote cache source: %s",
                source_exc,
                extra={"event": "mdm_probe_quote_source_error"},
                exc_info=source_exc,
            )
            source = None
        report["cache"] = {
            "has_tick": latest is not None,
            "ltp": ltp,
            "bid": bid,
            "ask": ask,
            "ts": ts_value,
            "age_s": age_seconds,
            "source": source,
        }

        raw_dict: dict[str, Any] | None = None
        broker_ok = False
        try:
            broker = getattr(self, "_broker", None)
            if broker is not None:
                candidate_keys = self._candidate_quote_keys(normalized_symbol)
                lookup: list[str | int] = []
                numeric_token: int | None = None
                if token is not None:
                    try:
                        numeric_token = int(token)
                    except (TypeError, ValueError):
                        self._logger.info(
                            "Condition met: mdm_probe_quote_invalid_token",
                            extra={
                                "event": "mdm_probe_quote_invalid_token",
                                "symbol": normalized_symbol,
                                "token": token,
                            },
                        )
                    else:
                        lookup.append(numeric_token)
                lookup.extend(candidate_keys)
                if lookup:
                    lookup = list(dict.fromkeys(lookup))
                else:
                    lookup = [normalized_symbol]
                quote_any_fn = getattr(broker, "quote_any", None)
                if callable(quote_any_fn) and lookup:
                    try:
                        self._logger.info(
                            "Condition met: mdm_probe_quote_quote_any",
                            extra={
                                "event": "mdm_probe_quote_quote_any",
                                "count": len(lookup),
                            },
                        )
                        raw_any = quote_any_fn(lookup)  # type: ignore[arg-type]
                    except Exception as quote_any_exc:  # noqa: BLE001
                        self._logger.error(
                            "Failure in probe_quote quote_any: %s",
                            quote_any_exc,
                            extra={"event": "mdm_probe_quote_quote_any_error"},
                            exc_info=quote_any_exc,
                        )
                    else:
                        if isinstance(raw_any, Mapping) and raw_any:
                            raw_dict = dict(raw_any)
                            broker_ok = True
                if not broker_ok:
                    for key in lookup:
                        broker_key: str | int
                        if isinstance(key, int):
                            broker_key = int(key)
                        else:
                            broker_key = key
                        candidate = self._broker_quote_any(broker_key)
                        if candidate:
                            raw_dict = dict(candidate)
                            broker_ok = True
                            break
            else:
                self._logger.info(
                    "Condition met: mdm_probe_quote_no_broker",
                    extra={"event": "mdm_probe_quote_no_broker"},
                )
        except Exception as broker_exc:  # noqa: BLE001
            self._logger.error(
                "Failure in probe_quote broker fetch: %s",
                broker_exc,
                extra={"event": "mdm_probe_quote_broker_error"},
                exc_info=broker_exc,
            )
            broker_ok = False
        raw_keys: list[str] = []
        if raw_dict is not None:
            try:
                raw_keys = [str(key) for key in list(raw_dict.keys())[:10]]
            except Exception as key_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote raw key inspection: %s",
                    key_exc,
                    extra={"event": "mdm_probe_quote_rawkey_error"},
                    exc_info=key_exc,
                )
                raw_keys = []
        sample = None
        if raw_dict is not None and raw_keys:
            try:
                sample = {key: raw_dict[key] for key in raw_keys if key in raw_dict}
            except Exception as sample_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote sample build: %s",
                    sample_exc,
                    extra={"event": "mdm_probe_quote_sample_error"},
                    exc_info=sample_exc,
                )
                sample = None
        report["broker_raw"] = {
            "ok": broker_ok,
            "keys": raw_keys,
            "sample": sample,
        }

        normalized: Mapping[str, Any] | None = None
        norm_ok = False
        normalization_source: dict[str, Any] | None = None
        if broker_ok and raw_dict is not None:
            payload_candidates: list[str] = []
            if normalized_symbol:
                payload_candidates.append(normalized_symbol)
            for key in candidate_keys:
                if isinstance(key, str) and key not in payload_candidates:
                    payload_candidates.append(key)
            if token is not None:
                token_alias = str(token)
                if token_alias not in payload_candidates:
                    payload_candidates.append(token_alias)
                try:
                    canonical_token = str(int(token))
                except (TypeError, ValueError):
                    canonical_token = None
                else:
                    if (
                        canonical_token is not None
                        and canonical_token not in payload_candidates
                    ):
                        payload_candidates.append(canonical_token)
            for alias in payload_candidates:
                candidate_payload = raw_dict.get(alias)
                if isinstance(candidate_payload, Mapping):
                    normalization_source = dict(candidate_payload)
                    break
            if normalization_source is None:
                for value in raw_dict.values():
                    if isinstance(value, Mapping):
                        normalization_source = dict(value)
                        break
            if normalization_source is None:
                normalization_source = dict(raw_dict)
            previous_tick: Mapping[str, Any] | None
            with self._lock:
                previous_tick = self._latest_ticks.get(normalized_symbol)
            try:
                normalized = self._normalize_tick(
                    normalized_symbol,
                    normalization_source,
                    previous_tick,
                )
            except Exception as norm_exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in probe_quote normalization: %s",
                    norm_exc,
                    extra={"event": "mdm_probe_quote_normalize_error"},
                    exc_info=norm_exc,
                )
                normalized = None
            if isinstance(normalized, Mapping):
                try:
                    norm_ok = float(normalized.get("ltp", 0.0) or 0.0) > 0.0
                except Exception as norm_check_exc:  # noqa: BLE001
                    self._logger.error(
                        "Failure in probe_quote normalization check: %s",
                        norm_check_exc,
                        extra={"event": "mdm_probe_quote_normcheck_error"},
                        exc_info=norm_check_exc,
                    )
                    norm_ok = False
        report["normalized"] = {
            "ok": norm_ok,
            "ltp": normalized.get("ltp") if isinstance(normalized, Mapping) else None,
            "bid": normalized.get("bid") if isinstance(normalized, Mapping) else None,
            "ask": normalized.get("ask") if isinstance(normalized, Mapping) else None,
            "ts": (
                normalized.get("timestamp") if isinstance(normalized, Mapping) else None
            ),
            # additional diagnostics
            "has_depth": bool(
                (isinstance(normalized, Mapping) and normalized.get("depth"))
                or (isinstance(latest, Mapping) and latest.get("depth"))
            ),
            "source": (
                normalized.get("_source") if isinstance(normalized, Mapping) else None
            ),
        }

        # earlier report["cache"] is already built — ensure it includes these:
        report["cache"].update(
            {
                "has_tick": latest is not None,
                "ltp": ltp,
                "bid": bid,
                "ask": ask,
                "best_bid": bid,
                "best_ask": ask,
                "bid_qty": bid_qty,
                "ask_qty": ask_qty,
                "buy_qty": bid_qty,
                "sell_qty": ask_qty,
                "mid": mid,
                "spread": spread,
                "last_price": ltp,
                "instrument_token": token,
                "ts": ts_value,
                "age_s": age_seconds,
                "source": source,
            }
        )
        ws_enabled = self._ws is not None
        ws_connected = bool(self._ws_connected)
        poll_enabled = bool(self._rest_poll_enabled)
        report["transport"] = {
            "ws_enabled": ws_enabled,
            "ws_connected": ws_connected,
            "poll_enabled": poll_enabled,
            "poll_interval": float(self._rest_poll_interval),
            "poll_max": int(self._rest_poll_max_symbols),
        }

        hints: list[str] = []
        if not report["resolver"]["ok"]:
            hints.append("Resolver missing token/exchange; verify symbol mapping.")
        if not broker_ok:
            hints.append("Broker get_quote returned empty; validate symbol and auth.")
        if broker_ok and not norm_ok:
            hints.append("Normalization failed; extend _normalize_tick for payload.")
        if not report["cache"]["has_tick"]:
            hints.append("Cache empty; ensure polling or websocket subscriptions.")
        if not ws_enabled and not poll_enabled:
            hints.append("No transport enabled; enable websocket or REST polling.")
        report["hints"] = hints

        self._logger.info(
            "Condition met: mdm_probe_quote_complete",
            extra={
                "event": "mdm_probe_quote_complete",
                "symbol": normalized_symbol,
                "hints": len(hints),
            },
        )
        return report

    def stats(self) -> dict[str, Any]:
        """Return health metrics for observability."""

        return self.mdm_status()

    def mdm_status(self) -> dict[str, Any]:
        """Return an enriched status snapshot for health and telemetry."""

        with self._lock:
            now = time.time()
            subscriptions = {
                symbol: len(callbacks)
                for symbol, callbacks in self._subscribers.items()
            }
            last_tick_age = {
                symbol: (now - ts if ts is not None else None)
                for symbol, ts in self._last_tick_wallclock.items()
            }
            last_source = dict(self._last_tick_source)

        heartbeat_age = self.heartbeat_age()

        margin_snapshot = self.get_margin_snapshot()
        margin_status: dict[str, Any] = {
            "segment": self._margin_segment,
            "available": None,
            "used": None,
            "net": None,
            "age": None,
        }
        if margin_snapshot is not None:
            margin_status["available"] = margin_snapshot.get("available")
            margin_status["used"] = margin_snapshot.get("used")
            margin_status["net"] = margin_snapshot.get("net")
            fetched_at = margin_snapshot.get("fetched_at")
            if isinstance(fetched_at, (int, float)):
                margin_status["age"] = max(now - float(fetched_at), 0.0)

        return {
            "subscriptions": subscriptions,
            "symbols": len(subscriptions),
            "last_tick_age": last_tick_age,
            "last_tick_source": last_source,
            "ws_connected": self._ws_connected,
            "heartbeat_age": heartbeat_age,
            "fallback_enabled": self._fallback_enabled,
            "tick_stale_threshold_ms": self._tick_stale_threshold_ms,
            "margin": margin_status,
        }

    def refresh_margin_snapshot(self, *, force: bool = False) -> dict[str, Any] | None:
        """Fetch and cache the latest broker margin snapshot.

        Args:
            force: Force a broker fetch regardless of cache staleness.

        Returns:
            dict[str, Any] | None: Copy of the cached margin snapshot.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered refresh_margin_snapshot",
            extra={
                "event": "mdm_margin_refresh_enter",
                "force": force,
                "segment": self._margin_segment,
            },
        )

        now = time.time()
        with self._margin_lock:
            snapshot = self._margin_snapshot
            if (
                not force
                and snapshot is not None
                and now - self._last_margin_refresh < self._margin_cache_ttl
            ):
                self._logger.debug(
                    "Condition met: mdm_margin_cache_hit",
                    extra={"event": "mdm_margin_cache_hit"},
                )
                return dict(snapshot)

        try:
            payload = self._broker_margin_payload()
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in refresh_margin_snapshot fetch: %s",
                exc,
                extra={
                    "event": "mdm_margin_refresh_error",
                    "segment": self._margin_segment,
                },
                exc_info=exc,
            )
            with self._margin_lock:
                if self._margin_snapshot is not None:
                    return dict(self._margin_snapshot)
            return None

        normalized = self._normalize_margin_payload(payload)
        if normalized is None:
            self._logger.error(
                "Condition met: mdm_margin_refresh_no_data",
                extra={"event": "mdm_margin_refresh_no_data"},
            )
            with self._margin_lock:
                if self._margin_snapshot is not None:
                    return dict(self._margin_snapshot)
            return None

        primary = normalized["primary"]
        entries = normalized["entries"]

        snapshot_payload: dict[str, Any] = {
            "segment": primary.get("segment", self._margin_segment),
            "available": primary.get("available"),
            "used": primary.get("used"),
            "net": primary.get("net"),
            "entries": entries,
            "raw": payload,
            "fetched_at": now,
            "source": "broker",
        }

        with self._margin_lock:
            self._margin_snapshot = snapshot_payload
            self._last_margin_refresh = now

        available_value = snapshot_payload.get("available")
        try:
            available_repr = (
                round(float(available_value), 2)
                if isinstance(available_value, (int, float))
                else None
            )
        except Exception:  # pragma: no cover - defensive rounding
            available_repr = None

        self._logger.debug(
            "Condition met: mdm_margin_refresh",
            extra={
                "event": "mdm_margin_refresh",
                "segment": snapshot_payload.get("segment"),
                "available": available_repr,
                "entries": len(entries),
            },
        )

        return dict(snapshot_payload)

    def get_margin_snapshot(self) -> dict[str, Any] | None:
        """Return the cached broker margin snapshot.

        Args:
            None.

        Returns:
            dict[str, Any] | None: Copy of cached margin snapshot when available.

        Raises:
            None.
        """

        with self._margin_lock:
            if self._margin_snapshot is None:
                return None
            return dict(self._margin_snapshot)

    def _broker_margin_payload(self) -> Any:
        """Fetch the raw broker margin payload for the configured segment.

        Args:
            None.

        Returns:
            Any: Raw payload returned by the broker margin endpoint.

        Raises:
            None.
        """

        segment = self._margin_segment
        broker = self._broker
        fetchers = (
            "get_account_margins",
            "get_margin_summary",
            "get_margins",
            "margin",
        )
        for name in fetchers:
            fetcher = getattr(broker, name, None)
            if not callable(fetcher):
                continue
            try:
                if name in {"get_margin_summary", "get_margins"}:
                    response = fetcher(segment=segment)
                else:
                    response = fetcher()
            except TypeError:
                try:
                    response = fetcher()
                except Exception as exc:  # noqa: BLE001
                    self._logger.error(
                        "Failure in _broker_margin_payload (%s): %s",
                        name,
                        exc,
                        extra={
                            "event": "mdm_margin_fetch_error",
                            "method": name,
                            "segment": segment,
                        },
                        exc_info=exc,
                    )
                    continue
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in _broker_margin_payload (%s): %s",
                    name,
                    exc,
                    extra={
                        "event": "mdm_margin_fetch_error",
                        "method": name,
                        "segment": segment,
                    },
                    exc_info=exc,
                )
                continue
            if response is not None:
                return response
        self._logger.error(
            "Condition met: mdm_margin_fetch_unsupported",
            extra={
                "event": "mdm_margin_fetch_unsupported",
                "segment": segment,
            },
        )
        return None

    def _normalize_margin_payload(self, payload: Any) -> dict[str, Any] | None:
        """Normalize broker payload into structured margin entries.

        Args:
            payload: Raw payload returned by the broker margin endpoint.

        Returns:
            dict[str, Any] | None: Normalized margin representation.

        Raises:
            None.
        """

        entries = self._collect_margin_entries(payload)
        aggregated: dict[str, dict[str, Any]] = {}
        for segment_hint, raw_entry in entries:
            segment = segment_hint or self._margin_segment
            if not isinstance(segment, str) or not segment.strip():
                segment = self._margin_segment
            normalized_segment = segment.strip().lower()
            available = self._extract_numeric(
                raw_entry,
                ("AVAILABLE", "CASH", "FREE", "BALANCE", "OPENING", "LIVE"),
            )
            used = self._extract_numeric(
                raw_entry,
                ("USED", "UTILISED", "UTILIZED", "BLOCKED"),
            )
            net = self._extract_numeric(
                raw_entry,
                ("NET", "TOTAL", "EQUITY", "LIVE_BALANCE"),
            )
            raw_copy: Any
            if isinstance(raw_entry, Mapping):
                raw_copy = dict(raw_entry)
            else:
                raw_copy = raw_entry
            normalized_entry = {
                "segment": normalized_segment,
                "available": available,
                "used": used,
                "net": net if net is not None else available,
                "raw": raw_copy,
            }
            current = aggregated.get(normalized_segment)
            if current is None:
                aggregated[normalized_segment] = normalized_entry
                continue
            current_available = current.get("available")
            if current_available is None and available is not None:
                aggregated[normalized_segment] = normalized_entry

        if not aggregated:
            fallback_value = self._coerce_positive_float(payload)
            if fallback_value is None:
                return None
            aggregated[self._margin_segment] = {
                "segment": self._margin_segment,
                "available": fallback_value,
                "used": None,
                "net": fallback_value,
                "raw": payload,
            }

        entries_list = list(aggregated.values())
        primary = aggregated.get(self._margin_segment)
        if primary is None and entries_list:
            primary = entries_list[0]
        if primary is None:
            return None
        return {"primary": primary, "entries": entries_list}

    def _collect_margin_entries(self, payload: Any) -> list[tuple[str | None, Any]]:
        """Collect potential segment entries from raw payload.

        Args:
            payload: Raw broker payload to inspect.

        Returns:
            list[tuple[str | None, Mapping[str, Any] | Any]]: Candidate entries.

        Raises:
            None.
        """

        entries: list[tuple[str | None, Mapping[str, Any] | Any]] = []
        stack: list[Any] = [payload]
        seen: set[int] = set()
        while stack:
            current = stack.pop()
            if isinstance(current, Mapping):
                marker = id(current)
                if marker in seen:
                    continue
                seen.add(marker)
                segment_value = current.get("segment")
                segment_hint: str | None = None
                if isinstance(segment_value, str) and segment_value.strip():
                    segment_hint = segment_value.strip().lower()
                    entries.append((segment_hint, current))
                keywords = {"equity", "commodity"}
                for key, value in current.items():
                    if isinstance(key, str) and key.strip().lower() in keywords:
                        normalized_key = key.strip().lower()
                        if isinstance(value, Mapping):
                            entries.append((normalized_key, value))
                        elif isinstance(value, (int, float)):
                            entries.append(
                                (
                                    normalized_key,
                                    {"available": value, "segment": normalized_key},
                                )
                            )
                    if isinstance(value, (Mapping, list, tuple, set)):
                        stack.append(value)
                if segment_hint is None:
                    entries.append((None, current))
            elif isinstance(current, (list, tuple, set)):
                for item in current:
                    stack.append(item)
        return entries

    def _extract_numeric(self, payload: Any, keywords: tuple[str, ...]) -> float | None:
        """Extract a numeric field from nested payload using keyword hints.

        Args:
            payload: Nested payload to inspect.
            keywords: Keyword tokens considered indicative of the target value.

        Returns:
            float | None: Positive numeric value when discovered.

        Raises:
            None.
        """

        stack: list[Any] = [payload]
        seen: set[int] = set()
        while stack:
            current = stack.pop()
            if isinstance(current, Mapping):
                marker = id(current)
                if marker in seen:
                    continue
                seen.add(marker)
                for key, value in current.items():
                    if isinstance(key, str):
                        upper = key.upper()
                        if any(token in upper for token in keywords):
                            number = self._coerce_positive_float(value)
                            if number is not None:
                                return number
                    if isinstance(value, (Mapping, list, tuple, set)):
                        stack.append(value)
                    else:
                        number = self._coerce_positive_float(value)
                        if number is not None and not keywords:
                            return number
            elif isinstance(current, (list, tuple, set)):
                for item in current:
                    stack.append(item)
            else:
                number = self._coerce_positive_float(current)
                if number is not None and not keywords:
                    return number
        return None

    @staticmethod
    def _coerce_positive_float(value: Any) -> float | None:
        """Coerce *value* into a finite non-negative float when possible.

        Args:
            value: Input value to convert.

        Returns:
            float | None: Converted positive float or ``None`` when invalid.

        Raises:
            None.
        """

        if isinstance(value, (int, float)):
            number = float(value)
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
        if not math.isfinite(number):
            return None
        if number < 0:
            return None
        return number

    def update_hydration_status(
        self, symbol: str, bars: Sequence[Mapping[str, Any]]
    ) -> None:
        """Update hydration status from bars. Args: symbol, bars. Returns: None. Raises: None."""
        try:
            normalized = normalize_symbol(str(symbol or ""))
            bar_count = len(list(bars))
            if bar_count >= self._min_required_bars:
                self._hydration_status[normalized] = "READY"
            else:
                self._hydration_status[normalized] = "HYDRATING"
                now = time.monotonic()
                last_log_ts = float(self._hydration_log_ts.get(normalized, 0.0))
                should_log = (now - last_log_ts) >= 15.0
                if should_log:
                    self._hydration_log_ts[normalized] = now
                    _reqs = self._readiness_requirements
                    _core: set[str] = {
                        v
                        for k in ("spot", "futures", "atm_ce", "atm_pe")
                        if (v := _reqs.get(k))
                    }
                    is_core = normalized in _core
                    if (self.hydration_complete or self.ready) and is_core:
                        self._logger.warning(
                            "insufficient_bars_for_strategy",
                            extra={
                                "event": "insufficient_bars_for_strategy",
                                "symbol": normalized,
                                "bars": bar_count,
                                "required": self._min_required_bars,
                            },
                        )
                    else:
                        self._logger.debug(
                            "symbol_hydration_in_progress",
                            extra={
                                "event": "symbol_hydration_in_progress",
                                "symbol": normalized,
                                "bars": bar_count,
                                "required": self._min_required_bars,
                            },
                        )
            if self._hydration_status.get(normalized) == "READY":
                self._logger.info(
                    "Condition met: mdm_hydration_progress",
                    extra={
                        "event": "mdm_hydration_progress",
                        "symbol": normalized,
                        "bars": bar_count,
                        "required": self._min_required_bars,
                        "status": "READY",
                    },
                )
        except Exception as exc:
            self._logger.error(
                "Failure in update_hydration_status: %s", exc, exc_info=exc
            )

    def is_tick_ready(self, symbol: str) -> bool:
        """Return live/raw tick readiness for a symbol; OHLC bars do not count."""
        normalized = normalize_symbol(str(symbol or ""))
        with self._lock:
            return (
                len(self._raw_tick_history.get(normalized, ()))
                >= self._min_required_bars
            )

    def is_ohlc_ready(self, symbol: str, required_bars: int | None = None) -> bool:
        """Return readiness from authoritative finalized CandleEngine bars."""
        normalized = normalize_symbol(str(symbol or ""))
        needed = max(
            1,
            int(
                required_bars if required_bars is not None else self._min_required_bars
            ),
        )
        try:
            engine = self.get_candle_engine(normalized)
            return len(engine.get_completed_bars() or []) >= needed
        except Exception:
            # Partial compatibility objects used by diagnostics/tests may not
            # have a usable engine registry. They are not production owners.
            if hasattr(self, "_raw_tick_history") and hasattr(self, "_settings"):
                return False
            projection = getattr(self, "_ohlc", {}) or {}
            return len(projection.get(self._bar_symbol_key(normalized), ())) >= needed

    def is_market_data_ready(self, symbol: str) -> bool:
        """Return live-market readiness: raw ticks and canonical OHLC are both ready."""
        return self.is_tick_ready(symbol) and self.is_ohlc_ready(symbol)

    def is_symbol_ready(self, symbol: str) -> bool:
        """Deprecated external alias for raw/live tick readiness only."""
        return self.is_tick_ready(symbol)

    def is_ready(self) -> bool:
        """Args: none; Returns: bool; Raises: none."""
        with self._lock:
            active = sorted(self._active_subscribed_symbols)
            if not active:
                return False
        return all(self.is_tick_ready(symbol) for symbol in active)

    async def wait_until_ready(self, timeout: float = 30.0) -> None:
        """Args: timeout; Returns: None; Raises: None."""

        deadline = time.monotonic() + max(timeout, 0.0)
        self.ready = False
        self.degraded = False
        min_bars = self._min_required_bars
        bars: dict[str, int] = {}
        while time.monotonic() <= deadline:
            with self._lock:
                subscribed_symbols = sorted(self._active_subscribed_symbols)
                min_bars = self._min_required_bars
            # Readiness depth is completed canonical OHLC. Fresh live-tick proof
            # remains independently enforced by _readiness_state().
            bars = {
                symbol: len(self.get_ohlc_bars(symbol) or [])
                for symbol in subscribed_symbols
            }
            requirements = dict(self._readiness_requirements)
            readiness_state = self._readiness_state(bars, min_bars, requirements)
            self._last_readiness_state = dict(readiness_state)
            valid_symbols = [s for s, count in bars.items() if count >= min_bars]
            spot_symbol = str(requirements.get("spot") or "NSE:NIFTY")
            spot_age_ms = self.symbol_data_age_ms_or_none(spot_symbol)
            threshold_ms = 120000
            spot_fresh = (
                spot_age_ms is not None and 0 <= int(spot_age_ms) <= threshold_ms
            )
            if (
                readiness_state["spot_ready"]
                and spot_fresh
                and not self._spot_ready_logged
            ):
                spot_source = str(self._last_tick_source.get(spot_symbol, "unknown"))
                source = "ws" if spot_source == "ws" else "rest_ltp"
                token = self._token_by_symbol.get(spot_symbol)
                self._spot_ready_logged = True
                self._logger.info(
                    "SPOT_READY symbol=%s source=%s age_ms=%s token=%s",
                    spot_symbol,
                    source,
                    max(0, int(spot_age_ms)),
                    token,
                    extra={
                        "event": "SPOT_READY",
                        "symbol": spot_symbol,
                        "source": source,
                        "age_ms": max(0, int(spot_age_ms)),
                        "token": token,
                    },
                )
            elif not (readiness_state["spot_ready"] and spot_fresh):
                reason = "no_tick_received" if spot_age_ms is None else "stale_tick"
                log_throttled(
                    self._logger,
                    "spot_not_ready_state",
                    "SPOT_NOT_READY symbol=%s reason=%s age_ms=%s threshold_ms=%s"
                    % (spot_symbol, reason, spot_age_ms, threshold_ms),
                    interval_sec=30.0,
                    level=logging.INFO,
                    extra={
                        "event": "SPOT_NOT_READY",
                        "symbol": spot_symbol,
                        "reason": reason,
                        "age_ms": spot_age_ms,
                        "threshold_ms": threshold_ms,
                    },
                )
            if readiness_state["hard_ready"]:
                self._logger.info(
                    "DATA_PIPELINE_READY hard_ready=%s spot_ready=%s symbols_ready=%s",
                    True,
                    readiness_state["spot_ready"],
                    len(valid_symbols),
                    extra={
                        "event": "DATA_PIPELINE_READY",
                        "hard_ready": True,
                        "spot_ready": readiness_state["spot_ready"],
                        "symbols_ready": len(valid_symbols),
                    },
                )
                self.ready = True
                self.degraded = False
                self.hydration_complete = True
                self._logger.info(
                    "Condition met: mdm_ready",
                    extra={
                        "event": "mdm_ready",
                        "symbols": valid_symbols,
                        "requirements": requirements,
                        "spot_ready": readiness_state["spot_ready"],
                    },
                )
                return
            log_throttled(
                self._logger,
                "data_pipeline_not_ready",
                "DATA_PIPELINE_NOT_READY hard_ready=%s spot_ready=%s missing=%s"
                % (
                    False,
                    readiness_state["spot_ready"],
                    readiness_state.get("missing_hard") or [],
                ),
                interval_sec=30,
                level=logging.INFO,
                extra={
                    "event": "DATA_PIPELINE_NOT_READY",
                    "hard_ready": False,
                    "spot_ready": readiness_state["spot_ready"],
                    "missing": readiness_state.get("missing_hard") or [],
                },
            )
            await asyncio.sleep(0.1)

        market_state = get_market_state()
        if market_state != MarketState.OPEN:
            self._logger.info(
                "MDM_READY_BYPASS_OFF_MARKET state=%s dashboard_ready=true trading_ready=false",
                market_state.value,
                extra={
                    "event": "MDM_READY_BYPASS_OFF_MARKET",
                    "state": market_state.value,
                    "dashboard_ready": True,
                    "trading_ready": False,
                    "off_market_ready_bypass": True,
                },
            )
            self.ready = True
            self.degraded = False
            self._last_readiness_state.update(
                {
                    "off_market_ready_bypass": True,
                    "dashboard_ready": True,
                    "trading_ready": False,
                }
            )
            return

        if self.hydration_complete:
            self._logger.warning(
                "Entering DEGRADED mode due to insufficient live data "
                "(timeout=%.1fs, min_bars=%d, bars=%s, hydration_complete=%s)",
                timeout,
                min_bars,
                bars,
                self.hydration_complete,
            )
            self.ready = False
            self.degraded = True
        else:
            timed_out_state = self._readiness_state(
                bars, min_bars, self._readiness_requirements
            )
            self._last_readiness_state = dict(timed_out_state)
            self._logger.warning(
                "Readiness timeout before hydration completed "
                "(timeout=%.1fs, min_bars=%d, bars=%s, requirements=%s, "
                "hard_ready=%s, spot_ready=%s, missing_hard=%s)",
                timeout,
                min_bars,
                bars,
                self._readiness_requirements,
                timed_out_state["hard_ready"],
                timed_out_state["spot_ready"],
                timed_out_state["missing_hard"],
            )
            self.ready = False
            self.degraded = False
        return

    def _readiness_passes(
        self,
        bars: Mapping[str, int],
        min_bars: int,
        requirements: Mapping[str, Any],
    ) -> bool:
        """Evaluate strict readiness rules for startup/live gating."""
        return bool(self._readiness_state(bars, min_bars, requirements)["hard_ready"])

    def _readiness_state(
        self,
        bars: Mapping[str, int],
        min_bars: int,
        requirements: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Classify readiness into hard-trading and soft-spot states."""
        if not requirements:
            spot_fresh = False
            try:
                spot_fresh = bool(
                    self._is_symbol_fresh("NSE:NIFTY", self._tick_stale_threshold_ms)
                )
            except Exception:
                spot_fresh = False
            missing: list[str] = ["readiness_requirements_missing"]
            if not spot_fresh:
                missing.append("fresh_spot_tick_missing")
            return {
                "hard_ready": False,
                "spot_ready": bool(spot_fresh),
                "missing_hard": missing,
            }
        spot = str(requirements.get("spot") or "")
        futures = str(requirements.get("futures") or "")
        atm_ce = str(requirements.get("atm_ce") or "")
        atm_pe = str(requirements.get("atm_pe") or "")
        options = [str(s) for s in requirements.get("options") or []]

        strict_atm_ce_ready = bool(atm_ce and bars.get(atm_ce, 0) >= min_bars)
        strict_atm_pe_ready = bool(atm_pe and bars.get(atm_pe, 0) >= min_bars)
        selected_ce = (
            atm_ce
            if strict_atm_ce_ready
            else next(
                (
                    sym
                    for sym in options
                    if sym.endswith("CE") and bars.get(sym, 0) >= min_bars
                ),
                "",
            )
        )
        selected_pe = (
            atm_pe
            if strict_atm_pe_ready
            else next(
                (
                    sym
                    for sym in options
                    if sym.endswith("PE") and bars.get(sym, 0) >= min_bars
                ),
                "",
            )
        )
        ce_ready = bool(selected_ce)
        pe_ready = bool(selected_pe)

        missing_hard: list[str] = []
        if not ce_ready:
            missing_hard.append("options_ce")
        if not pe_ready:
            missing_hard.append("options_pe")
        missing_soft: list[str] = []
        if futures and bars.get(futures, 0) < min_bars:
            missing_soft.append("futures")

        spot_ready = True
        if spot:
            try:
                spot_ready = bool(
                    self._is_symbol_fresh(spot, self._tick_stale_threshold_ms)
                )
            except Exception as exc:
                self._logger.error("Failure in _readiness_state: %s", exc, exc_info=exc)
                spot_ready = False
        return {
            "hard_ready": bool(spot_ready and ce_ready and pe_ready),
            "spot_ready": spot_ready,
            "missing_hard": missing_hard,
            "missing_soft": missing_soft,
            "selected_ce": selected_ce or None,
            "selected_pe": selected_pe or None,
            "strict_atm_ce_ready": strict_atm_ce_ready,
            "strict_atm_pe_ready": strict_atm_pe_ready,
        }

    def readiness_state_snapshot(self) -> dict[str, Any]:
        """Return latest readiness classification snapshot."""
        return dict(self._last_readiness_state)

    def readiness_snapshot(self) -> dict[str, Any]:
        """Backward-compatible alias for readiness_state_snapshot."""
        return self.readiness_state_snapshot()

    def hard_ready(self) -> bool:
        """Args: none; Returns: hard readiness flag; Raises: none."""
        return bool(self._last_readiness_state.get("hard_ready"))

    def spot_ready(self) -> bool:
        """Args: none; Returns: spot readiness flag; Raises: none."""
        return bool(self._last_readiness_state.get("spot_ready"))

    def missing_hard(self) -> list[str]:
        """Args: none; Returns: missing hard dependencies; Raises: none."""
        return list(self._last_readiness_state.get("missing_hard") or [])

    def quote_api_available(self) -> bool:
        """Return broker quote API capability status."""
        return bool(self._quote_api_available)

    def quote_api_status_snapshot(self) -> dict[str, Any]:
        """Return quote API capability details."""
        return {
            "available": bool(self._quote_api_available),
            "error": self._quote_api_error,
            "last_checked_at": self._quote_api_last_checked_at,
        }

    def has_ws_tradable_quote(self, symbols: Sequence[str] | None = None) -> bool:
        """Return whether websocket/depth tradable quote proof exists."""
        with self._lock:
            candidate_symbols = (
                [self._canonical_symbol(sym) for sym in symbols]
                if symbols is not None
                else list(self._active_subscribed_symbols)
            )
            for symbol in candidate_symbols:
                tick = self._latest_ticks.get(symbol)
                if not isinstance(tick, Mapping):
                    continue
                source = str(tick.get("source") or "").strip().lower()
                if source not in {"ws", "ws_full", "full", "websocket"}:
                    continue
                qr = evaluate_quote_readiness(
                    symbol,
                    tick,
                    max_spread_pct=float(
                        os.getenv("OPTION_MAX_SPREAD_PCT", "10") or 10
                    ),
                    max_age_s=self._option_stale_seconds,
                )
                if qr.tradable_quote_ready:
                    return True
        return False

    def has_fresh_ws_ltp(
        self, symbols: Sequence[str] | None = None, max_age_seconds: float = 5.0
    ) -> bool:
        """Return whether fresh websocket LTP proof exists for active symbols."""
        now = time.time()
        max_age = max(float(max_age_seconds), 0.1)
        allowed_sources = {"ws", "ws_full", "full"}
        with self._lock:
            candidate_symbols = (
                [self._canonical_symbol(sym) for sym in symbols]
                if symbols is not None
                else list(self._active_subscribed_symbols)
            )
            if not candidate_symbols:
                candidate_symbols = list(self._latest_ticks.keys())
            for symbol in candidate_symbols:
                tick = self._latest_ticks.get(symbol)
                if not isinstance(tick, Mapping):
                    continue
                source = str(
                    tick.get("source") or self._last_tick_source.get(symbol) or ""
                ).lower()
                if (
                    source not in allowed_sources
                    or not quote_timestamp_quality_allows_hard_readiness(tick)
                ):
                    continue
                price = tick.get("ltp", tick.get("last_price", tick.get("price", 0)))
                try:
                    ltp = float(price)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(ltp) or ltp <= 0:
                    continue
                stamp = self._parse_wallclock(
                    tick.get("exchange_timestamp")
                    or tick.get("timestamp")
                    or tick.get("timestamp_ms")
                )
                if stamp is not None and 0.0 <= now - stamp <= max_age:
                    return True
        return False

    def _mark_quote_api_status(
        self, *, available: bool, error: str | None = None
    ) -> None:
        """Update quote API status. Args: available/error. Returns: None. Raises: none."""
        self._quote_api_available = bool(available)
        self._quote_api_error = str(error) if error else None
        self._quote_api_last_checked_at = time.time()

    def _is_quote_access_denied(self, exc: Exception) -> bool:
        """Detect terminal quote access-denied errors."""
        text = str(exc).lower()
        return (
            "access denied" in text
            or "quote api denied" in text
            or "http 403" in text
            or "403" in text
            or "forbidden" in text
        )

    def _is_symbol_fresh(self, symbol: str, max_age_ms: int) -> bool:
        """Return whether a symbol has a fresh enough tick age."""
        return self.symbol_data_age_ms(symbol) <= int(max(max_age_ms, 1))

    def _active_option_symbols(self) -> list[str]:
        """Return currently active option symbols used for hard feed checks."""
        requirements = dict(self._readiness_requirements)
        selected = [
            str(requirements.get("atm_ce") or ""),
            str(requirements.get("atm_pe") or ""),
        ]
        symbols = [s for s in selected if s and s.endswith(("CE", "PE"))]
        if not symbols:
            symbols = [str(s) for s in requirements.get("options") or [] if s]
        if not symbols:
            with self._lock:
                symbols = [
                    symbol
                    for symbol in self._active_subscribed_symbols
                    if symbol.endswith("CE") or symbol.endswith("PE")
                ]
        return sorted(set(symbols))

    def _is_spot_fresh(self, max_age_ms: int | None = None) -> bool:
        """Return whether spot is fresh enough for advisory reference."""
        threshold = int(max_age_ms or self._tick_stale_threshold_ms)
        spot_symbol = str(self._readiness_requirements.get("spot") or "NSE:NIFTY")
        return self._is_symbol_fresh(spot_symbol, threshold)

    def _is_futures_fresh(self, max_age_ms: int | None = None) -> bool:
        """Return whether futures feed is fresh enough for trading safety."""
        threshold = int(max_age_ms or self._tick_stale_threshold_ms)
        futures_symbol = str(self._readiness_requirements.get("futures") or "")
        if not futures_symbol:
            return False
        return self._is_symbol_fresh(futures_symbol, threshold)

    def _are_active_options_fresh(self, max_age_ms: int | None = None) -> bool:
        """Return whether active options feed is fresh enough for trading safety."""
        threshold = int(max_age_ms or self._tick_stale_threshold_ms)
        option_symbols = self._active_option_symbols()
        if not option_symbols:
            return False
        return all(
            self._is_symbol_fresh(symbol, threshold) for symbol in option_symbols
        )

    def trading_feed_health(self, max_age_ms: int | None = None) -> dict[str, Any]:
        """Return trading-critical feed health where spot is advisory only."""
        threshold = int(max_age_ms or self._tick_stale_threshold_ms)
        requirements = dict(self._readiness_requirements)
        spot_symbol = str(requirements.get("spot") or "NSE:NIFTY")
        futures_symbol = str(requirements.get("futures") or "")
        option_symbols = self._active_option_symbols()
        futures_fresh = self._is_futures_fresh(threshold)
        options_fresh = self._are_active_options_fresh(threshold)
        spot_fresh = self._is_spot_fresh(threshold)
        required_symbols = sorted(self._required_live_symbols())
        stale_required_symbols: list[str] = []
        required_symbol_readiness: dict[str, dict[str, Any]] = {}
        for symbol in required_symbols:
            token = self.current_live_token(symbol)
            readiness = self.classify_live_tick_readiness(
                symbol, token, max_age_s=max(float(threshold) / 1000.0, 0.001)
            )
            required_symbol_readiness[symbol] = readiness
            if not bool(readiness.get("ready")):
                stale_required_symbols.append(symbol)
        recovery_active = bool(stale_required_symbols)
        option_ages = [self.symbol_data_age_ms(symbol) for symbol in option_symbols]
        return {
            "trading_feed_healthy": futures_fresh
            and options_fresh
            and not recovery_active,
            "futures_fresh": futures_fresh,
            "options_fresh": options_fresh,
            "spot_fresh": spot_fresh,
            "spot_symbol": spot_symbol,
            "spot_age_ms": self.symbol_data_age_ms(spot_symbol),
            "futures_symbol": futures_symbol,
            "futures_age_ms": (
                self.symbol_data_age_ms(futures_symbol)
                if futures_symbol
                else 1_000_000_000
            ),
            "option_symbols": option_symbols,
            "options_age_ms": max(option_ages, default=1_000_000_000),
            "threshold_ms": threshold,
            "required_symbols": required_symbols,
            "stale_required_symbols": stale_required_symbols,
            "required_symbol_recovery_active": recovery_active,
            "required_symbol_readiness": required_symbol_readiness,
        }

    def ensure_spot_reference_fresh(
        self,
        *,
        symbol: str = "NSE:NIFTY",
        stale_after_ms: int | None = None,
        min_refresh_interval_s: float = 3.0,
    ) -> bool:
        """Soft-check spot and trigger REST refresh without global fallback."""
        canonical_symbol = self._canonical_symbol(symbol)
        threshold = int(stale_after_ms or self._tick_stale_threshold_ms)
        age_ms = self.symbol_data_age_ms(canonical_symbol)
        if age_ms <= threshold:
            return True
        self._logger.warning(
            "spot_quote_stale_soft_warning symbol=%s age_ms=%s threshold_ms=%s",
            canonical_symbol,
            age_ms,
            threshold,
        )
        now_mono = time.monotonic()
        if now_mono - self._spot_refresh_last_attempt_mono < max(
            min_refresh_interval_s, 0.0
        ):
            return False
        self._spot_refresh_last_attempt_mono = now_mono
        self._logger.info("spot_rest_refresh_attempt symbol=%s", canonical_symbol)
        self.request_fallback_refresh(canonical_symbol, reason="spot_reference_stale")
        return False

    def get_hydration_status(self, symbol: str) -> str:
        """Return hydration status. Args: symbol. Returns: status string. Raises: None."""
        normalized = normalize_symbol(str(symbol or ""))
        return self._hydration_status.get(normalized, "HYDRATING")

    @property
    def ws_connected(self) -> bool:
        """Expose WebSocket connectivity for compatibility."""

        return self._ws_connected

    def transport_status(self) -> dict[str, Any]:
        """Return websocket and REST polling state snapshot for diagnostics.

        Args:
            None.

        Returns:
            dict[str, Any]: Snapshot including websocket connectivity and
            polling configuration.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered MarketDataManager.transport_status",
            extra={"event": "mdm_transport_status_enter"},
        )
        status: dict[str, Any] = {
            "ws_connected": False,
            "poll_enabled": False,
            "poll_interval": 0.0,
            "poll_max": 0,
        }
        try:
            ws_connected = bool(self._ws_connected)
            if self._ws is not None:
                try:
                    ws_connected = bool(self._ws.is_connected())
                except Exception as exc:  # noqa: BLE001 - defensive guard
                    self._logger.debug(
                        "Failure in MarketDataManager.transport_status ws probe: %s",
                        exc,
                        extra={"event": "mdm_transport_status_ws_probe_error"},
                    )
            poll_enabled = bool(self._rest_poll_enabled)
            poll_interval = float(self._rest_poll_interval or 0.0)
            poll_max = int(self._rest_poll_max_symbols or 0)
            status.update(
                {
                    "ws_connected": ws_connected,
                    "poll_enabled": poll_enabled,
                    "poll_interval": poll_interval,
                    "poll_max": poll_max,
                }
            )
            self._logger.info(
                "Condition met: mdm_transport_status_ready",
                extra={
                    "event": "mdm_transport_status_ready",
                    "ws_connected": ws_connected,
                    "poll_enabled": poll_enabled,
                    "poll_interval": poll_interval,
                    "poll_max": poll_max,
                },
            )
            return status
        except Exception as exc:  # noqa: BLE001 - defensive safeguard
            self._logger.error(
                "Failure in MarketDataManager.transport_status: %s",
                exc,
                extra={"event": "mdm_transport_status_error"},
                exc_info=exc,
            )
            return status

    def resolve_symbol_token(self, symbol: str) -> int | None:
        """Best-effort token resolver combining resolver and cache fallbacks.

        Args:
            symbol: Trading symbol to resolve into an instrument token.

        Returns:
            int | None: Resolved instrument token when available, otherwise
            ``None``.

        Raises:
            None.
        """

        normalized = (symbol or "").strip()
        self._logger.debug(
            "Entered MarketDataManager.resolve_symbol_token",
            extra={
                "event": "mdm_resolve_symbol_token_enter",
                "symbol": normalized or symbol,
            },
        )
        if not normalized:
            self._logger.info(
                "Condition met: mdm_resolve_symbol_token_empty",
                extra={"event": "mdm_resolve_symbol_token_empty"},
            )
            return None
        token_source = "none"
        try:
            resolver = getattr(self, "_resolver", None)
            if resolver is not None and callable(getattr(resolver, "resolve", None)):
                try:
                    resolved = resolver.resolve(normalized)
                    if resolved:
                        resolved_token_int = int(resolved)
                        if resolved_token_int > 0:
                            token_source = "instrument_resolver"
                            self._logger.info(
                                "Condition met: mdm_resolve_symbol_token_ready",
                                extra={
                                    "event": "mdm_resolve_symbol_token_ready",
                                    "symbol": normalized,
                                    "token": resolved_token_int,
                                    "source": token_source,
                                },
                            )
                            return resolved_token_int
                except Exception as exc:  # noqa: BLE001 - resolver failure
                    self._logger.error(
                        "MDM.resolve_symbol_token resolver failed: %s",
                        exc,
                        extra={
                            "event": "mdm_resolve_symbol_token_resolver_error",
                            "symbol": normalized,
                        },
                        exc_info=exc,
                    )

            try:
                resolved_token = self._resolve_token(normalized)
                if resolved_token:
                    resolved_token_int = int(resolved_token)
                    token_source = "mdm_resolver"
                    self._logger.info(
                        "Condition met: mdm_resolve_symbol_token_ready",
                        extra={
                            "event": "mdm_resolve_symbol_token_ready",
                            "symbol": normalized,
                            "token": resolved_token_int,
                            "source": token_source,
                        },
                    )
                    return resolved_token_int
            except Exception as exc:  # noqa: BLE001 - defensive guard
                self._logger.error(
                    "Failure in MarketDataManager.resolve_symbol_token internal: %s",
                    exc,
                    extra={
                        "event": "mdm_resolve_symbol_token_internal_error",
                        "symbol": normalized,
                    },
                    exc_info=exc,
                )

            try:
                token_map = getattr(self, "_token_by_symbol", {}) or {}
                cached = token_map.get(normalized)
                if cached is None:
                    cached = token_map.get(normalized.upper())
                if cached:
                    cached_token_int = int(cached)
                    if cached_token_int > 0:
                        token_source = "cache"
                        self._logger.info(
                            "Condition met: mdm_resolve_symbol_token_ready",
                            extra={
                                "event": "mdm_resolve_symbol_token_ready",
                                "symbol": normalized,
                                "token": cached_token_int,
                                "source": token_source,
                            },
                        )
                        return cached_token_int
            except Exception as exc:  # noqa: BLE001 - cache fallback
                self._logger.error(
                    "Failure in MarketDataManager.resolve_symbol_token cache: %s",
                    exc,
                    extra={
                        "event": "mdm_resolve_symbol_token_cache_error",
                        "symbol": normalized,
                    },
                    exc_info=exc,
                )

            self._logger.info(
                "Condition met: mdm_resolve_symbol_token_miss",
                extra={
                    "event": "mdm_resolve_symbol_token_miss",
                    "symbol": normalized,
                },
            )
            return None
        except Exception as exc:  # noqa: BLE001 - defensive safeguard
            self._logger.error(
                "Failure in MarketDataManager.resolve_symbol_token: %s",
                exc,
                extra={
                    "event": "mdm_resolve_symbol_token_error",
                    "symbol": normalized,
                },
                exc_info=exc,
            )
            return None

    def is_live(self) -> bool:
        if self._ws is None:
            return True
        state = self._ws.connection_state()
        if state != ConnectionState.CONNECTED:
            return False
        if not self._ws.is_connected():
            return False
        return True

    def attach_tick_bus(self, tick_bus: Any) -> None:
        """Args: tick_bus; Returns: none; Raises: none."""
        try:
            # TickBus is used as outbound fan-out only (MDM -> DataHub).
            # Do not subscribe MDM back onto TickBus to keep a single tick path.
            self._tick_bus = tick_bus
        except Exception as e:
            self._logger.error("Failure in MarketDataManager.attach_tick_bus: %s", e)

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Wire asyncio loop and ensure the tick consumer is running."""
        try:
            if self._main_loop is not None and self._main_loop is not loop:
                self._logger.warning("Event loop already wired — ignoring rewire")
                return

            self._main_loop = loop
            # Establish the loop-thread owner for TICK_STAGE_SLOW telemetry.
            # Only claim ownership when this call is genuinely running on the
            # supplied loop; otherwise the owner stays unset and the telemetry
            # reports "unknown" rather than asserting a thread.
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self._event_loop_thread_id = threading.get_ident()
            self._ensure_tick_consumer(reason="event_loop_wired")
            with self._pending_tick_lock:
                if self._pending_count_locked() > 0:
                    self._schedule_tick_drain_locked(loop)
        except Exception as e:
            self._logger.error(
                "Failure in MarketDataManager.set_event_loop: %s",
                e,
                exc_info=True,
            )

    def _ensure_tick_consumer(self, reason: str) -> None:
        """Start the async tick consumer exactly once on the owning loop thread."""
        loop = self._main_loop
        if loop is None:
            return

        def _start() -> None:
            if self._main_loop is not loop:
                return
            self._event_loop_thread_id = threading.get_ident()
            task = getattr(self, "_tick_consumer_task", None)
            if task is None or task.done():
                self._tick_consumer_task = loop.create_task(self._consume_ticks())
                self._logger.info(
                    "MDM_TICK_CONSUMER_STARTED reason=%s",
                    reason,
                    extra={"event": "MDM_TICK_CONSUMER_STARTED", "reason": reason},
                )

        if not loop.is_running():
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            _start()
        else:
            loop.call_soon_threadsafe(_start)
        self._ensure_candle_flush_task(reason=reason)

    def _ensure_candle_flush_task(self, *, reason: str) -> None:
        """Start the owned task that finalizes idle one-minute candles."""
        loop = self._main_loop
        if loop is None or not loop.is_running():
            return
        task = self._candle_flush_task
        if task is not None and not task.done():
            return

        async def _runner() -> None:
            interval = max(float(self._candle_flush_interval_s or 1.0), 0.25)
            try:
                while True:
                    await asyncio.sleep(interval)
                    flush_due_candles = getattr(self, "flush_due_candles", None)
                    if not callable(flush_due_candles):
                        raise RuntimeError("candle flush owner is not installed")
                    flush_due_candles()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive task guard
                self._logger.error(
                    "MDM_CANDLE_FLUSH_TASK_STOPPED error=%r",
                    exc,
                    exc_info=True,
                    extra={
                        "event": "MDM_CANDLE_FLUSH_TASK_STOPPED",
                        "error": repr(exc),
                    },
                )

        def _start() -> None:
            task_inner = self._candle_flush_task
            if task_inner is None or task_inner.done():
                self._candle_flush_task = loop.create_task(_runner())
                self._logger.info(
                    "MDM_CANDLE_FLUSH_TASK_STARTED reason=%s",
                    reason,
                    extra={
                        "event": "MDM_CANDLE_FLUSH_TASK_STARTED",
                        "reason": reason,
                    },
                )

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            _start()
        else:
            loop.call_soon_threadsafe(_start)

    def _stop_candle_flush_task(self) -> None:
        """Cancel the owned idle-candle flush task without blocking shutdown."""
        task = self._candle_flush_task
        if task is None or task.done():
            self._candle_flush_task = None
            return
        loop = self._main_loop
        try:
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(task.cancel)
            else:
                task.cancel()
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("candle flush task cancel skipped: %s", exc)
        self._candle_flush_task = None

    def _invalidate_priority_context_cache(self) -> None:
        """Clear cached priority context sets. Args: none. Returns: None."""
        self._priority_context_cached_at = 0.0
        self._cached_open_position_symbols = set()
        self._cached_selected_option_symbols = set()
        self._cached_near_atm_symbols = set()
        self._cached_spot_future_symbols = set()

    def set_position_manager(self, position_manager: Any | None) -> None:
        """Attach position manager for read-only tick-priority decisions only."""
        self._position_manager = position_manager
        self._invalidate_priority_context_cache()

    def set_open_position_symbols(self, symbols: Iterable[str]) -> None:
        """Set open-position symbols for tests/adapters. Args: symbols. Returns: None."""
        self._open_position_symbols = {
            self._canonical_symbol(str(symbol))
            for symbol in symbols
            if str(symbol or "").strip()
        }
        self._invalidate_priority_context_cache()

    def set_active_bracket_symbols(self, symbols: Iterable[str]) -> None:
        """Set active bracket symbols for live-feed protection."""
        self._active_bracket_symbols = {
            self._canonical_symbol(str(symbol))
            for symbol in symbols
            if str(symbol or "").strip()
        }
        self._invalidate_priority_context_cache()

    def add_open_position_symbol(self, symbol: str) -> None:
        """Add one open-position symbol for priority protection. Args: symbol. Returns: None."""
        normalized = (
            self._canonical_symbol(str(symbol)) if str(symbol or "").strip() else ""
        )
        if normalized:
            self._open_position_symbols.add(normalized)
            self._invalidate_priority_context_cache()

    def remove_open_position_symbol(self, symbol: str) -> None:
        """Remove one open-position symbol from priority protection. Args: symbol. Returns: None."""
        normalized = (
            self._canonical_symbol(str(symbol)) if str(symbol or "").strip() else ""
        )
        if normalized:
            self._open_position_symbols.discard(normalized)
            self._invalidate_priority_context_cache()

    def _open_position_symbol_set(self) -> set[str]:
        """Return canonical symbols with open positions without changing execution state."""
        symbols = set(getattr(self, "_open_position_symbols", set()) or set())
        manager = getattr(self, "_position_manager", None)
        getter = (
            getattr(manager, "get_open_positions", None)
            if manager is not None
            else None
        )
        if callable(getter):
            try:
                for pos in getter() or []:
                    raw_symbol = getattr(pos, "symbol", None)
                    if raw_symbol is None and isinstance(pos, Mapping):
                        raw_symbol = pos.get("symbol")
                    if raw_symbol:
                        symbols.add(self._canonical_symbol(str(raw_symbol)))
            except (
                Exception
            ) as exc:  # noqa: BLE001 - diagnostics only; never block ticks
                log_throttled(
                    self._logger,
                    "mdm_open_position_priority_lookup_failed",
                    "MDM_OPEN_POSITION_PRIORITY_LOOKUP_FAILED error=%s" % exc,
                    interval_sec=60.0,
                    level=logging.WARNING,
                )
        return symbols

    def _selected_option_symbol_set(self) -> set[str]:
        """Return selected CE/PE symbols from the active basket."""
        basket = getattr(self, "_active_contract_basket", None)
        symbols: set[str] = set()
        for key in ("selected_ce", "selected_pe"):
            raw = self._basket_value(basket, key, None) if basket is not None else None
            if raw:
                symbols.add(self._canonical_symbol(str(raw)))
        for attr in (
            "_selected_ce_symbol",
            "_selected_pe_symbol",
            "selected_ce_symbol",
            "selected_pe_symbol",
        ):
            raw = getattr(self, attr, None)
            if raw:
                symbols.add(self._canonical_symbol(str(raw)))
        return symbols

    def _near_atm_symbol_set(self) -> set[str]:
        """Return canonical active basket option symbols treated as near-ATM context."""
        basket = getattr(self, "_active_contract_basket", None)
        raw_symbols = []
        if basket is not None:
            raw_symbols = list(
                self._basket_value(basket, "option_symbols", None)
                or self._basket_value(basket, "all_symbols", None)
                or self._basket_value(basket, "symbols", [])
                or []
            )
        return {
            self._canonical_symbol(str(symbol))
            for symbol in raw_symbols
            if str(symbol or "").strip().upper().endswith(("CE", "PE"))
        }

    def _spot_future_context_symbol_set(self) -> set[str]:
        """Return NIFTY spot and committed active-future context symbols protected from coalescing."""
        basket = getattr(self, "_active_contract_basket", None)
        symbols = {"NSE:NIFTY"}
        spot = (
            self._basket_value(basket, "spot_symbol", None)
            if basket is not None
            else None
        )
        if spot:
            symbols.add(self._canonical_symbol(str(spot)))
        future = (
            self._basket_value(basket, "futures_symbol", None)
            if basket is not None
            else None
        )
        if not future:
            future = self.get_active_nifty_future_symbol_cached()
        future_canonical = canonical_nifty_future_symbol(future) if future else None
        if future_canonical:
            symbols.add(future_canonical)
        return {symbol for symbol in symbols if symbol}

    def _resolve_tick_symbol_for_priority(self, tick: Mapping[str, Any]) -> str:
        """Resolve canonical tick symbol for priority/coalescing."""
        raw_symbol = str(tick.get("symbol") or "").strip()
        if raw_symbol:
            return self._canonical_symbol(raw_symbol)
        token_raw = tick.get("instrument_token") or tick.get("token")
        if token_raw is not None:
            try:
                token = int(token_raw)
            except (TypeError, ValueError):
                token = 0
            if token > 0:
                with self._lock:
                    mapped = self._symbol_by_token.get(
                        token
                    ) or self._token_to_symbol.get(token)
                if mapped:
                    return self._canonical_symbol(str(mapped))
        return "UNKNOWN"

    def _get_priority_context_sets(
        self,
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Return cached open/selected/near-ATM/spot-future symbol sets for hot tick path."""
        now = time.monotonic()
        cached_at = float(getattr(self, "_priority_context_cached_at", 0.0) or 0.0)
        if cached_at > 0.0 and (now - cached_at) <= float(
            getattr(self, "_priority_context_ttl_s", 0.25) or 0.25
        ):
            return (
                set(getattr(self, "_cached_open_position_symbols", set()) or set()),
                set(getattr(self, "_cached_selected_option_symbols", set()) or set()),
                set(getattr(self, "_cached_near_atm_symbols", set()) or set()),
                set(getattr(self, "_cached_spot_future_symbols", set()) or set()),
            )
        open_symbols = self._open_position_symbol_set()
        selected_symbols = self._selected_option_symbol_set()
        near_atm_symbols = self._near_atm_symbol_set()
        spot_future_symbols = self._spot_future_context_symbol_set()
        self._cached_open_position_symbols = set(open_symbols)
        self._cached_selected_option_symbols = set(selected_symbols)
        self._cached_near_atm_symbols = set(near_atm_symbols)
        self._cached_spot_future_symbols = set(spot_future_symbols)
        self._priority_context_cached_at = now
        return (
            set(open_symbols),
            set(selected_symbols),
            set(near_atm_symbols),
            set(spot_future_symbols),
        )

    def _tick_priority(self, symbol: str) -> tuple[int, str]:
        """Return lower-is-higher priority for tick fan-out."""
        canonical = (
            self._canonical_symbol(symbol) if symbol and symbol != "UNKNOWN" else symbol
        )
        open_symbols, selected_symbols, near_atm_symbols, spot_future_symbols = (
            self._get_priority_context_sets()
        )
        if canonical in open_symbols:
            return 0, "open_position"
        if canonical in selected_symbols:
            return 1, "selected_option"
        if canonical in spot_future_symbols:
            return 2, "spot_future_context"
        if canonical in near_atm_symbols:
            return 2, "near_atm"
        return 3, "context_or_far"

    def _emit_priority_summaries_if_due(self) -> None:
        """Emit throttled bus/tick priority and backpressure summaries."""
        now = time.monotonic()
        if (
            now - float(getattr(self, "_last_bus_priority_summary_ts", 0.0) or 0.0)
            < 30.0
        ):
            return
        self._last_bus_priority_summary_ts = now
        priority_counts = dict(getattr(self, "_bus_priority_counts", {}) or {})
        queue_drops = dict(getattr(self, "_tick_queue_priority_drops", {}) or {})
        queue_coalesced = dict(
            getattr(self, "_tick_queue_priority_coalesced", {}) or {}
        )
        bp_drops = dict(getattr(self, "_bus_backpressure_drops_by_priority", {}) or {})
        bp_coalesced = dict(
            getattr(self, "_bus_backpressure_coalesced_by_priority", {}) or {}
        )
        if priority_counts:
            self._logger.info(
                "MDM_BUS_PRIORITY_SUMMARY published=%s queue_drops=%s queue_coalesced=%s",
                priority_counts,
                queue_drops,
                queue_coalesced,
                extra={
                    "event": "MDM_BUS_PRIORITY_SUMMARY",
                    "published": priority_counts,
                    "queue_drops": queue_drops,
                    "queue_coalesced": queue_coalesced,
                },
            )
            self._bus_priority_counts.clear()
        if bp_drops or bp_coalesced:
            self._logger.warning(
                "MDM_BUS_BACKPRESSURE_SUMMARY dropped_by_priority=%s coalesced_by_priority=%s latest_cache_size=%d",
                bp_drops,
                bp_coalesced,
                len(getattr(self, "_bus_latest_coalesced_ticks", {}) or {}),
                extra={
                    "event": "MDM_BUS_BACKPRESSURE_SUMMARY",
                    "dropped_by_priority": bp_drops,
                    "coalesced_by_priority": bp_coalesced,
                },
            )
            self._bus_backpressure_drops_by_priority.clear()
            self._bus_backpressure_coalesced_by_priority.clear()
        self._tick_queue_priority_drops.clear()
        self._tick_queue_priority_coalesced.clear()

    def _log_open_position_priority_if_needed(self, symbol: str) -> None:
        """Log once per minute when open-position priority is active."""
        now = time.monotonic()
        last = float(self._last_open_position_priority_log.get(symbol, 0.0) or 0.0)
        if now - last < 60.0:
            return
        self._last_open_position_priority_log[symbol] = now
        self._logger.info(
            "OPEN_POSITION_TICK_PRIORITY_ACTIVE symbol=%s",
            symbol,
            extra={"event": "OPEN_POSITION_TICK_PRIORITY_ACTIVE", "symbol": symbol},
        )

    @staticmethod
    def _mark_queue_item_done(queue: asyncio.Queue) -> None:
        """Balance unfinished task count when queue surgery permanently removes an item."""
        try:
            queue.task_done()
        except ValueError:
            # Tests and some fallback paths may remove items that were not tracked
            # by join() callers. Never let accounting diagnostics block tick intake.
            pass

    def _put_priority_tick_nowait(
        self, queue: asyncio.Queue, tick_payload: dict[str, Any]
    ) -> bool:
        """Insert tick, evicting/coalescing lower-value work when full.

        This queue is consumed with task_done() in _consume_ticks(). Queue
        surgery calls _mark_queue_item_done() exactly once for every get_nowait();
        retained items are requeued as new unfinished tasks, preserving join counts.
        """
        symbol = self._resolve_tick_symbol_for_priority(tick_payload)
        priority, bucket = self._tick_priority(symbol)
        tick_payload["_mdm_priority"] = priority
        tick_payload["_mdm_priority_bucket"] = bucket
        if priority == 0:
            self._log_open_position_priority_if_needed(symbol)
        try:
            queue.put_nowait(tick_payload)
            self._bus_priority_counts[bucket] += 1
            return True
        except asyncio.QueueFull:
            retained: list[dict[str, Any]] = []
            removed = False
            removed_reason = ""
            removed_bucket = ""
            try:
                while True:
                    existing = queue.get_nowait()
                    self._mark_queue_item_done(queue)
                    existing_symbol = self._resolve_tick_symbol_for_priority(
                        existing if isinstance(existing, Mapping) else {}
                    )
                    existing_priority, existing_bucket = self._tick_priority(
                        existing_symbol
                    )
                    if not removed and existing_priority > priority:
                        removed = True
                        removed_reason = "drop_lower_priority"
                        removed_bucket = existing_bucket
                        continue
                    if (
                        not removed
                        and existing_symbol == symbol
                        and existing_priority >= priority
                    ):
                        removed = True
                        removed_reason = "coalesce_same_symbol"
                        removed_bucket = existing_bucket
                        continue
                    retained.append(existing)
            except asyncio.QueueEmpty:
                pass
            for item in retained:
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    break
            if removed:
                if removed_reason == "coalesce_same_symbol":
                    self._tick_queue_priority_coalesced[removed_bucket or bucket] += 1
                else:
                    self._tick_queue_priority_drops[removed_bucket or bucket] += 1
            elif priority >= 1:
                self._tick_queue_priority_drops[bucket] += 1
                return False
            else:
                # Queue contains only other priority-0 ticks. Do not silently
                # discard another protected position tick; emit a critical log.
                try:
                    removed_item = queue.get_nowait()
                    self._mark_queue_item_done(queue)
                    removed_symbol = self._resolve_tick_symbol_for_priority(
                        removed_item if isinstance(removed_item, Mapping) else {}
                    )
                    self._tick_queue_priority_drops["open_position"] += 1
                    self._logger.critical(
                        "MDM_OPEN_POSITION_TICK_FORCED_DROP dropped_symbol=%s incoming_symbol=%s",
                        removed_symbol,
                        symbol,
                        extra={
                            "event": "MDM_OPEN_POSITION_TICK_FORCED_DROP",
                            "dropped_symbol": removed_symbol,
                            "incoming_symbol": symbol,
                        },
                    )
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(tick_payload)
                self._bus_priority_counts[bucket] += 1
                return True
            except asyncio.QueueFull:
                self._tick_queue_priority_drops[bucket] += 1
                return False

    async def push_tick(self, raw_tick: dict[str, Any]) -> None:
        """Queue one raw websocket tick through the supported bounded ingress path."""
        payload = dict(raw_tick)
        payload.pop("_replay_raw_receipt", None)
        raw_receive_mono = time.monotonic()
        if (
            str(payload.get("source") or "ws").lower()
            in {"ws", "ws_full", "full", "websocket"}
            and payload.get("timestamp_source") != "rest_poll"
        ):
            self._record_raw_ws_receive(payload, raw_receive_mono)
            receipt = self._capture_raw_ws_ingress(payload)
            if receipt is not None:
                payload["_replay_raw_receipt"] = receipt
        payload.setdefault("_enqueued_monotonic", raw_receive_mono)
        loop = self._main_loop
        if loop is None or not loop.is_running():
            try:
                loop = asyncio.get_running_loop()
                self._main_loop = loop
            except RuntimeError:
                loop = None
        if loop is not None and loop.is_running():
            self._enqueue_latest_tick_for_drain(payload, loop)
            return
        if not self._put_priority_tick_nowait(self._tick_queue, payload):
            self._tick_queue_dropped += 1
        self._emit_priority_summaries_if_due()

    def _enqueue_tick_threadsafe(self, tick: dict[str, Any]) -> None:
        """Enqueue websocket ticks from sync callbacks onto the async queue.

        This function is called from the KiteTicker WS thread and MUST be
        non-blocking.  We never perform processing work here — we only
        enqueue.  If the queue is full we drop the oldest tick so a stall
        in the consumer cannot back-pressure onto the WS thread. If no
        asyncio loop is registered, ticks are retained in the bounded
        pending ingress buffer until the owning loop is wired.
        """
        try:
            tick_payload = dict(tick)
        except Exception:  # pragma: no cover — defensive
            return
        tick_payload.pop("_replay_raw_receipt", None)
        raw_receive_mono = time.monotonic()
        if (
            str(tick_payload.get("source") or "ws").lower()
            in {"ws", "ws_full", "full", "websocket"}
            and tick_payload.get("timestamp_source") != "rest_poll"
        ):
            self._record_raw_ws_receive(tick_payload, raw_receive_mono)
            receipt = self._capture_raw_ws_ingress(tick_payload)
            if receipt is not None:
                tick_payload["_replay_raw_receipt"] = receipt
        tick_payload.setdefault("_enqueued_monotonic", raw_receive_mono)
        # Ingress receipt is not a substitute for a missing market timestamp.
        tick_payload.setdefault("_mdm_received_at", time.time())

        loop = self._main_loop
        self._enqueue_latest_tick_for_drain(tick_payload, loop)
        if loop is None:
            self._emit_priority_summaries_if_due()

    def _raw_ingress_upstream_snapshot(self) -> dict[str, int]:
        """Return receipt counts without taking a lock on the writer thread."""
        counts = self._raw_ingress_count_by_day.copy()
        return {
            "capture_errors": self._raw_ingress_capture_errors,
            **{"day_receipt:" + key: value for key, value in counts.items()},
        }

    def _start_raw_ingress_capture(self) -> None:
        """Initialize the optional research tape before the WS transport starts."""
        if not getattr(self, "_raw_ingress_enabled", False):
            return
        if self._raw_ingress_archive is not None:
            return
        try:
            from shutil import disk_usage

            from nifty_scalper_bot.config.paths import get_data_dir
            from nifty_scalper_bot.storage.replay_archive import ReplayArchive

            root = get_data_dir()
            try:
                raw_mb = int(os.getenv("REPLAY_RAW_MAX_SESSION_MB", "1024"))
            except (TypeError, ValueError):
                raw_mb = 1024
            try:
                normalized_mb = int(
                    os.getenv(
                        "REPLAY_CAPTURE_MAX_SESSION_MB",
                        str(DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB),
                    )
                )
            except (TypeError, ValueError):
                normalized_mb = DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB
            raw_mb = max(128, min(1024, raw_mb))
            normalized_mb = max(512, min(2048, normalized_mb))
            if disk_usage(root).free < (raw_mb + normalized_mb + 2048) * 1024**2:
                raise OSError("raw_ingress_disk_reserve")
            self._raw_ingress_archive = ReplayArchive(
                root / "replay_raw_ingress",
                capacity=4096,
                max_session_bytes=raw_mb * 1024**2,
                upstream_provider=self._raw_ingress_upstream_snapshot,
            )
            self._raw_ingress_day = None
        except Exception as exc:  # noqa: BLE001 - research cannot block transport
            self._raw_ingress_capture_errors += 1
            self._logger.warning(
                "RAW_WS_CAPTURE_UNAVAILABLE error_type=%s", type(exc).__name__
            )

    def _stop_raw_ingress_capture(self) -> None:
        """Detach after WS shutdown, then finalize without holding ingress lock."""
        archive = getattr(self, "_raw_ingress_archive", None)
        if archive is None:
            return
        with self._raw_ingress_lock:
            self._raw_ingress_archive = None
            self._raw_ingress_enabled = False
        archive.close()

    def _capture_raw_ws_ingress(self, raw: Mapping[str, Any]) -> dict[str, Any] | None:
        """Capture before coalescing; a receipt pointer is not persistence proof."""
        if not getattr(self, "_raw_ingress_enabled", False):
            return None
        try:
            if get_market_session_state(datetime.now(timezone.utc)) not in {
                "preopen",
                "open",
            }:
                return None
            if not self._raw_ingress_lock.acquire(blocking=False):
                self._raw_ingress_capture_errors += 1
                return None
            try:
                archive = self._raw_ingress_archive
                if archive is None:
                    self._raw_ingress_capture_errors += 1
                    return None
                observed = datetime.now(timezone.utc)
                day = observed.astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat()
                if self._raw_ingress_day != day:
                    archive.record(
                        "snapshot",
                        {"capture_stream": "raw_ws_ingress", "version": 1},
                        observed,
                    )
                    self._raw_ingress_day = day

                raw_token = raw.get("instrument_token") or raw.get("token")
                if not isinstance(raw_token, (int, str)) or isinstance(raw_token, bool):
                    raise ValueError("raw_ingress_invalid_token")
                token = int(raw_token)
                if token <= 0:
                    raise ValueError("raw_ingress_invalid_token")
                mapped = self._symbol_by_token.get(token) or self._token_to_symbol.get(
                    token
                )
                raw_symbol = raw.get("symbol") or mapped
                if not raw_symbol:
                    raise ValueError("raw_ingress_symbol_missing")
                symbol = canonical_symbol(str(raw_symbol))
                if mapped and canonical_symbol(str(mapped)) != symbol:
                    raise ValueError("raw_ingress_symbol_token_mismatch")
                generation = self._generation_for_raw_ingress(symbol, token)
                identity = f"{day}|{symbol}|{token}|{generation}"
                sequence = self._raw_ingress_count_by_day.get(identity, 0) + 1
                self._raw_ingress_count_by_day[identity] = sequence
                receipt = {
                    "symbol": symbol,
                    "token": token,
                    "generation": generation,
                    "sequence": sequence,
                }
                archive.record(
                    "tick",
                    {
                        "capture_stream": "raw_ws_ingress",
                        "receipt": receipt,
                        "wire": dict(raw),
                    },
                    observed,
                )
                return {"run_id": archive.run_id, **receipt}
            finally:
                self._raw_ingress_lock.release()
        except Exception:  # noqa: BLE001 - invalidate research, never the tick
            self._raw_ingress_capture_errors += 1
            return None

    def get_raw_ingress_capture_stats(self) -> dict[str, Any]:
        """Return detached diagnostic counters without changing trading state."""
        counts = self._raw_ingress_count_by_day.copy()
        prefix = f"{self._raw_ingress_day}|"
        archive = self._raw_ingress_archive
        return {
            "raw_ws_receipts_total": int(self._raw_ws_receipts_total),
            "capture_errors": self._raw_ingress_capture_errors,
            "received_by_symbol_epoch": {
                key.removeprefix(prefix): value
                for key, value in counts.items()
                if key.startswith(prefix)
            },
            "received_by_day_symbol_epoch": counts,
            "archive": archive.stats() if archive is not None else None,
        }

    def _raw_receive_evidence(
        self, received_mono: float, generation: int | None
    ) -> dict[str, Any]:
        return {
            "received_mono": float(received_mono),
            "subscription_generation": (
                None if generation is None else int(generation)
            ),
        }

    def _raw_evidence_mono(self, evidence: Any) -> float | None:
        if isinstance(evidence, Mapping):
            value = evidence.get("received_mono")
        else:
            value = evidence
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return None

    def _raw_evidence_generation(self, evidence: Any) -> int | None:
        if not isinstance(evidence, Mapping):
            return None
        value = evidence.get("subscription_generation")
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError):
            return None

    def _generation_for_raw_ingress(
        self, canonical_symbol: str | None, token: int | None
    ) -> int:
        if canonical_symbol:
            return int(
                self._symbol_subscription_generation.get(
                    canonical_symbol, self._subscription_generation
                )
            )
        if token is not None:
            mapped = self._symbol_by_token.get(token) or self._token_to_symbol.get(
                token
            )
            if mapped:
                try:
                    canonical = self._canonical_symbol(str(mapped))
                except Exception:
                    canonical = str(mapped)
                return int(
                    self._symbol_subscription_generation.get(
                        canonical, self._subscription_generation
                    )
                )
        return int(getattr(self, "_subscription_generation", 0) or 0)

    def _record_raw_ws_receive(
        self, tick: Mapping[str, Any], received_mono: float | None = None
    ) -> None:
        """Record transport-level websocket receipt without validating market data."""
        now = time.monotonic() if received_mono is None else float(received_mono)
        self._last_raw_ws_receive_mono = now
        self._raw_ws_receipts_total += 1
        token = tick.get("instrument_token") or tick.get("token")
        try:
            token_int = int(token) if token is not None else None
        except (TypeError, ValueError):
            token_int = None
        symbol = tick.get("symbol")
        canonical_symbol: str | None = None
        if symbol:
            try:
                canonical_symbol = self._canonical_symbol(str(symbol))
            except Exception:
                canonical_symbol = None
        generation = self._generation_for_raw_ingress(canonical_symbol, token_int)
        evidence = self._raw_receive_evidence(now, generation)
        if token_int is not None:
            self._last_raw_ws_receive_by_token[token_int] = evidence
        if canonical_symbol:
            self._last_raw_ws_receive_by_symbol[canonical_symbol] = evidence

    def _required_context_symbols_for_backlog(
        self, symbol: str | None = None
    ) -> list[str]:
        if symbol:
            return [self._canonical_symbol(symbol)]
        required: set[str] = set()
        try:
            required.update(self._required_live_symbols())
        except Exception:
            pass
        required.add("NSE:NIFTY")
        active_future = getattr(self, "_active_nifty_future_symbol", None) or getattr(
            self, "_active_future_symbol", None
        )
        if active_future:
            required.add(self._canonical_symbol(str(active_future)))
        basket = getattr(self, "_active_contract_basket", None)
        for name in ("active_future", "futures_symbol", "selected_future"):
            value = (
                self._basket_value(basket, name, None) if basket is not None else None
            )
            if value:
                required.add(self._canonical_symbol(str(value)))
        required.update(getattr(self, "_open_position_symbols", set()) or set())
        return sorted(required)

    def _raw_receive_age_for_symbol(self, symbol: str, now: float) -> float | None:
        canonical = self._canonical_symbol(symbol)
        token = self._token_by_symbol.get(canonical) or self._symbol_to_token.get(
            canonical
        )
        ages: list[float] = []
        by_symbol = getattr(self, "_last_raw_ws_receive_by_symbol", {})
        if canonical in by_symbol:
            received = self._raw_evidence_mono(by_symbol[canonical])
            if received is not None:
                ages.append(max(0.0, now - received))
        if token is not None:
            by_token = getattr(self, "_last_raw_ws_receive_by_token", {})
            if int(token) in by_token:
                received = self._raw_evidence_mono(by_token[int(token)])
                if received is not None:
                    ages.append(max(0.0, now - received))
        return min(ages) if ages else None

    def _raw_receive_generation_for_symbol(self, symbol: str) -> int | None:
        canonical = self._canonical_symbol(symbol)
        token = self._token_by_symbol.get(canonical) or self._symbol_to_token.get(
            canonical
        )
        by_symbol = getattr(self, "_last_raw_ws_receive_by_symbol", {})
        symbol_generation = self._raw_evidence_generation(by_symbol.get(canonical))
        if symbol_generation is not None:
            return symbol_generation
        if token is not None:
            by_token = getattr(self, "_last_raw_ws_receive_by_token", {})
            return self._raw_evidence_generation(by_token.get(int(token)))
        return None

    def _required_current_generation_raw_fresh(
        self, symbols: Sequence[str], now: float, threshold: float
    ) -> bool:
        for sym in symbols:
            canonical = self._canonical_symbol(sym)
            token = self._token_by_symbol.get(canonical) or self._symbol_to_token.get(
                canonical
            )
            if token is None or int(token) not in getattr(
                self, "_desired_tokens", set()
            ):
                continue
            age = self._raw_receive_age_for_symbol(canonical, now)
            if age is None or age > threshold:
                continue
            expected_generation = int(
                self._symbol_subscription_generation.get(
                    canonical, self._subscription_generation
                )
            )
            raw_generation = self._raw_receive_generation_for_symbol(canonical)
            if raw_generation == expected_generation:
                return True
        return False

    def _pending_required_current_generation_locked(
        self, symbols: Sequence[str]
    ) -> bool:
        for sym in symbols:
            canonical = self._canonical_symbol(sym)
            expected_generation = int(
                self._symbol_subscription_generation.get(
                    canonical, self._subscription_generation
                )
            )
            queue = self._pending_tick_queues.get(canonical)
            if queue:
                tick_generation = int(
                    queue[0].get("_mdm_subscription_generation", expected_generation)
                )
                if tick_generation == expected_generation:
                    return True
            far = self._pending_far_ticks.get(canonical)
            if far is not None:
                tick_generation = int(
                    far.get("_mdm_subscription_generation", expected_generation)
                )
                if tick_generation == expected_generation:
                    return True
        return False

    def classify_transport_backlog(self, symbol: str | None = None) -> dict[str, Any]:
        """Classify websocket transport versus required-context processing backlog."""
        now = time.monotonic()
        threshold = float(getattr(self, "_zombie_tick_threshold_sec", 30.0))
        raw_mono = getattr(self, "_last_raw_ws_receive_mono", None)
        raw_age = None if raw_mono is None else max(0.0, now - float(raw_mono))
        heartbeat_age = (
            None if self._last_hb_mono is None else max(0.0, now - self._last_hb_mono)
        )
        heartbeat_fresh = heartbeat_age is not None and heartbeat_age <= threshold
        raw_transport_fresh = raw_age is not None and raw_age <= threshold
        required_symbols = self._required_context_symbols_for_backlog(symbol)
        processed_ages: dict[str, float | None] = {}
        raw_ages: dict[str, float | None] = {}
        stale_required: list[str] = []
        for sym in required_symbols:
            canonical = self._canonical_symbol(sym)
            processed = self._last_valid_live_tick_mono.get(canonical)
            age = None if processed is None else max(0.0, now - float(processed))
            processed_ages[canonical] = age
            raw_ages[canonical] = self._raw_receive_age_for_symbol(canonical, now)
            if age is None or age > threshold:
                stale_required.append(canonical)
        concrete_processed = [age for age in processed_ages.values() if age is not None]
        required_processed_age = max(concrete_processed) if concrete_processed else None
        concrete_raw = [age for age in raw_ages.values() if age is not None]
        required_raw_receive_age = min(concrete_raw) if concrete_raw else None
        required_raw_receive_fresh = (
            required_raw_receive_age is not None
            and required_raw_receive_age <= threshold
        )
        required_generation_raw_fresh = self._required_current_generation_raw_fresh(
            required_symbols, now, threshold
        )
        stats = self.get_tick_pressure_stats()
        pending = int(
            stats.get("pending_tick_count", stats.get("pending_ticks", 0)) or 0
        )
        overloaded = bool(stats.get("overload_state"))
        with self._pending_tick_lock:
            pending_required_current_generation = (
                self._pending_required_current_generation_locked(required_symbols)
            )
        backlog_proven = pending > 0 or overloaded
        backlog_explains_required = (
            required_generation_raw_fresh or pending_required_current_generation
        )
        isolated_stale_with_fresh_peers = bool(
            heartbeat_fresh
            and stale_required
            and len(stale_required) < len(required_symbols)
            and any(
                age is not None and age <= threshold for age in processed_ages.values()
            )
        )
        if backlog_proven and stale_required and backlog_explains_required:
            state = "processing_backlog"
            restart_eligible = False
        elif stale_required and (
            required_generation_raw_fresh
            or required_raw_receive_fresh
            or raw_transport_fresh
            or isolated_stale_with_fresh_peers
        ):
            state = "symbol_subscription_stale"
            restart_eligible = False
        elif not raw_transport_fresh or (
            heartbeat_age is not None and heartbeat_age > threshold
        ):
            state = "transport_silent"
            restart_eligible = True
        else:
            state = "transport_healthy"
            restart_eligible = False
        return {
            "transport_classification": state,
            "global_restart_eligible": restart_eligible,
            "raw_receive_age_s": raw_age,
            "processed_tick_age_s": required_processed_age,
            "required_processed_age_s": required_processed_age,
            "required_raw_receive_age_s": required_raw_receive_age,
            "required_symbols_stale": stale_required,
            "raw_transport_fresh": raw_transport_fresh,
            "required_raw_receive_fresh": required_raw_receive_fresh,
            "required_current_generation_raw_receive_fresh": required_generation_raw_fresh,
            "pending_required_current_generation": pending_required_current_generation,
            "pipeline_overloaded": overloaded,
            "pending_ticks": pending,
            "oldest_pending_age_ms": stats.get("oldest_pending_age_ms", 0.0),
        }

    def _resolve_tick_key_and_priority(
        self, tick: dict[str, Any]
    ) -> tuple[str | None, int, str, str]:
        """Resolve tick routing metadata before taking the pending-drain lock."""
        if not isinstance(tick, dict):
            return None, 99, "malformed", "not_mapping"
        symbol = str(tick.get("symbol") or "").strip()
        token_raw = tick.get("instrument_token") or tick.get("token")
        if symbol:
            try:
                canonical_symbol = self._canonical_symbol(symbol)
            except Exception:
                return None, 99, "malformed", "bad_symbol"
        elif token_raw is not None:
            try:
                token = int(token_raw)
            except (TypeError, ValueError):
                return None, 99, "malformed", "bad_token"
            with self._lock:
                mapped = self._symbol_by_token.get(token) or self._token_to_symbol.get(
                    token
                )
            if not mapped:
                return None, 99, "unmapped", "unmapped_token"
            try:
                canonical_symbol = self._canonical_symbol(str(mapped))
            except Exception:
                return None, 99, "malformed", "bad_symbol"
            tick.setdefault("symbol", canonical_symbol)
        else:
            return None, 99, "malformed", "missing_symbol_token"
        priority, bucket = self._tick_priority(canonical_symbol)
        return canonical_symbol, priority, bucket, "ok"

    def _pending_count_locked(self) -> int:
        return max(0, int(getattr(self, "_pending_tick_count", 0)))

    def _pending_heap_push_locked(self, tick: Mapping[str, Any], key: str) -> None:
        ts = tick.get("_mdm_enqueued_mono")
        if not isinstance(ts, (int, float)):
            return
        if not hasattr(self, "_pending_tick_oldest_heap"):
            self._pending_tick_oldest_heap = []
        if not hasattr(self, "_pending_tick_heap_seq"):
            self._pending_tick_heap_seq = 0
        self._pending_tick_heap_seq += 1
        heapq.heappush(
            self._pending_tick_oldest_heap,
            (float(ts), self._pending_tick_heap_seq, key),
        )

    def _pending_heap_prune_locked(self) -> None:
        heap = getattr(self, "_pending_tick_oldest_heap", [])
        while heap:
            ts, _seq, key = heap[0]
            q = self._pending_tick_queues.get(key)
            far = self._pending_far_ticks.get(key)
            current_ts = None
            if q:
                current_ts = q[0].get("_mdm_enqueued_mono")
            elif far is not None:
                current_ts = far.get("_mdm_enqueued_mono")
            if isinstance(current_ts, (int, float)) and float(current_ts) == float(ts):
                break
            heapq.heappop(heap)

    def _rebuild_pending_heap_locked(self, *, repair: bool = False) -> None:
        rebuilt: list[tuple[float, int, str]] = []
        seq = int(getattr(self, "_pending_tick_heap_seq", 0))
        for key in list(self._pending_tick_queues.keys()):
            queue = self._pending_tick_queues.get(key)
            if not queue:
                self._pending_tick_queues.pop(key, None)
                continue
            ts = queue[0].get("_mdm_enqueued_mono")
            if isinstance(ts, (int, float)):
                seq += 1
                rebuilt.append((float(ts), seq, key))
        for key, tick in self._pending_far_ticks.items():
            ts = tick.get("_mdm_enqueued_mono")
            if isinstance(ts, (int, float)):
                seq += 1
                rebuilt.append((float(ts), seq, key))
        heapq.heapify(rebuilt)
        self._pending_tick_oldest_heap = rebuilt
        self._pending_tick_heap_seq = seq
        if repair:
            self._pending_heap_repairs_total = (
                int(getattr(self, "_pending_heap_repairs_total", 0)) + 1
            )
        else:
            self._pending_heap_compactions_total = (
                int(getattr(self, "_pending_heap_compactions_total", 0)) + 1
            )

    def _maybe_compact_pending_heap_locked(self) -> None:
        heap = getattr(self, "_pending_tick_oldest_heap", [])
        active = max(1, self._pending_count_locked())
        if len(heap) <= max(64, active * 4):
            return
        self._rebuild_pending_heap_locked(repair=False)

    def _pending_increment_locked(self, tick: Mapping[str, Any], key: str) -> None:
        if not hasattr(self, "_pending_tick_count"):
            self._pending_tick_count = 0
        self._pending_tick_count = max(0, int(self._pending_tick_count)) + 1
        self._pending_heap_push_locked(tick, key)
        self._maybe_compact_pending_heap_locked()

    def _pending_decrement_locked(self, count: int = 1) -> None:
        if not hasattr(self, "_pending_tick_count"):
            self._pending_tick_count = 0
        self._pending_tick_count = max(0, int(self._pending_tick_count) - int(count))

    def _record_tick_drop(self, bucket: str, reason: str) -> None:
        self._tick_dropped_total += 1
        self._tick_dropped_by_reason[reason] += 1
        self._tick_dropped_by_priority[bucket] += 1
        self._tick_queue_priority_drops[bucket] += 1

    def _schedule_tick_drain_locked(self, loop: asyncio.AbstractEventLoop) -> None:
        task = getattr(self, "_tick_drain_task", None)
        pending = self._pending_count_locked()
        if (
            pending > 0
            and self._tick_active_drains == 0
            and self._tick_drain_scheduled
            and (task is None or task.done())
            and not self._tick_drain_start_pending
            and not self._tick_drain_stopping
        ):
            self._tick_drain_scheduled = False
        if self._tick_drain_scheduled or self._tick_drain_stopping:
            return
        self._tick_drain_scheduled = True
        self._tick_drain_start_pending = True
        self._tick_drain_callbacks_scheduled += 1

        def _start() -> None:
            with self._pending_tick_lock:
                self._tick_drain_start_pending = False
                # A callback queued before shutdown may run after the worker
                # is already closed. Do not create a new drain task then.
                if self._tick_drain_stopping:
                    self._tick_drain_scheduled = False
                    return
                task = getattr(self, "_tick_drain_task", None)
                if task is not None and not task.done():
                    return
                self._tick_drain_task = loop.create_task(self._drain_latest_ticks())

        try:
            loop.call_soon_threadsafe(_start)
        except Exception as exc:  # pragma: no cover - loop closed race
            self._tick_drain_scheduled = False
            self._tick_drain_start_pending = False
            self._logger.warning("MDM_TICK_DRAIN_SCHEDULE_FAILED error=%r", exc)

    def _far_tick_has_headroom_locked(self, key: str) -> bool:
        """Bound optional FIFO work without consuming the latest-only slot."""
        return (
            not self._pipeline_overloaded
            and self._pending_count_locked()
            < min(
                self._tick_drain_batch_size,
                self._overload_exit_pending,
                self._tick_queue_maxsize - 1,
            )
            and len(self._pending_tick_queues.get(key, ()))
            + int(key in self._pending_far_ticks)
            < self._tick_drain_invocation_max_ticks
        )

    def _enqueue_latest_tick_for_drain(self, tick: dict[str, Any], loop: Any) -> None:
        key, priority, bucket, reason = self._resolve_tick_key_and_priority(tick)
        with self._pending_tick_lock:
            self._tick_submitted_total += 1
            if key is None:
                self._record_tick_drop(bucket, reason)
                return
            tick["_mdm_priority"] = priority
            tick["_mdm_priority_bucket"] = bucket
            tick["_mdm_subscription_generation"] = int(
                self._symbol_subscription_generation.get(
                    key, self._subscription_generation
                )
            )
            tick.setdefault("_mdm_enqueued_mono", time.monotonic())
            # Preserve ordinary far-contract bursts while the existing drain has
            # headroom. Keep the latest-only slot for real backpressure.
            if priority <= 2 or self._far_tick_has_headroom_locked(key):
                # The overflow slot follows the older FIFO observations for
                # this symbol. Move it before the new observation on recovery
                # or promotion, never behind a newer protected quote.
                previous_far = self._pending_far_ticks.pop(key, None)
                if previous_far is not None:
                    self._pending_tick_queues[key].append(previous_far)
                self._pending_tick_queues[key].append(tick)
                self._pending_increment_locked(tick, key)
                self._bus_priority_counts[bucket] += 1
                if priority == 0:
                    self._log_open_position_priority_if_needed(key)
            else:
                if key in self._pending_far_ticks:
                    self._tick_coalesced_total += 1
                    self._pending_decrement_locked(1)
                    self._tick_coalesced_by_priority[bucket] += 1
                    self._tick_queue_priority_coalesced[bucket] += 1
                self._pending_far_ticks[key] = tick
                self._pending_increment_locked(tick, key)
                self._bus_priority_counts[bucket] += 1
            pending = self._pending_count_locked()
            if pending > self._tick_pending_max_seen:
                self._tick_pending_max_seen = pending
            while pending > self._tick_queue_maxsize and self._pending_far_ticks:
                # Backpressure is absorbed by low-priority far/context ticks first.
                # Protected open-position/selected/spot/futures ticks are not dropped
                # here because they affect candles and protective exits.
                _k, dropped = self._pending_far_ticks.popitem()
                self._pending_decrement_locked(1)
                self._record_tick_drop(
                    str(dropped.get("_mdm_priority_bucket") or "context_or_far"),
                    "pending_limit_far",
                )
                pending = self._pending_count_locked()
            while pending > self._tick_queue_maxsize:
                candidates = [
                    (int(queue[-1].get("_mdm_priority", 99)), queue)
                    for queue in self._pending_tick_queues.values()
                    if len(queue) > 1 and int(queue[-1].get("_mdm_priority", 99)) > 0
                ]
                if not candidates:
                    break
                _priority, queue = max(candidates, key=lambda item: item[0])
                latest = queue.pop()
                dropped = queue.pop()
                queue.append(latest)
                self._pending_decrement_locked(1)
                bucket = str(dropped.get("_mdm_priority_bucket") or "protected")
                self._tick_coalesced_total += 1
                self._tick_coalesced_by_priority[bucket] += 1
                self._tick_queue_priority_coalesced[bucket] += 1
                pending = self._pending_count_locked()
            self._update_pipeline_overload_locked()
            # Recheck ownership under the pending lock: attachment can race
            # ingress, and a registered loop can accept callbacks while paused.
            owner = getattr(self, "_main_loop", None) or loop
            if owner is not None:
                self._schedule_tick_drain_locked(owner)

    @staticmethod
    def _candle_raw_tick_minute(tick: Mapping[str, Any]) -> pd.Timestamp | None:
        """Return the exchange minute for a queued tick, normalized to IST."""
        for key in ("exchange_timestamp", "timestamp", "last_trade_time"):
            value = tick.get(key)
            if value in (None, ""):
                continue
            try:
                timestamp = pd.Timestamp(value)
            except Exception:
                continue
            if pd.isna(timestamp):
                continue
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize("Asia/Kolkata")
            else:
                timestamp = timestamp.tz_convert("Asia/Kolkata")
            return timestamp.floor("1min")
        return None

    def _candle_tick_reservation_key(
        self, tick: Mapping[str, Any]
    ) -> tuple[str, pd.Timestamp] | None:
        """Return canonical symbol/minute identity for a popped queued tick."""
        symbol = str(tick.get("symbol") or "")
        if not symbol:
            try:
                token = int(tick.get("instrument_token") or tick.get("token") or 0)
            except (TypeError, ValueError):
                token = 0
            symbol = str(self._symbol_by_token.get(token) or "")
        if not symbol:
            return None
        canonical = self._canonical_symbol(symbol)
        minute = self._candle_raw_tick_minute(tick)
        if not canonical or minute is None:
            return None
        return canonical, minute

    def _reserve_popped_candle_tick_locked(self, tick: Mapping[str, Any]) -> None:
        """Keep a popped-but-unapplied tick visible to clock finalization."""
        tick_id = id(tick)
        reserved_ids = getattr(self, "_candle_tick_reserved_ids", None)
        if not isinstance(reserved_ids, dict):
            reserved_ids = {}
            self._candle_tick_reserved_ids = reserved_ids
        if tick_id in reserved_ids:
            return
        key = self._candle_tick_reservation_key(tick)
        if key is None:
            return
        reservations = getattr(self, "_candle_tick_reserved_minutes", None)
        if not isinstance(reservations, dict):
            reservations = {}
            self._candle_tick_reserved_minutes = reservations
        reservations[key] = int(reservations.get(key, 0) or 0) + 1
        reserved_ids[tick_id] = key

    def _release_popped_candle_tick_locked(self, tick: Mapping[str, Any]) -> None:
        """Release one popped-tick reservation after processing completes."""
        reserved_ids = getattr(self, "_candle_tick_reserved_ids", None)
        if not isinstance(reserved_ids, dict):
            return
        key = reserved_ids.pop(id(tick), None)
        if key is None:
            return
        reservations = getattr(self, "_candle_tick_reserved_minutes", None)
        if not isinstance(reservations, dict):
            return
        remaining = int(reservations.get(key, 0) or 0) - 1
        if remaining > 0:
            reservations[key] = remaining
        else:
            reservations.pop(key, None)

    def _pop_pending_tick_batch(self) -> list[dict[str, Any]]:
        """Pop a bounded batch while preserving candle-rollover visibility."""
        batch: list[dict[str, Any]] = []
        with self._pending_tick_lock:
            if self._pending_count_locked() <= 0:
                self._tick_drain_scheduled = False
                return []
            for _ in range(self._tick_drain_batch_size):
                selected_key: str | None = None
                selected_rank: tuple[int, int, float] | None = None
                for key, queue in self._pending_tick_queues.items():
                    if not queue:
                        continue
                    head = queue[0]
                    # A far symbol promoted to a protected role must not
                    # wait behind unrelated far queues. Preserve its FIFO.
                    priority = int(head.get("_mdm_priority", 99))
                    tail_priority = int(queue[-1].get("_mdm_priority", 99))
                    if tail_priority < priority:
                        priority = tail_priority
                        bucket = str(queue[-1].get("_mdm_priority_bucket") or "")
                    else:
                        bucket = str(head.get("_mdm_priority_bucket") or "")
                    bucket_rank = 1 if bucket == "near_atm" else 0
                    enqueued = head.get("_mdm_enqueued_mono")
                    age_rank = (
                        float(enqueued)
                        if isinstance(enqueued, (int, float))
                        else float("inf")
                    )
                    rank = (priority, bucket_rank, age_rank)
                    if selected_rank is None or rank < selected_rank:
                        selected_key = key
                        selected_rank = rank
                if selected_key is not None:
                    queue = self._pending_tick_queues[selected_key]
                    tick = queue.popleft()
                    self._reserve_popped_candle_tick_locked(tick)
                    batch.append(tick)
                    self._pending_decrement_locked(1)
                    if not queue:
                        self._pending_tick_queues.pop(selected_key, None)
                    continue
                if self._pending_far_ticks:
                    _key, tick = self._pending_far_ticks.popitem()
                    self._reserve_popped_candle_tick_locked(tick)
                    self._pending_decrement_locked(1)
                    batch.append(tick)
                    continue
                break
            self._pending_heap_prune_locked()
            self._tick_accounting_inflight_batch_size = len(batch)
        return batch

    def _requeue_unprocessed_ticks(self, ticks: list[dict[str, Any]]) -> None:
        if not ticks:
            return
        resolved = [
            (raw, *self._resolve_tick_key_and_priority(raw)) for raw in reversed(ticks)
        ]
        with self._pending_tick_lock:
            for raw, key, priority, bucket, reason in resolved:
                if key is None:
                    self._record_tick_drop(bucket, reason)
                    self._release_popped_candle_tick_locked(raw)
                    continue
                protected = min(int(raw.get("_mdm_priority", priority)), priority) <= 2
                newer_far = key in self._pending_far_ticks
                if protected or self._far_tick_has_headroom_locked(key):
                    self._pending_tick_queues[key].appendleft(raw)
                    self._pending_increment_locked(raw, key)
                elif newer_far or self._pending_tick_queues.get(key):
                    # A newer receipt arrived while this batch was in flight.
                    # Preserve it; account for and release the discarded work.
                    dropped_bucket = str(raw.get("_mdm_priority_bucket") or bucket)
                    self._tick_coalesced_total += 1
                    self._tick_coalesced_by_priority[dropped_bucket] += 1
                    self._tick_queue_priority_coalesced[dropped_bucket] += 1
                    self._release_popped_candle_tick_locked(raw)
                else:
                    self._pending_far_ticks[key] = raw
                    self._pending_increment_locked(raw, key)

    @staticmethod
    def _tick_callback_identity(callback: Callable[..., Any]) -> str:
        bound_self = getattr(callback, "__self__", None)
        module = getattr(callback, "__module__", type(callback).__module__)
        name = getattr(
            callback,
            "__qualname__",
            getattr(callback, "__name__", type(callback).__name__),
        )
        if bound_self is not None and not isinstance(bound_self, type):
            cls_name = type(bound_self).__name__
            leaf = getattr(callback, "__name__", name.rsplit(".", 1)[-1])
            return f"{module}.{cls_name}.{leaf}"
        return f"{module}.{name}"

    def _record_tick_latency(self, stage: str, duration_ms: float) -> None:
        """Capture bounded all-tick stage durations; slow warnings remain separate."""
        if (
            not math.isfinite(duration_ms)
            or duration_ms < 0
            or not hasattr(self, "_tick_latency_lock")
        ):
            return
        with self._tick_latency_lock:
            samples = self._tick_latency_samples.setdefault(stage, deque(maxlen=512))
            samples.append(float(duration_ms))

    def _tick_latency_percentiles(self) -> dict[str, dict[str, float | int]]:
        """Return nearest-rank p50/p95/p99 over bounded recent observations."""
        if not hasattr(self, "_tick_latency_lock"):
            return {}
        with self._tick_latency_lock:
            snapshots = {
                stage: sorted(samples)
                for stage, samples in self._tick_latency_samples.items()
                if samples
            }
        return {
            stage: {
                "samples": len(values),
                "p50_ms": round(values[math.ceil(0.50 * len(values)) - 1], 3),
                "p95_ms": round(values[math.ceil(0.95 * len(values)) - 1], 3),
                "p99_ms": round(values[math.ceil(0.99 * len(values)) - 1], 3),
                "max_ms": round(values[-1], 3),
            }
            for stage, values in snapshots.items()
        }

    def _log_tick_latency_summary(self) -> None:
        """Archive existing bounded percentiles through the periodic health log."""
        # LOG_LEVEL_DATA defaults to WARNING; ordinary MDM INFO records are
        # suppressed. Archive only this bounded operational summary at INFO.
        telemetry_logger = get_logger("nifty_scalper_bot.operational.tick_latency")
        raw_archive = getattr(self, "_raw_ingress_archive", None)
        telemetry_logger.info(
            "RAW_WS_CAPTURE_STATUS enabled=%s archive_ready=%s "
            "received=%d capture_errors=%d written=%d dropped=%d failed=%d",
            bool(getattr(self, "_raw_ingress_enabled", False)),
            raw_archive is not None,
            int(getattr(self, "_raw_ws_receipts_total", 0)),
            int(getattr(self, "_raw_ingress_capture_errors", 0)),
            int(getattr(raw_archive, "written", 0)),
            int(getattr(raw_archive, "dropped", 0)),
            int(getattr(raw_archive, "failed", 0)),
        )
        stats = self._tick_latency_percentiles()
        worker = stats.get("worker_await", {})
        worker_samples = int(worker.get("samples", 0))
        if worker_samples < 30:
            # This is an incomplete percentile window, not a telemetry outage.
            telemetry_logger.info(
                "TICK_LATENCY_WARMUP worker_samples=%d required_samples=30",
                worker_samples,
                extra={
                    "event": "TICK_LATENCY_WARMUP",
                    "worker_samples": worker_samples,
                    "required_samples": 30,
                },
            )
            return
        stages = (
            "worker_await",
            "worker_dispatch_wait",
            "one_tick",
            "normalize",
            "candle_engine_on_tick",
            "bar_projection",
            "closed_bar_pipeline_push",
            "closed_bar_subscriber_callback",
            "cache_store",
            "replay_capture",
            "bus_publish",
            "tick_publication",
        )
        details = " ".join(
            (
                f"{stage}:n={stats[stage]['samples']}"
                f",p50_ms={stats[stage]['p50_ms']}"
                f",p95_ms={stats[stage]['p95_ms']}"
                f",p99_ms={stats[stage]['p99_ms']}"
            )
            for stage in stages
            if stage in stats
        )
        telemetry_logger.info(
            "TICK_LATENCY_SUMMARY %s",
            details,
            extra={
                "event": "TICK_LATENCY_SUMMARY",
                "sample_window": "last_512_per_stage",
                "stage_percentiles": stats,
            },
        )

    def _log_slow_tick_stage(
        self,
        *,
        stage: str,
        symbol: str | None,
        duration_ms: float,
        source: str | None = None,
        callback: Callable[..., Any] | str | None = None,
        worker_wait_ms: float | None = None,
        ticks_processed: int | None = None,
    ) -> None:
        callback_name = (
            self._tick_callback_identity(callback)
            if callable(callback)
            else (str(callback) if callback else None)
        )
        metric_key = stage if callback_name is None else f"{stage}:{callback_name}"
        pending_ticks = 0
        oldest_pending_age_ms = None
        drain_active = 0
        with self._pending_tick_lock:
            stage_stats = self._slow_tick_stage_stats.setdefault(
                metric_key,
                {"count": 0, "max_duration_ms": 0.0, "worst_symbol": None},
            )
            stage_stats["count"] = int(stage_stats["count"]) + 1
            if duration_ms > float(stage_stats["max_duration_ms"]):
                stage_stats["max_duration_ms"] = duration_ms
                stage_stats["worst_symbol"] = symbol
            occurrence_count = int(stage_stats["count"])
            max_duration_ms = float(stage_stats["max_duration_ms"])
            worst_symbol = stage_stats["worst_symbol"]
            pending_ticks = self._pending_count_locked()
            oldest_pending_age_ms = (
                self._oldest_pending_age_ms_locked() if pending_ticks else None
            )
            drain_active = int(self._tick_active_drains)
        thread_id = threading.get_ident()
        # Tri-state: True = confirmed loop thread; False = owner known and this
        # is a different thread; None = owner not established. A plain equality
        # test made an unestablished owner (None) compare False, reporting
        # "unknown" as "confirmed off-loop" -- the same class of confidently
        # wrong field this telemetry was fixed to stop producing.
        _loop_owner = getattr(self, "_event_loop_thread_id", None)
        event_loop_thread = None if _loop_owner is None else thread_id == _loop_owner
        instance_nonce = getattr(self, "_slow_tick_log_instance_nonce", None)
        if instance_nonce is None:
            instance_nonce = time.monotonic_ns()
            self._slow_tick_log_instance_nonce = instance_nonce
        key = f"tick_stage_slow:{instance_nonce}:{metric_key}"
        oldest_ms = (
            None if oldest_pending_age_ms is None else round(oldest_pending_age_ms, 3)
        )
        loop_thread = "unknown" if event_loop_thread is None else event_loop_thread
        awaited_ms = None if worker_wait_ms is None else round(worker_wait_ms, 3)
        other_ms = (
            None
            if worker_wait_ms is None
            else round(max(0.0, duration_ms - worker_wait_ms), 3)
        )
        latency_owner = (
            "worker"
            if worker_wait_ms is not None and worker_wait_ms >= 0.8 * duration_ms
            else "event_loop_or_callback"
        )
        message = (
            f"TICK_STAGE_SLOW stage={stage} callback={callback_name} "
            f"symbol={symbol} duration_ms={duration_ms:.3f} "
            f"occurrence_count={occurrence_count} "
            f"max_duration_ms={max_duration_ms:.3f} "
            f"worst_symbol={worst_symbol} pending_ticks={pending_ticks} "
            f"oldest_pending_age_ms={oldest_ms} drain_active={drain_active} "
            f"source={source} thread_id={thread_id} "
            f"event_loop_thread={loop_thread} awaited_worker_ms={awaited_ms} "
            f"loop_overhead_ms={other_ms} ticks_processed={ticks_processed} "
            f"latency_owner={latency_owner}"
        )
        log_throttled(
            self._logger,
            key,
            message,
            interval_sec=60.0,
            level=logging.WARNING,
            extra={
                "event": "TICK_STAGE_SLOW",
                "stage": stage,
                "callback": callback_name,
                "symbol": symbol,
                "duration_ms": duration_ms,
                "occurrence_count": occurrence_count,
                "max_duration_ms": max_duration_ms,
                "worst_symbol": worst_symbol,
                "pending_ticks": pending_ticks,
                "oldest_pending_age_ms": oldest_pending_age_ms,
                "drain_active": drain_active,
                "source": source,
                "thread_id": thread_id,
                "event_loop_thread": event_loop_thread,
                "awaited_worker_ms": worker_wait_ms,
                "loop_overhead_ms": (
                    max(0.0, duration_ms - worker_wait_ms)
                    if worker_wait_ms is not None
                    else None
                ),
                "ticks_processed": ticks_processed,
                "latency_owner": latency_owner,
            },
        )

    async def _drain_latest_ticks(self) -> None:
        drain_started = time.monotonic()
        awaited_worker_s = 0.0
        processed_in_invocation = 0

        def _run_batch_on_worker(
            batch: list[dict[str, Any]], scheduled_at: float, remaining: int
        ) -> int:
            # One bounded serial dispatch, not one executor round trip per tick.
            dispatch_wait_ms = (time.perf_counter() - scheduled_at) * 1000.0
            self._record_tick_latency("worker_dispatch_wait", dispatch_wait_ms)
            if dispatch_wait_ms >= 50.0:
                self._log_slow_tick_stage(
                    stage="worker_dispatch_wait",
                    symbol=str(batch[0].get("symbol") or "") or None,
                    duration_ms=dispatch_wait_ms,
                    source=str(batch[0].get("source") or "ws"),
                )
            processed = 0
            consumed = 0
            try:
                for raw in batch[:remaining]:
                    consumed += 1
                    try:
                        self._process_queued_tick(raw)
                        self._tick_processed_total += 1
                        processed += 1
                    except Exception as exc:
                        self._record_tick_drop(
                            str(raw.get("_mdm_priority_bucket") or "unknown"),
                            "process_error",
                        )
                        self._logger.error(
                            "MDM_TICK_DRAIN_ERROR error=%r", exc, exc_info=True
                        )
                    if (
                        self._tick_drain_stopping
                        or time.perf_counter() - scheduled_at
                        >= self._tick_drain_budget_s
                    ):
                        break
            finally:
                # The worker owns the popped prefix even if its waiter cancels.
                self._requeue_unprocessed_ticks(batch[consumed:])
            return processed

        with self._pending_tick_lock:
            self._tick_active_drains += 1
            self._tick_max_active_drains = max(
                self._tick_max_active_drains, self._tick_active_drains
            )
        try:
            while not self._tick_drain_stopping:
                batch = self._pop_pending_tick_batch()
                if not batch:
                    return
                remaining = (
                    self._tick_drain_invocation_max_ticks - processed_in_invocation
                )
                worker_started = time.monotonic()
                worker_scheduled_at = time.perf_counter()
                try:
                    worker = asyncio.get_running_loop().run_in_executor(
                        self._tick_executor,
                        copy_context().run,
                        _run_batch_on_worker,
                        batch,
                        worker_scheduled_at,
                        remaining,
                    )
                except Exception:
                    self._requeue_unprocessed_ticks(batch)
                    raise
                try:
                    processed_in_invocation += await asyncio.shield(worker)
                except asyncio.CancelledError:
                    # Do not reschedule or release the single-owner drain while
                    # an uncancellable worker still owns these reserved ticks.
                    await worker
                    raise
                finally:
                    worker_ms = (time.monotonic() - worker_started) * 1000.0
                    awaited_worker_s += worker_ms / 1000.0
                    self._record_tick_latency("worker_await", worker_ms)
                if processed_in_invocation >= self._tick_drain_invocation_max_ticks:
                    return
                if (
                    time.monotonic() - drain_started
                    >= self._tick_drain_invocation_budget_s
                ):
                    # Yield the loop entirely; `finally` reschedules when work
                    # remains, so draining continues on the next iteration.
                    return
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            with self._pending_tick_lock:
                self._tick_drain_callbacks_cancelled += 1
            raise
        finally:
            with self._pending_tick_lock:
                self._last_drain_duration_ms = max(
                    0.0, (time.monotonic() - drain_started) * 1000.0
                )
                drain_duration_ms = self._last_drain_duration_ms
                self._tick_active_drains = max(0, self._tick_active_drains - 1)
                self._tick_accounting_inflight_batch_size = 0
                self._update_pipeline_overload_locked()
                has_more = self._pending_count_locked() > 0
                self._tick_drain_scheduled = False
                self._tick_drain_callbacks_completed += 1
                loop = self._main_loop
                if (
                    has_more
                    and not self._tick_drain_stopping
                    and loop is not None
                    and loop.is_running()
                ):
                    self._schedule_tick_drain_locked(loop)
            if drain_duration_ms >= 100.0:
                self._log_slow_tick_stage(
                    stage="drain_invocation",
                    symbol=None,
                    duration_ms=drain_duration_ms,
                    source=None,
                    worker_wait_ms=awaited_worker_s * 1000.0,
                    ticks_processed=processed_in_invocation,
                )

    async def drain_pending_ticks(self, *, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._pending_tick_lock:
                pending = self._pending_count_locked()
                task = self._tick_drain_task
                active_drains = self._tick_active_drains
            if pending <= 0 and active_drains <= 0 and (task is None or task.done()):
                return
            if task is not None and not task.done():
                remaining = max(0.0, deadline - time.monotonic())
                if remaining <= 0:
                    raise TimeoutError("tick drain did not finish before timeout")
                await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            else:
                loop = self._main_loop
                if loop is None or not loop.is_running():
                    return
                with self._pending_tick_lock:
                    self._schedule_tick_drain_locked(loop)
            await asyncio.sleep(0)

    async def stop_tick_drain(self, *, timeout: float = 5.0) -> None:
        self._tick_drain_stopping = True
        task = getattr(self, "_tick_drain_task", None)
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except TimeoutError:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._tick_drain_task = None

    def _oldest_pending_age_ms_locked(self) -> float:
        if self._pending_count_locked() <= 0:
            return 0.0
        self._pending_heap_prune_locked()
        heap = getattr(self, "_pending_tick_oldest_heap", [])
        if not heap:
            self._rebuild_pending_heap_locked(repair=True)
            self._pending_heap_prune_locked()
            heap = getattr(self, "_pending_tick_oldest_heap", [])
            if not heap:
                return 0.0
        oldest = float(heap[0][0])
        return max(0.0, (time.monotonic() - oldest) * 1000.0)

    def _update_pipeline_overload_locked(self) -> None:
        pending = self._pending_count_locked()
        oldest_ms = self._oldest_pending_age_ms_locked()
        if not self._pipeline_overloaded:
            if (
                pending >= self._overload_enter_pending
                or oldest_ms >= self._overload_enter_oldest_ms
            ):
                self._pipeline_overloaded = True
                self._overload_since_mono = time.monotonic()
                self._logger.warning(
                    "DATA_PIPELINE_OVERLOAD_ENTER pending_ticks=%d oldest_pending_age_ms=%.0f enter_pending=%d enter_oldest_ms=%.0f",
                    pending,
                    oldest_ms,
                    self._overload_enter_pending,
                    self._overload_enter_oldest_ms,
                    extra={
                        "event": "DATA_PIPELINE_OVERLOAD_ENTER",
                        "pending_ticks": pending,
                        "oldest_pending_age_ms": oldest_ms,
                    },
                )
        else:
            # Hysteresis: recover only when BOTH signals are below exit bounds.
            if (
                pending <= self._overload_exit_pending
                and oldest_ms <= self._overload_exit_oldest_ms
            ):
                duration = 0.0
                if self._overload_since_mono is not None:
                    duration = max(0.0, time.monotonic() - self._overload_since_mono)
                self._pipeline_overloaded = False
                self._overload_since_mono = None
                self._logger.warning(
                    "DATA_PIPELINE_OVERLOAD_RECOVERED pending_ticks=%d oldest_pending_age_ms=%.0f overloaded_for_s=%.1f",
                    pending,
                    oldest_ms,
                    duration,
                    extra={
                        "event": "DATA_PIPELINE_OVERLOAD_RECOVERED",
                        "pending_ticks": pending,
                        "oldest_pending_age_ms": oldest_ms,
                    },
                )

    @property
    def pipeline_overloaded(self) -> bool:
        # True while the tick pipeline backlog exceeds safe bounds.
        return bool(self._pipeline_overloaded)

    def get_tick_pressure_stats(self) -> dict[str, Any]:
        with self._pending_tick_lock:
            pending = self._pending_count_locked()
            oldest_ms = self._oldest_pending_age_ms_locked()
            active_queue_count = len(self._pending_tick_queues) + len(
                self._pending_far_ticks
            )
            retained_empty_queue_count = 0
            overload_duration_s = 0.0
            if self._pipeline_overloaded and self._overload_since_mono is not None:
                overload_duration_s = max(
                    0.0, time.monotonic() - self._overload_since_mono
                )
            submitted = max(int(self._tick_submitted_total), 0)
            processed = max(int(self._tick_processed_total), 0)
            coalesced = max(int(self._tick_coalesced_total), 0)
            dropped = max(int(self._tick_dropped_total), 0)
            residual = max(submitted - processed - coalesced - dropped - pending, 0)
            tracked_batch = max(int(self._tick_accounting_inflight_batch_size or 0), 0)
            inflight = (
                min(residual, tracked_batch) if self._tick_active_drains > 0 else 0
            )
            unexplained = max(residual - inflight, 0)
            accounting_total = (
                processed + coalesced + dropped + pending + inflight + unexplained
            )
            return {
                "submitted_total": submitted,
                "processed_total": processed,
                "coalesced_total": coalesced,
                "dropped_total": dropped,
                "inflight_ticks": inflight,
                "unexplained_loss": unexplained,
                "accounting_total": accounting_total,
                "accounting_balanced": accounting_total == submitted,
                "pending_ticks": pending,
                "pending_tick_count": pending,
                "active_queue_count": active_queue_count,
                "retained_empty_queue_count": retained_empty_queue_count,
                "oldest_pending_age_ms": oldest_ms,
                "overload_state": bool(self._pipeline_overloaded),
                "overload_duration_s": overload_duration_s,
                "pending_heap_size": len(
                    getattr(self, "_pending_tick_oldest_heap", [])
                ),
                "pending_heap_compactions_total": int(
                    getattr(self, "_pending_heap_compactions_total", 0)
                ),
                "pending_heap_repairs_total": int(
                    getattr(self, "_pending_heap_repairs_total", 0)
                ),
                "pending_max_seen": self._tick_pending_max_seen,
                "coalesced_by_priority": dict(self._tick_coalesced_by_priority),
                "dropped_by_reason": dict(self._tick_dropped_by_reason),
                "dropped_by_priority": dict(self._tick_dropped_by_priority),
                "tick_latency_percentiles": self._tick_latency_percentiles(),
                "slow_tick_stages": {
                    key: dict(value)
                    for key, value in self._slow_tick_stage_stats.items()
                },
                "drain_callbacks_scheduled": self._tick_drain_callbacks_scheduled,
                "drain_callbacks_completed": self._tick_drain_callbacks_completed,
                "drain_task_done": (
                    self._tick_drain_task.done()
                    if self._tick_drain_task is not None
                    else None
                ),
                "drain_task_cancelled": (
                    self._tick_drain_task.cancelled()
                    if self._tick_drain_task is not None
                    else None
                ),
                "callbacks_scheduled": self._tick_drain_callbacks_scheduled,
                "callbacks_completed": self._tick_drain_callbacks_completed,
                "callbacks_cancelled": self._tick_drain_callbacks_cancelled,
                "last_drain_duration_ms": self._last_drain_duration_ms,
                "active_drains": self._tick_active_drains,
                "max_active_drains": self._tick_max_active_drains,
                "drain_scheduled": self._tick_drain_scheduled,
            }

    def _ensure_tick_worker(self) -> None:
        """Retained compatibility hook; async loop owns CandleEngine consumption."""
        return

    def _tick_worker_loop(self) -> None:
        """Deprecated: never consume asyncio.Queue from an OS thread."""
        return

    def _on_tick(self, tick: dict[str, Any]) -> None:
        """Legacy tick-bus hook routed to queue ingestion."""
        self._enqueue_tick_threadsafe(tick)

    def _is_nifty_spot_tick(
        self, symbol: str | None = None, token: int | None = None
    ) -> bool:
        """Return whether tick belongs to NIFTY spot aliases/token."""
        s = (symbol or "").upper().replace(" ", "")
        return (
            token is not None and self._symbol_by_token.get(int(token)) == "NSE:NIFTY"
        ) or s in {"NIFTY", "NSE:NIFTY", "NIFTY50", "NSE:NIFTY50"}

    def _record_ws_arrival_fast(
        self,
        *,
        symbol: str,
        token: int | None,
        ltp: Any,
        raw_tick: dict[str, Any],
    ) -> None:
        """Fast freshness cache update from WS thread without candle building."""
        try:
            canonical = self._canonical_symbol(symbol)
            price = float(ltp)
            if not math.isfinite(price) or price <= 0:
                return
            now = time.time()
            payload = dict(raw_tick)
            payload["symbol"] = canonical
            payload["ltp"] = price
            payload.setdefault("last_price", price)
            payload["source"] = "ws"
            payload["received_at"] = now
            payload.setdefault("timestamp", now)
            # Raw WS arrival has not passed the canonical exchange-time parser.
            # Keep the fast LTP observable, never present it as executable proof.
            payload["source_timestamp_valid"] = False
            payload["timestamp_source"] = "received_at_fallback"
            payload["timestamp_quality"] = "unknown"
            # KiteTicker emits average_traded_price, not REST average_price.
            # The fast cache is read by DataHub before the queued tick is
            # normalized; publish the canonical, broker-derived field here too.
            # Never synthesize VWAP from LTP or carry an earlier observation.
            payload.update(self._broker_quote_vwap_fields(raw_tick, canonical))
            if token is not None:
                payload["instrument_token"] = int(token)

            with self._lock:
                # _emit_tick enforces this same current-basket contract later.
                # A retired tick must never transiently refresh the public cache.
                if canonical.startswith("NFO:") and canonical.endswith(
                    ("CE", "PE", "FUT")
                ):
                    if (
                        token is None
                        or int(token) not in self._desired_tokens
                        or self._current_symbol_token_locked(canonical) != int(token)
                    ):
                        return
                # Ordered normalization owns authoritative quote publication.
                # Do not overwrite a previously verified quote with raw arrival.
                current = self._tick_cache.get(canonical)
                if isinstance(current, Mapping):
                    if current.get("source_timestamp_valid") is True:
                        return
                if token is not None:
                    token_int = int(token)
                    self._set_symbol_token_mapping(
                        canonical, token_int, source="ws_arrival"
                    )

                self._latest_ticks[canonical] = payload
                self._tick_cache[canonical] = payload
                self._last_tick_time[canonical] = now
                self._last_tick_wallclock[canonical] = now
                self._last_tick_source[canonical] = "ws"
                self._symbols_with_tick.add(canonical)
                self._ticks_received_per_symbol[canonical] += 1

                if self._is_nifty_spot_tick(canonical, token):
                    self._spot_ws_first_tick_seen = True
                    self._latest_ticks["NSE:NIFTY"] = payload
                    self._tick_cache["NSE:NIFTY"] = payload
                    self._last_tick_time["NSE:NIFTY"] = now
                    self._last_tick_wallclock["NSE:NIFTY"] = now
                    self._last_tick_source["NSE:NIFTY"] = "ws"
                    self._symbols_with_tick.add("NSE:NIFTY")
                    if not getattr(self, "_spot_ws_first_tick_seen_logged", False):
                        self._spot_ws_first_tick_seen_logged = True
                        self._logger.info(
                            "MDM_WS_FIRST_TICK symbol=NSE:NIFTY token=%s ltp=%s",
                            token,
                            price,
                            extra={
                                "event": "MDM_WS_FIRST_TICK",
                                "symbol": "NSE:NIFTY",
                                "token": token,
                                "ltp": price,
                                "source": "ws_fast_cache",
                            },
                        )
        except Exception as e:
            self._logger.error(
                "Failure in MarketDataManager._record_ws_arrival_fast: %s", e
            )

    def process_ticks(self, ticks: list[dict[str, Any]]) -> None:
        """Batch-enqueue WS ticks from KiteTicker callback.

        Called by WebSocketManager._on_ticks() for every tick batch —
        runs on the KiteTicker OS thread.  Under NO circumstances may
        this method block or raise; its only job is to hand each tick
        to the async queue / pre-loop pending buffer. All CandleEngine processing
        happens on the owning asyncio drain/consumer.

        Args:
            ticks: Raw tick dicts from KiteTicker (instrument_token + last_price).
        Returns: None. Raises: None.
        """
        if not ticks:
            return

        try:
            iterator = iter(ticks)
        except TypeError:
            return
        for tick in iterator:
            if not isinstance(tick, dict):
                continue
            try:
                token_raw = tick.get("instrument_token")
                token_int = int(token_raw) if token_raw is not None else None
                symbol_resolved = None
                if token_int is not None:
                    with self._lock:
                        symbol_resolved = self._symbol_by_token.get(token_int)
                if symbol_resolved:
                    self._record_ws_arrival_fast(
                        symbol=symbol_resolved,
                        token=token_int,
                        ltp=tick.get("last_price", tick.get("ltp")),
                        raw_tick=tick,
                    )
                    now = time.monotonic()
                    last_logged = float(
                        self._ws_raw_tick_log_at.get(symbol_resolved, 0.0)
                    )
                    if last_logged <= 0.0 or (now - last_logged) >= 60.0:
                        self._ws_raw_tick_log_at[symbol_resolved] = now
                        verbose_ticks = str(
                            os.getenv("LOG_VERBOSE_TICKS", "false")
                        ).strip().lower() in {"1", "true", "yes", "y", "on"}
                        self._logger.log(
                            logging.INFO if verbose_ticks else logging.DEBUG,
                            "WS_RAW_TICK_RECEIVED token=%s symbol_resolved=%s ltp=%s",
                            token_int,
                            symbol_resolved,
                            tick.get("last_price", tick.get("ltp")),
                            extra={
                                "event": "WS_RAW_TICK_RECEIVED",
                                "token": token_int,
                                "symbol_resolved": symbol_resolved,
                                "ltp": tick.get("last_price", tick.get("ltp")),
                            },
                        )
            except Exception:
                pass
            try:
                self._enqueue_tick_threadsafe(tick)
            except Exception as exc:  # noqa: BLE001 — WS thread must not raise
                self._logger.debug("process_ticks enqueue failed: %s", exc)

    def update_authoritative_ticks(self, ticks: list[dict[str, Any]]) -> None:
        """Retain the transport batch for diagnostics; accepted ticks own feed age."""
        with self._authoritative_tick_lock:
            self.latest_ticks = list(ticks)

    def is_data_stale(self) -> bool:
        """Return whether feed age exceeds threshold. Args: none. Returns: bool. Raises: None."""

        with self._authoritative_tick_lock:
            return (time.time() - self.last_tick_time) > self._stale_threshold_seconds

    def data_age_ms(self) -> int:
        """Age of the freshest accepted, market-timestamped observation."""
        with self._authoritative_tick_lock:
            last_authoritative = float(self.last_tick_time or 0.0)
        if last_authoritative <= 0.0:
            return 1_000_000_000
        return int(max(0.0, (time.time() - last_authoritative) * 1000.0))

    def _resolve_symbol_key_safe(self, symbol: str | int) -> str | None:
        """Resolve symbol/token aliases to canonical symbol. Args: symbol. Returns: canonical or None. Raises: none."""

        try:
            if isinstance(symbol, int):
                with self._lock:
                    resolved = self._symbol_by_token.get(int(symbol))
                return self._canonical_symbol(resolved) if resolved else None
            raw = str(symbol).strip()
            if not raw:
                return None
            if raw.isdigit():
                with self._lock:
                    resolved = self._symbol_by_token.get(int(raw))
                return self._canonical_symbol(resolved) if resolved else None
            return self._canonical_symbol(raw)
        except Exception:
            return None

    def symbol_data_age_ms(self, symbol: str | int) -> int:
        """Return conservative quote age or the missing-data sentinel."""
        age = self.symbol_data_age_ms_or_none(symbol)
        return 1_000_000_000 if age is None else age

    def symbol_data_age_ms_or_none(self, symbol: str | int) -> int | None:
        """Return age in milliseconds or None when no tick exists. Args: symbol/token. Returns: age ms or none. Raises: none."""

        resolved_symbol = self._resolve_symbol_key_safe(symbol)
        now = time.time()
        candidates: list[str] = []
        if str(symbol).strip().upper() in {
            "NIFTY",
            "NSE:NIFTY",
            "NIFTY50",
            "NSE:NIFTY50",
        }:
            candidates.append("NSE:NIFTY")
            with self._lock:
                token = self._token_by_symbol.get("NSE:NIFTY")
                if token:
                    mapped = self._symbol_by_token.get(int(token))
                    if mapped:
                        candidates.append(mapped)
        elif resolved_symbol:
            candidates.append(resolved_symbol)
        if not candidates:
            return None
        with self._lock:
            freshest = 0.0
            for candidate in set(candidates):
                tick = self._tick_cache.get(candidate) or self._latest_ticks.get(
                    candidate
                )
                if tick:
                    if not quote_timestamp_quality_allows_hard_readiness(tick):
                        continue
                    event = self._tick_event_wallclock(tick)
                    received = self._tick_wallclock(tick)
                    if (
                        event is None
                        or received is None
                        or not 0.0 < event <= now
                        or not 0.0 < received <= now
                    ):
                        continue
                    freshest = max(freshest, min(event, received))
                else:
                    # Legacy diagnostic callers may seed receipt clocks directly.
                    wallclock = float(
                        self._last_tick_wallclock.get(candidate, 0.0) or 0.0
                    )
                    arrival = float(self._last_tick_time.get(candidate, 0.0) or 0.0)
                    freshest = max(freshest, wallclock, arrival)
        if freshest <= 0.0:
            return None
        return int(max(0.0, (now - freshest) * 1000.0))

    def symbol_has_tick(self, symbol: str | int) -> bool:
        """Return whether at least one tick exists for symbol/token. Args: symbol/token. Returns: bool. Raises: none."""

        resolved_symbol = self._resolve_symbol_key_safe(symbol)

        if str(symbol).strip().upper() in {
            "NIFTY",
            "NSE:NIFTY",
            "NIFTY50",
            "NSE:NIFTY50",
        }:
            candidates = ["NSE:NIFTY"]
            with self._lock:
                token = self._token_by_symbol.get("NSE:NIFTY")
                if token:
                    mapped = self._symbol_by_token.get(int(token))
                    if mapped:
                        candidates.append(mapped)
                for candidate in set(candidates):
                    if candidate in self._latest_ticks:
                        return True
                    if float(self._last_tick_wallclock.get(candidate, 0.0) or 0.0) > 0:
                        return True
                    if float(self._last_tick_time.get(candidate, 0.0) or 0.0) > 0:
                        return True

        if not resolved_symbol:
            return False

        with self._lock:
            if resolved_symbol in self._latest_ticks:
                return True
            if float(self._last_tick_wallclock.get(resolved_symbol, 0.0) or 0.0) > 0.0:
                return True
            if float(self._last_tick_time.get(resolved_symbol, 0.0) or 0.0) > 0.0:
                return True
        return False

    # ------------------------------------------------------------------
    # Internal plumbing

    def _handle_tick(self, tick: dict[str, Any]) -> None:
        """Deprecated sync entrypoint retained for compatibility."""
        self._enqueue_tick_threadsafe(tick)

    async def _consume_ticks(self) -> None:
        """Consume websocket ticks serially and build finalized candles."""
        while True:
            raw = await self._tick_queue.get()
            try:
                if self._queued_tick_at_or_before_watermark(raw):
                    self._record_watermark_tick_rejection(raw, consumer="async")
                    continue
                self._process_queued_tick(raw)
            except Exception as exc:
                preview = {}
                if isinstance(raw, dict):
                    preview = {
                        "keys": sorted(list(raw.keys()))[:30],
                        "instrument_token": raw.get("instrument_token"),
                        "token": raw.get("token"),
                        "symbol": raw.get("symbol"),
                        "last_price": raw.get("last_price"),
                        "ltp": raw.get("ltp"),
                        "timestamp": str(raw.get("timestamp")),
                        "exchange_timestamp": str(raw.get("exchange_timestamp")),
                    }

                log_throttled(
                    self._logger,
                    "mdm_tick_consumer_error",
                    "MDM_TICK_CONSUMER_ERROR error=%s raw_preview=%s"
                    % (repr(exc), preview),
                    interval_sec=5.0,
                    level=logging.ERROR,
                    exc_info=True,
                )
            finally:
                self._tick_queue.task_done()

    def _record_watermark_tick_rejection(
        self, raw: Mapping[str, Any], *, consumer: str
    ) -> None:
        self._candle_metrics["queued_ticks_purged_after_hydration"] += 1
        self._candle_metrics["stale_tick_escape_reject_total"] += 1
        self._candle_metrics[f"stale_tick_escape_reject_{consumer}_total"] += 1

    def _drain_tick_queue_sync(self) -> None:
        """Drain legacy asyncio queue synchronously with watermark/accounting parity."""
        while True:
            try:
                raw = self._tick_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            try:
                if self._queued_tick_at_or_before_watermark(raw):
                    self._record_watermark_tick_rejection(raw, consumer="sync")
                    continue
                self._process_queued_tick(raw)
            finally:
                self._tick_queue.task_done()

    def _normalize_ws_tick(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize websocket/fallback tick payload for CandleEngine ingestion."""
        if not isinstance(raw, dict):
            return None

        source_lower = str(raw.get("source") or "").lower()
        approved_rest_fallback = source_lower in {
            "poll",
            "rest",
            "rest_poll",
            "fallback",
            "quote",
            "rest_quote",
        }
        token_raw = raw.get("instrument_token")
        if token_raw is None:
            token_raw = raw.get("token")
        token: int | None = None
        if token_raw is not None:
            try:
                token = int(token_raw)
            except (TypeError, ValueError, OverflowError):
                return None
            if token <= 0:
                return None

        raw_symbol = (
            raw.get("symbol") or raw.get("tradingsymbol") or raw.get("trading_symbol")
        )
        symbol: str | None = None
        with self._lock:
            if raw_symbol:
                try:
                    symbol = self._canonical_symbol(str(raw_symbol))
                except Exception:
                    symbol = str(raw_symbol)
            if token is not None:
                mapped = self._symbol_by_token.get(token) or self._token_to_symbol.get(
                    token
                )
                if mapped is not None:
                    mapped = self._canonical_symbol(mapped)
                    if symbol is not None and symbol != mapped:
                        return None
                    symbol = mapped
            if symbol is not None:
                expected_token = self._current_symbol_token_locked(symbol)
                if token is not None and expected_token is not None:
                    if token != expected_token:
                        return None
                if approved_rest_fallback and token is None:
                    token = expected_token
                generation = raw.get("_mdm_subscription_generation")
                if not approved_rest_fallback and generation is not None:
                    if generation != self._generation_for_raw_ingress(symbol, token):
                        return None

        if token is None and not (approved_rest_fallback and symbol):
            return None

        if not symbol:
            # A tick for a token not in the desired set is an expected artifact of
            # basket rotation: the token was just removed from the desired set and
            # its mapping pruned, but the broker may stream a few more ticks before
            # the WS unsubscribe lands. Dropping it is correct; log at DEBUG. Only a
            # token that IS still desired but unmapped is a genuine anomaly (WARN).
            if token is not None and token in self._desired_tokens:
                log_throttled(
                    self._logger,
                    f"mdm_unmapped_token_{token}",
                    "MDM_TICK_DROPPED reason=unmapped_token token=%s" % token,
                    interval_sec=30.0,
                    level=logging.WARNING,
                )
            else:
                log_throttled(
                    self._logger,
                    f"mdm_stale_token_{token}",
                    "MDM_TICK_DROPPED reason=stale_unsubscribed_token token=%s" % token,
                    interval_sec=60.0,
                    level=logging.DEBUG,
                )
            return None

        price_raw = raw.get("last_price") or raw.get("ltp") or raw.get("price")
        if price_raw is None:
            return None

        try:
            price = float(price_raw)
        except Exception:
            return None

        if not math.isfinite(price) or price <= 0:
            return None

        timestamp_source, ts = self._resolve_candle_tick_timestamp(
            raw, rest_fallback=approved_rest_fallback
        )
        source_timestamp_valid = timestamp_source is not None and ts is not None
        if not source_timestamp_valid:
            present_timestamp_fields = self._present_market_timestamp_fields(raw)
            timestamp_reason = (
                "missing_all" if not present_timestamp_fields else "all_present_invalid"
            )
            raw_timestamp = raw.get("timestamp")
            timestamp_preview = repr(raw_timestamp)[:80]
            if not hasattr(self, "_candle_metrics"):
                self._candle_metrics = defaultdict(float)
            self._candle_metrics["invalid_candle_timestamp_total"] += 1
            log_throttled(
                self._logger,
                f"mdm_invalid_candle_timestamp_{token or symbol}",
                (
                    "MDM_TICK_DROPPED reason=invalid_candle_timestamp "
                    "timestamp_reason=%s token=%s symbol=%s source=%s "
                    "present_timestamp_fields=%s timestamp_type=%s timestamp_preview=%s"
                )
                % (
                    timestamp_reason,
                    token,
                    symbol,
                    raw.get("source")
                    or ("rest_poll" if approved_rest_fallback else "ws"),
                    present_timestamp_fields,
                    type(raw_timestamp).__name__,
                    timestamp_preview,
                ),
                interval_sec=30.0,
                level=logging.WARNING,
            )
            return None

        quote_fields = self._extract_depth_quote_fields(raw)
        token_fields: dict[str, Any] = {}
        if token is not None:
            token_fields = {"instrument_token": token, "token": token}
        return {
            **to_json_safe(dict(raw)),
            **quote_fields,
            **token_fields,
            "symbol": str(symbol),
            "ltp": price,
            "last_price": price,
            "timestamp": ts.isoformat(),
            "timestamp_ms": float(pd.Timestamp(ts).timestamp() * 1000.0),
            "timestamp_source": timestamp_source,
            "source_timestamp_valid": source_timestamp_valid,
            "source": (
                "ws_full"
                if bool(quote_fields.get("depth_available"))
                and not approved_rest_fallback
                else (raw.get("source") or "ws")
            ),
            "received_at": self._tick_received_at_epoch(raw),
        }

    @staticmethod
    def _tick_received_at_epoch(raw: Mapping[str, Any]) -> float:
        for key in ("_mdm_received_at", "received_at"):
            value = raw.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if math.isfinite(value) and value > 0:
                    return float(value)
        return time.time()

    @staticmethod
    def _present_market_timestamp_fields(raw: Mapping[str, Any]) -> list[str]:
        timestamp_fields = (
            "exchange_timestamp",
            "last_trade_time",
            "last_traded_time",
            "last_trade_timestamp",
            "exchange_update_time",
            "last_price_time",
            "timestamp",
            "ts",
            "date",
            "datetime",
            "received_at",
            "received_ts",
            "received_time",
        )
        return [
            field
            for field in timestamp_fields
            if raw.get(field) is not None and raw.get(field) != ""
        ]

    def _resolve_candle_tick_timestamp(
        self, raw: Mapping[str, Any], *, rest_fallback: bool
    ) -> tuple[str | None, pd.Timestamp | None]:
        try:
            normalized = normalize_market_tick_timestamp(raw)
        except (TypeError, ValueError, OverflowError):
            return None, None
        ts = pd.Timestamp(normalized.timestamp)
        if ts.year < 2020:
            return None, None
        return normalized.source, ts

    def _extract_depth_quote_fields(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Extract quote/depth fields. Args: raw. Returns: normalized quote fields. Raises: none."""
        raw_depth = raw.get("depth")
        depth = raw_depth if isinstance(raw_depth, Mapping) else {}
        buy_levels = depth.get("buy")
        sell_levels = depth.get("sell")
        buy_top = top_book_level(buy_levels)
        sell_top = top_book_level(sell_levels)
        # Keep any good side, but never promote a deeper level over an invalid top.
        if buy_levels and not buy_top:
            depth = {**depth, "buy": []}
        if sell_levels and not sell_top:
            depth = {**depth, "sell": []}
        bid = _coerce_float(
            raw.get("bid")
            or raw.get("best_bid")
            or raw.get("buy_price")
            or raw.get("best_bid_price")
            or (buy_top or {}).get("price")
        )
        ask = _coerce_float(
            raw.get("ask")
            or raw.get("best_ask")
            or raw.get("sell_price")
            or raw.get("best_ask_price")
            or (sell_top or {}).get("price")
        )
        bid_qty = _coerce_int(
            raw.get("bid_qty")
            or raw.get("buy_quantity")
            or (buy_top or {}).get("quantity")
        )
        ask_qty = _coerce_int(
            raw.get("ask_qty")
            or raw.get("sell_quantity")
            or (sell_top or {}).get("quantity")
        )
        depth_available = bool(buy_top and sell_top)
        spread = (
            (ask - bid) if (bid is not None and ask is not None and ask > bid) else None
        )
        mid = (
            ((bid + ask) / 2.0)
            if (bid is not None and ask is not None and bid > 0 and ask > 0)
            else None
        )
        return {
            "bid": bid,
            "ask": ask,
            "best_bid": bid,
            "best_ask": ask,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "mid": mid,
            "spread": spread,
            "depth": depth,
            "depth_available": depth_available,
            "tradable_quote": bool(
                bid is not None and ask is not None and bid > 0 and ask > bid
            ),
            "bid_missing": not bool(bid and bid > 0),
            "ask_missing": not bool(ask and ask > 0),
            "bid_ask_source": (
                "ws_full"
                if depth_available
                else ("quote" if bid is not None or ask is not None else "missing")
            ),
        }

    def _volume_identity(
        self, symbol: str, raw: Mapping[str, Any]
    ) -> tuple[str, int | None, int, int]:
        canonical = self._canonical_symbol(symbol)
        token_raw = raw.get("instrument_token") or raw.get("token")
        try:
            token = (
                int(token_raw)
                if token_raw is not None
                else self._token_by_symbol.get(canonical)
            )
        except (TypeError, ValueError):
            token = self._token_by_symbol.get(canonical)
        subscription_generation = int(
            self._symbol_subscription_generation.get(
                canonical, self._subscription_generation
            )
        )
        restart_generation = int(getattr(self, "_ws_restart_generation", 0) or 0)
        return canonical, token, subscription_generation, restart_generation

    def _volume_source_timestamp(
        self, payload: Mapping[str, Any]
    ) -> pd.Timestamp | None:
        raw_ts = (
            payload.get("exchange_timestamp")
            or payload.get("timestamp")
            or payload.get("received_at")
        )
        if raw_ts is None:
            return None
        ts = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        if pd.isna(ts):
            return None
        return pd.Timestamp(ts)

    def _volume_sequence(self, payload: Mapping[str, Any]) -> int | None:
        for key in ("sequence", "tick_sequence", "exchange_sequence"):
            value = payload.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return None

    def _volume_reset_evidence(
        self,
        payload: Mapping[str, Any],
        incoming_ts: pd.Timestamp | None,
        previous_ts: pd.Timestamp | None,
    ) -> bool:
        if any(
            bool(payload.get(key))
            for key in (
                "counter_reset",
                "volume_counter_reset",
                "volume_delta_reset",
                "explicit_counter_reset",
            )
        ):
            return True
        if incoming_ts is not None and previous_ts is not None:
            return incoming_ts.date() > previous_ts.date()
        return False

    def _normalise_tick_volume_delta(
        self, symbol: str, raw: dict[str, Any]
    ) -> dict[str, Any]:
        """Convert broker cumulative daily volume into trusted per-tick interval delta.

        Semantics:
        - volume_traded_today / volume_traded / total_traded_volume: exchange cumulative daily volume.
        - cumulative_volume: raw cumulative alias; volume_cumulative: diagnostic only.
        - volume_delta / effective_volume_delta / volume: accepted tick-to-tick interval delta.
        - candle volume: sum of accepted effective deltas in the candle engine.
        """
        payload = dict(raw)
        cumulative_raw = next(
            (
                payload[key]
                for key in (
                    "volume_traded_today",
                    "volume_traded",
                    "total_traded_volume",
                    "cumulative_volume",
                )
                if payload.get(key) is not None
            ),
            None,
        )
        # REST /quote volume is the daily counter, even when a raw fallback
        # reaches the queued candle path without prior REST preparation.
        if (
            cumulative_raw is None
            and str(payload.get("source") or "").lower()
            in {"poll", "rest", "rest_poll", "fallback", "quote", "rest_quote"}
            and payload.get("volume_delta") is None
            and payload.get("effective_volume_delta") is None
        ):
            cumulative_raw = payload.get("volume")
        if cumulative_raw is None:
            if payload.get("volume_delta") is None:
                explicit_delta = payload.get("effective_volume_delta")
                if explicit_delta is not None:
                    payload["volume_delta"] = explicit_delta
                    payload["volume"] = explicit_delta
            return payload
        transition = {
            "state": "invalid",
            "accepted": False,
            "trusted": False,
            "reason": "invalid_cumulative",
            "symbol": self._canonical_symbol(symbol),
            "token": None,
            "generation": None,
            "previous_cumulative": None,
            "current_cumulative": None,
            "raw_delta": None,
            "effective_delta": 0.0,
        }
        try:
            cumulative = float(cumulative_raw)
        except (TypeError, ValueError):
            payload["volume_transition"] = transition
            payload["volume_delta"] = 0
            payload["effective_volume_delta"] = 0
            payload["volume"] = 0
            payload["volume_delta_untrusted"] = True
            return payload
        if not math.isfinite(cumulative) or cumulative < 0:
            payload["volume_transition"] = transition
            payload["volume_delta"] = 0
            payload["effective_volume_delta"] = 0
            payload["volume"] = 0
            payload["volume_delta_untrusted"] = True
            return payload
        identity = self._volume_identity(symbol, payload)
        canonical, token, subscription_generation, restart_generation = identity
        transition.update(
            {
                "symbol": canonical,
                "token": token,
                "generation": subscription_generation,
                "restart_generation": restart_generation,
                "current_cumulative": cumulative,
            }
        )
        previous_entry = self._volume_baseline_by_identity.get(identity)
        previous = (
            None if previous_entry is None else float(previous_entry["cumulative"])
        )
        incoming_ts = self._volume_source_timestamp(payload)
        incoming_sequence = self._volume_sequence(payload)
        previous_ts = None
        previous_sequence = None
        if previous_entry is not None:
            previous_ts = previous_entry.get("timestamp")
            if previous_ts is not None and not isinstance(previous_ts, pd.Timestamp):
                previous_ts = pd.to_datetime(previous_ts, utc=True, errors="coerce")
                if pd.isna(previous_ts):
                    previous_ts = None
                else:
                    previous_ts = pd.Timestamp(previous_ts)
            previous_sequence = previous_entry.get("sequence")
        raw_delta = None if previous is None else cumulative - previous
        transition["previous_cumulative"] = previous
        transition["raw_delta"] = raw_delta
        transition["timestamp"] = (
            None if incoming_ts is None else incoming_ts.isoformat()
        )
        transition["previous_timestamp"] = (
            None if previous_ts is None else previous_ts.isoformat()
        )
        transition["sequence"] = incoming_sequence
        transition["previous_sequence"] = previous_sequence
        effective_delta = 0.0
        state = "baseline_initialized"
        trusted = True
        accepted = False
        reason = "baseline_initialized"
        if previous_entry is None:
            self._volume_baseline_by_identity[identity] = {
                "cumulative": cumulative,
                "timestamp": incoming_ts,
                "sequence": incoming_sequence,
            }
        elif (
            incoming_sequence is not None
            and previous_sequence is not None
            and int(incoming_sequence) < int(previous_sequence)
        ) or (
            incoming_ts is not None
            and previous_ts is not None
            and incoming_ts < previous_ts
        ):
            state = "out_of_order"
            reason = "out_of_order_cumulative_tick"
            trusted = False
            accepted = False
        elif raw_delta is None:
            pass
        elif raw_delta == 0:
            state = "duplicate"
            reason = "duplicate_cumulative"
            # Zero-delta observations still advance the ordering watermark.
            # Missing metadata must not erase an already observed watermark.
            self._volume_baseline_by_identity[identity] = {
                "cumulative": cumulative,
                "timestamp": incoming_ts if incoming_ts is not None else previous_ts,
                "sequence": (
                    incoming_sequence
                    if incoming_sequence is not None
                    else previous_sequence
                ),
            }
        elif raw_delta < 0:
            rollback_abs = abs(raw_delta)
            reset_evidence = self._volume_reset_evidence(
                payload, incoming_ts, previous_ts
            )
            state = (
                "counter_reset"
                if reset_evidence and cumulative <= max(previous * 0.05, 1.0)
                else "counter_rollback"
            )
            reason = state
            payload["volume_delta_reset"] = state == "counter_reset"
            if state == "counter_reset":
                self._volume_baseline_by_identity[identity] = {
                    "cumulative": cumulative,
                    "timestamp": incoming_ts,
                    "sequence": incoming_sequence,
                }
            trusted = False
            transition["rollback_amount"] = rollback_abs
        else:
            # Kite publishes exchange volume as a cumulative total for the day.
            # Once symbol/token/generation identity and ordering are valid, any
            # positive increase is a legitimate interval delta between observed
            # snapshots. Do not impose an absolute per-packet ceiling: skipped,
            # coalesced, or bursty packets can make a valid delta arbitrarily
            # large. Rollbacks/out-of-order observations remain quarantined above.
            effective_delta = raw_delta
            accepted = True
            state = "accepted"
            reason = "accepted"
            self._volume_baseline_by_identity[identity] = {
                "cumulative": cumulative,
                "timestamp": incoming_ts,
                "sequence": incoming_sequence,
            }
        self._last_cumulative_volume_by_symbol[canonical] = float(
            self._volume_baseline_by_identity.get(identity, {"cumulative": cumulative})[
                "cumulative"
            ]
        )
        transition.update(
            {
                "state": state,
                "accepted": accepted,
                "trusted": trusted,
                "reason": reason,
                "effective_delta": effective_delta,
            }
        )
        payload["volume_cumulative"] = cumulative
        payload["cumulative_volume"] = cumulative
        payload["volume_raw_delta"] = raw_delta
        payload["volume_delta"] = effective_delta
        payload["effective_volume_delta"] = effective_delta
        payload["volume"] = effective_delta
        payload["volume_delta_untrusted"] = not trusted
        payload["volume_transition"] = transition
        return payload

    def _process_queued_tick(self, raw: dict[str, Any]) -> None:
        reserved_tick = raw
        tick_started = time.perf_counter()
        symbol_for_timing = str(raw.get("symbol") or "") or None
        source_for_timing = str(raw.get("source") or "ws")
        reservation_symbol: str | None = symbol_for_timing
        if not reservation_symbol:
            try:
                reservation_token = int(
                    raw.get("instrument_token") or raw.get("token") or 0
                )
            except (TypeError, ValueError):
                reservation_token = 0
            reservation_symbol = str(self._symbol_by_token.get(reservation_token) or "")
        if reservation_symbol:
            reservation_symbol = self._canonical_symbol(reservation_symbol)
        pending_tick_lock = getattr(self, "_pending_tick_lock", None)
        if pending_tick_lock is not None:
            with pending_tick_lock:
                setattr(
                    self,
                    "_candle_tick_inflight_symbol",
                    reservation_symbol or None,
                )
        try:
            stage_started = time.perf_counter()
            raw = self._normalize_ws_tick(raw)
            duration_ms = (time.perf_counter() - stage_started) * 1000.0
            self._record_tick_latency("normalize", duration_ms)
            if duration_ms >= 50.0:
                self._log_slow_tick_stage(
                    stage="normalize",
                    symbol=symbol_for_timing,
                    duration_ms=duration_ms,
                    source=source_for_timing,
                )
            if raw is None:
                return
            volume_delta_normalized = bool(raw.pop("_volume_delta_normalized", False))
            enqueued_mono = raw.get("_enqueued_monotonic")
            if isinstance(enqueued_mono, (int, float)):
                self._event_loop_lag_seconds = max(
                    0.0, time.monotonic() - float(enqueued_mono)
                )
            if not raw.get("symbol"):
                token = raw.get("instrument_token")
                if token is None:
                    return

                token_int = int(token)
                with self._lock:
                    symbol_from_map = self._symbol_by_token.get(token_int)

                if not symbol_from_map:
                    log_throttled(
                        self._logger,
                        f"unmapped_token_{token_int}",
                        "Unmapped token %s — tick dropped" % token_int,
                        interval_sec=30.0,
                        level=logging.WARNING,
                    )
                    return
                raw = {**raw, "symbol": symbol_from_map}
                raw = self._normalise_tick_volume_delta(
                    symbol_from_map or raw.get("symbol", ""), raw
                )
                volume_delta_normalized = True

            symbol = str(raw.get("symbol") or "")
            if symbol:
                symbol_for_timing = symbol
            if symbol and not volume_delta_normalized:
                raw = self._normalise_tick_volume_delta(symbol, raw)

            try:
                tick = validate_tick(raw)
            except DataIntegrityError as exc:
                self._logger.debug("Tick validation failed: %s — dropped", exc)
                return

            symbol = tick.symbol
            symbol_for_timing = symbol
            tick_ts = pd.to_datetime(tick.timestamp, utc=True, errors="coerce")
            if pd.isna(tick_ts):
                return

            quote_fields = self._extract_depth_quote_fields(raw)
            quote_snapshot = {
                key: quote_fields.get(key)
                for key in ("bid", "ask", "bid_qty", "ask_qty", "depth")
            }
            current_volume = raw.get("volume_traded_today") or raw.get("volume_traded")
            # FULL packets can change open interest without changing any trade
            # or book fields within the same exchange timestamp.
            quote_snapshot["oi"] = _coerce_int(raw.get("oi"))
            last_ts = self._last_tick_ts.get(symbol)
            if last_ts is not None:
                last_ts = pd.to_datetime(last_ts, utc=True, errors="coerce")
                if not pd.isna(last_ts) and tick_ts < last_ts:
                    self._logger.debug(
                        "MDM_TICK_DROPPED reason=older_timestamp symbol=%s ts=%s last=%s",
                        symbol,
                        tick_ts,
                        last_ts,
                    )
                    return

                if not pd.isna(last_ts) and tick_ts == last_ts:
                    last_snapshot = self._last_tick_snapshot.get(symbol, {})
                    same_price = float(last_snapshot.get("ltp", -1)) == float(tick.ltp)
                    same_volume = last_snapshot.get("volume") == current_volume
                    same_quote = last_snapshot.get("quote") == quote_snapshot

                    if same_price and same_volume and same_quote:
                        self._logger.debug(
                            "MDM_TICK_DROPPED reason=duplicate_tick symbol=%s ts=%s",
                            symbol,
                            tick_ts,
                        )
                        return

            stage_started = time.perf_counter()
            self._last_tick_snapshot[symbol] = {
                "ltp": tick.ltp,
                "volume": current_volume,
                "quote": quote_snapshot,
            }
            self._last_tick_ts[symbol] = tick_ts
            duration_ms = (time.perf_counter() - stage_started) * 1000.0
            if duration_ms >= 50.0:
                self._log_slow_tick_stage(
                    stage="cache_update",
                    symbol=symbol,
                    duration_ms=duration_ms,
                    source=source_for_timing,
                )
            engine = self.get_candle_engine(symbol)
            stage_started = time.perf_counter()
            off_session_candle = _should_skip_live_nifty_candle(
                symbol, tick_ts.to_pydatetime()
            )
            if off_session_candle:
                # A quote is still delivered to the market-data bus below.
                # Only a false after-hours minute candle is quarantined.
                candle = None
                log_throttled(
                    self._logger,
                    f"mdm_offsession_candle:{symbol}",
                    "MDM_CANDLE_INPUT_QUARANTINED symbol=%s timestamp=%s "
                    "reason=outside_exchange_session quote_delivery=preserved",
                    symbol,
                    tick_ts.isoformat(),
                    interval_sec=300.0,
                    level=logging.INFO,
                    extra={
                        "event": "MDM_CANDLE_INPUT_QUARANTINED",
                        "symbol": symbol,
                        "timestamp": tick_ts.isoformat(),
                        "reason": "outside_exchange_session",
                    },
                )
            else:
                candle = engine.on_tick(tick)
            duration_ms = (time.perf_counter() - stage_started) * 1000.0
            self._record_tick_latency("candle_engine_on_tick", duration_ms)
            if duration_ms >= 50.0:
                self._log_slow_tick_stage(
                    stage="candle_engine_on_tick",
                    symbol=symbol,
                    duration_ms=duration_ms,
                    source=source_for_timing,
                )
            # ── EMIT TICK: replaces bare _store_tick call ─────────────────────────
            # _emit_tick calls _store_tick internally AND dispatches to _subscribers.
            # Before this fix: DataHub.subscribe_ticks() callbacks (including
            # StrategyRunner's per-symbol callbacks) were registered in _subscribers
            # but NEVER called from the WS path — _store_tick only cached the tick.
            # _emit_tick is the correct call; it was defined but never invoked.
            raw_safe = to_json_safe(dict(raw))
            tick_safe = tick.to_dict()
            tick_dict = {**raw_safe, **tick_safe, **quote_fields}
            if "volume_delta" in raw_safe:
                tick_dict["volume_delta"] = raw_safe.get("volume_delta")
                tick_dict["volume"] = raw_safe.get("volume_delta")
            elif "volume" in raw_safe:
                tick_dict["volume"] = raw_safe.get("volume")
                tick_dict["volume_delta"] = raw_safe.get("volume")
            else:
                tick_dict["volume"] = tick_safe.get("volume", 0)
                tick_dict["volume_delta"] = tick_safe.get("volume", 0)
            if "volume_cumulative" in raw_safe:
                tick_dict["volume_cumulative"] = raw_safe.get("volume_cumulative")
            elif "volume_traded_today" in raw_safe:
                tick_dict["volume_cumulative"] = raw_safe.get("volume_traded_today")
            elif "volume_traded" in raw_safe:
                tick_dict["volume_cumulative"] = raw_safe.get("volume_traded")
            tick_dict["symbol"] = symbol
            # The validated tick timestamp was already parsed to UTC above.
            # Reusing it avoids a second Pandas datetime conversion on every
            # websocket tick while keeping the same canonical UTC timestamp.
            tick_dict["timestamp"] = tick_ts.isoformat()
            token_value = raw.get("instrument_token") or raw.get("token")
            if token_value is not None:
                tick_dict["instrument_token"] = token_value
            price_value = raw.get("last_price") or raw.get("ltp") or tick.ltp
            tick_dict["last_price"] = price_value
            tick_dict["ltp"] = tick.ltp
            tick_dict["source"] = raw.get("source") or "ws"
            tick_dict["timestamp_source"] = raw.get(
                "timestamp_source", tick_dict.get("timestamp_source")
            )
            tick_dict["source_timestamp_valid"] = raw.get(
                "source_timestamp_valid", tick_dict.get("source_timestamp_valid")
            )
            tick_dict["received_at"] = raw.get("received_at", time.time())
            if raw.get("exchange_timestamp") is not None:
                tick_dict["exchange_timestamp"] = raw.get("exchange_timestamp")
            if raw.get("depth") is not None:
                tick_dict["depth"] = raw.get("depth")

            # Structured Logging for tick received (Objective 6)
            try:
                self._logger.debug(
                    "TICK_RECEIVED",
                    extra={
                        "event": "tick_received",
                        "symbol": symbol,
                        "price": tick.ltp,
                        "source": "ws",
                        "token": token_value,
                    },
                )
            except Exception:
                pass

            normalized_live = self.normalize_live_tick(
                tick_dict, source=str(tick_dict.get("source") or "ws")
            )
            if normalized_live is None:
                return
            # Preserve a receipt identity only across an exact token/generation
            # match. A subscription rotation must never relabel old raw data.
            receipt = raw.get("_replay_raw_receipt")
            if (
                isinstance(receipt, dict)
                and receipt.get("symbol") == normalized_live.get("symbol")
                and receipt.get("token") == normalized_live.get("instrument_token")
                and receipt.get("generation")
                == normalized_live.get("_mdm_subscription_generation")
            ):
                normalized_live["_replay_raw_receipt"] = receipt
            stage_started = time.perf_counter()
            self._ingest_normalized_tick(normalized_live)
            duration_ms = (time.perf_counter() - stage_started) * 1000.0
            self._record_tick_latency("tick_publication", duration_ms)
            if duration_ms >= 50.0:
                self._log_slow_tick_stage(
                    stage="tick_publication",
                    symbol=symbol,
                    duration_ms=duration_ms,
                    source=str(normalized_live.get("source") or source_for_timing),
                )
            if bool(normalized_live.get("tradable_quote")):
                # Log only on first quote, state transitions, or periodic debug interval.
                # Routine per-tick proof logs are suppressed to avoid high-frequency spam.
                _proof_state = getattr(self, "_ws_quote_proof_state", None)
                if _proof_state is None:
                    self._ws_quote_proof_state: dict[str, dict] = {}
                    _proof_state = self._ws_quote_proof_state
                _prev = _proof_state.get(symbol, {})
                _cur_tradable = bool(normalized_live.get("tradable_quote"))
                _cur_depth = bool(normalized_live.get("depth_available"))
                _is_first = not _prev
                _tradable_transition = _cur_tradable and not _prev.get(
                    "tradable_quote", False
                )
                _depth_transition = _cur_depth and not _prev.get(
                    "depth_available", False
                )
                _proof_state[symbol] = {
                    "tradable_quote": _cur_tradable,
                    "depth_available": _cur_depth,
                }
                _should_emit_proof = (
                    _is_first or _tradable_transition or _depth_transition
                )
                if not _should_emit_proof and str(
                    os.getenv("LOG_QUOTE_PROOF_DEBUG", "false")
                ).lower() in {"1", "true", "yes"}:
                    _proof_interval = float(
                        os.getenv("LOG_QUOTE_PROOF_EVERY_SECONDS", "60") or "60"
                    )
                    _proof_throttle = getattr(self, "_ws_proof_throttle", None)
                    if _proof_throttle is None:
                        self._ws_proof_throttle: dict[str, float] = {}
                        _proof_throttle = self._ws_proof_throttle
                    import time as _t

                    _now_mono = _t.monotonic()
                    _last_proof = float(_proof_throttle.get(symbol, 0.0))
                    if _now_mono - _last_proof >= _proof_interval:
                        _proof_throttle[symbol] = _now_mono
                        _should_emit_proof = True
                if _should_emit_proof:
                    log_throttled_live(
                        self._logger,
                        logging.INFO,
                        "WS_FULL_QUOTE_PROOF",
                        f"WS_FULL_QUOTE_PROOF:{symbol}",
                        float(os.getenv("LOG_THROTTLE_WS_PROOF_SECONDS", "60") or "60"),
                        "WS_FULL_QUOTE_PROOF symbol=%s token=%s ltp=%s bid=%s ask=%s spread=%s depth_available=%s tradable_quote=%s",
                        symbol,
                        token_value,
                        normalized_live.get("ltp"),
                        normalized_live.get("bid"),
                        normalized_live.get("ask"),
                        normalized_live.get("spread"),
                        normalized_live.get("depth_available"),
                        normalized_live.get("tradable_quote"),
                        extra={"event": "WS_FULL_QUOTE_PROOF", "symbol": symbol},
                    )
            if candle:
                bar = {
                    "symbol": symbol,
                    "timestamp": (
                        candle["timestamp"]
                        if isinstance(candle, dict)
                        else candle.timestamp
                    ),
                    "open": float(
                        candle["open"] if isinstance(candle, dict) else candle.open
                    ),
                    "high": float(
                        candle["high"] if isinstance(candle, dict) else candle.high
                    ),
                    "low": float(
                        candle["low"] if isinstance(candle, dict) else candle.low
                    ),
                    "close": float(
                        candle["close"] if isinstance(candle, dict) else candle.close
                    ),
                    "volume": int(
                        float(
                            (
                                candle.get("volume", 0)
                                if isinstance(candle, dict)
                                else getattr(candle, "volume", 0)
                            )
                            or 0
                        )
                    ),
                    "source": "ws_candle",
                }
                stage_started = time.perf_counter()
                self._refresh_candle_projection(symbol, live_append=True)
                duration_ms = (time.perf_counter() - stage_started) * 1000.0
                self._record_tick_latency("bar_projection", duration_ms)
                if duration_ms >= 50.0:
                    self._log_slow_tick_stage(
                        stage="bar_projection",
                        symbol=symbol,
                        duration_ms=duration_ms,
                        source=source_for_timing,
                    )
                self._publish_closed_bar(bar)
                verbose_candles = str(
                    os.getenv("LOG_VERBOSE_CANDLES", "false")
                ).strip().lower() in {"1", "true", "yes", "y", "on"}
                self._logger.log(
                    logging.INFO if verbose_candles else logging.DEBUG,
                    "LIVE_CANDLE_CLOSED symbol=%s source=ws_candle close=%s",
                    symbol,
                    bar["close"],
                )

            # ── PIPELINE SYNC (closed bars only) ─────────────────────────────────
            # MDM is the single runtime candle builder. The deterministic pipeline
            # store is populated from MDM's CLOSED bars via _publish_closed_bar →
            # _push_bar_to_pipeline, so pipeline.candles_ready()/get_candles()
            # reflect exactly the same candles as MDM. The former per-tick feed
            # here made the pipeline a second live candle builder fed from two
            # racing paths (MDM consumer + runner), causing out-of-order drops
            # and readiness flapping.

        finally:
            try:
                tick_duration_ms = (time.perf_counter() - tick_started) * 1000.0
                self._record_tick_latency("one_tick", tick_duration_ms)
                if tick_duration_ms >= 100.0:
                    self._log_slow_tick_stage(
                        stage="one_tick",
                        symbol=symbol_for_timing,
                        duration_ms=tick_duration_ms,
                        source=source_for_timing,
                    )
            finally:
                if pending_tick_lock is not None:
                    with pending_tick_lock:
                        if (
                            getattr(self, "_candle_tick_inflight_symbol", None)
                            == reservation_symbol
                        ):
                            setattr(self, "_candle_tick_inflight_symbol", None)
                        self._release_popped_candle_tick_locked(reserved_tick)

    def get_candle_engine(self, symbol: str) -> CandleEngine:
        """Return the authoritative CandleEngine for a canonicalized symbol."""
        return self._get_engine(symbol)

    def _get_engine(self, symbol: str) -> CandleEngine:
        """Return or create the authoritative candle engine for symbol, safely."""
        normalized = self._bar_symbol_key(self._canonical_symbol(symbol))
        with self._lock:
            if not hasattr(self, "_engines"):
                self._engines = {}
            engine = self._engines.get(normalized)
            if engine is None:
                engine = CandleEngine(symbol=normalized)
                self._engines[normalized] = engine
            return engine

    def _set_symbol_token_mapping(
        self, symbol: str, token: int, *, source: str
    ) -> None:
        normalized = self._canonical_symbol(symbol)
        token_int = int(token)
        old_token = self._token_by_symbol.get(normalized)
        old_symbol = self._symbol_by_token.get(token_int)
        if old_token is not None and old_token != token_int:
            self._symbol_by_token.pop(old_token, None)
            self._token_to_symbol.pop(old_token, None)
        if old_symbol is not None and old_symbol != normalized:
            self._token_by_symbol.pop(old_symbol, None)
            self._symbol_to_token.pop(old_symbol, None)
        self._token_by_symbol[normalized] = token_int
        self._symbol_by_token[token_int] = normalized
        self._symbol_to_token[normalized] = token_int
        self._token_to_symbol[token_int] = normalized

    def _remove_symbol_token_mapping(
        self,
        *,
        symbol: str | None = None,
        token: int | None = None,
        reason: str,
        protected_symbols: Iterable[str] | None = None,
    ) -> None:
        normalized = self._canonical_symbol(symbol) if symbol else None
        token_int = int(token) if token is not None else None
        if normalized is not None and token_int is None:
            token_int = self._token_by_symbol.get(
                normalized
            ) or self._symbol_to_token.get(normalized)
        if token_int is not None and normalized is None:
            normalized = self._symbol_by_token.get(
                token_int
            ) or self._token_to_symbol.get(token_int)
        if normalized is not None:
            normalized = self._canonical_symbol(normalized)
        if protected_symbols is None:
            external, protection_complete = self._external_protected_symbols()
            if not protection_complete:
                return
        else:
            external = set(protected_symbols)
        protected = self._protected_live_symbols_locked(external)
        if normalized is not None and normalized in protected:
            canonical_token = self._current_symbol_token_locked(normalized)
            if token_int is None or canonical_token in (None, token_int):
                self._logger.warning(
                    "PROTECTED_TOKEN_MAPPING_PRESERVED symbol=%s token=%s reason=%s",
                    normalized,
                    token_int,
                    reason,
                    extra={
                        "event": "PROTECTED_TOKEN_MAPPING_PRESERVED",
                        "symbol": normalized,
                        "token": token_int,
                        "reason": reason,
                    },
                )
                return
            # Allow removing a stale non-canonical reverse token only.
            self._symbol_by_token.pop(token_int, None)
            self._token_to_symbol.pop(token_int, None)
            return
        if normalized is not None and normalized not in self._required_live_symbols():
            self._active_subscribed_symbols.discard(normalized)
            self._tracked_symbols.discard(normalized)
            self._suspended_context_symbols.discard(normalized)
            self._suspended_context_symbol_until.pop(normalized, None)
            self._symbols_with_tick.discard(normalized)
            self._last_valid_live_tick_mono.pop(normalized, None)
            self._live_ws_receipts_60s.pop(normalized, None)
            self._symbol_first_tick_generation.pop(normalized, None)
            self._required_symbol_since_mono.pop(normalized, None)
        if normalized is not None:
            self._token_by_symbol.pop(normalized, None)
            self._symbol_to_token.pop(normalized, None)
        if token_int is not None:
            self._symbol_by_token.pop(token_int, None)
            self._token_to_symbol.pop(token_int, None)

    def seed_symbol_tokens(
        self, token_by_symbol: Mapping[str, int], *, source: str = "instrument_manager"
    ) -> None:
        if not token_by_symbol:
            self._logger.warning(
                "MDM_SYMBOL_TOKENS_SEED_SKIPPED source=%s reason=empty_mapping", source
            )
            return
        count = 0
        with self._lock:
            for sym, tok in token_by_symbol.items():
                try:
                    if int(tok) > 0:
                        self._set_symbol_token_mapping(
                            str(sym), int(tok), source=source
                        )
                        count += 1
                except (TypeError, ValueError, RuntimeError):
                    continue
        self._logger.info(
            "MDM_SYMBOL_TOKENS_SEEDED source=%s count=%d",
            source,
            count,
            extra={
                "event": "MDM_SYMBOL_TOKENS_SEEDED",
                "source": source,
                "count": count,
            },
        )

    def _seed_mapping(self, symbol: str, token: int | None) -> None:
        if token is None:
            return
        try:
            token_int = int(token)
        except (TypeError, ValueError):
            return
        self.register_symbol(symbol, token_int)

    def register_symbol(self, symbol: str, token: int) -> None:
        """Args: symbol/token; Returns: none; Raises: RuntimeError on bad data."""

        normalized_symbol = self._canonical_symbol(symbol)
        token_int = int(token)
        with self._lock:
            if self._token_by_symbol.get(normalized_symbol) == token_int:
                return
            self._set_symbol_token_mapping(
                normalized_symbol, token_int, source="register_symbol"
            )
        try:
            if self._resolver is not None and hasattr(self._resolver, "register"):
                self._resolver.register(normalized_symbol, token_int)
            datahub = getattr(self, "_datahub", None)
            if datahub is not None:
                if hasattr(datahub, "register_local_symbol"):
                    datahub.register_local_symbol(normalized_symbol, token_int)
                elif hasattr(datahub, "register_symbol"):
                    datahub.register_symbol(normalized_symbol, token_int)
            if normalized_symbol == "NSE:NIFTY":
                self._logger.info(
                    "SPOT_TOKEN_RESOLVED symbol=%s token=%s",
                    normalized_symbol,
                    token_int,
                    extra={
                        "event": "SPOT_TOKEN_RESOLVED",
                        "symbol": normalized_symbol,
                        "token": token_int,
                    },
                )
        except Exception as exc:  # noqa: BLE001
            self._logger.debug("Resolver/DataHub sync skipped: %s", exc, exc_info=exc)

    def ws_status_snapshot(self) -> dict[str, Any]:
        """Return websocket runtime status. Args: none. Returns: status map. Raises: none."""

        ws = self._ws
        if ws is not None and hasattr(ws, "status_snapshot"):
            try:
                return dict(ws.status_snapshot())
            except Exception:
                self._logger.debug("ws.status_snapshot failed", exc_info=True)
        return {
            "running": False,
            "connected": bool(getattr(self, "_ws_connected", False)),
            "state": "disconnected",
            "tokens": 0,
            "connect_task_alive": False,
            "watchdog_task_alive": False,
            "last_tick_age_s": None,
            "last_pong_age_s": None,
            "circuit_open": False,
        }

    def _store_tick(self, symbol: str, tick: dict[str, Any]) -> bool:
        """Persist a current authoritative tick; return whether it was accepted."""

        tick.setdefault("received_at", time.time())
        wallclock = self._tick_wallclock(tick) or time.time()

        # 🔥 PRODUCTION FIX — enforce canonical key
        symbol = self._canonical_symbol(symbol)

        cached_tick = dict(tick)
        token_value = cached_tick.get("instrument_token") or cached_tick.get("token")
        token_int = int(token_value) if token_value is not None else None
        now_wall = time.time()
        original_receipt = self._tick_wallclock(cached_tick) or now_wall
        received_at = min(original_receipt, now_wall)
        event_at = self._tick_event_wallclock(cached_tick)
        with self._lock:
            generation = cached_tick.get("_mdm_subscription_generation")
            if (
                generation is not None
                and generation != self._generation_for_raw_ingress(symbol, token_int)
            ):
                return False
            current_tick = self._latest_ticks.get(symbol)
            if current_tick is not None and not self._should_replace_cached_tick(
                symbol, current_tick, cached_tick, now_wall=now_wall
            ):
                if hasattr(self, "_candle_metrics"):
                    self._candle_metrics["tick_cache_authority_reject_total"] += 1
                self._logger.debug(
                    "TICK_CACHE_WRITE_REJECTED",
                    extra={
                        "event": "tick_cache_write_rejected",
                        "symbol": symbol,
                        "current_source": current_tick.get("source"),
                        "incoming_source": cached_tick.get("source"),
                    },
                )
                return False
            if token_int is not None:
                self._set_symbol_token_mapping(symbol, token_int, source="store_tick")
            self._latest_ticks[symbol] = cached_tick
            self._tick_cache[symbol] = cached_tick
            self._last_tick_time[symbol] = received_at
            if "ltp" not in cached_tick or cached_tick.get("timestamp") is None:
                self._logger.debug(
                    "Condition met: mdm_history_append_rejected",
                    extra={"event": "mdm_history_append_rejected", "symbol": symbol},
                )
                return True
            self._raw_tick_history[symbol].append(cached_tick)
            self._ticks_received_per_symbol[symbol] += 1
            self._symbols_with_tick.add(symbol)
            self._last_tick_wallclock[symbol] = received_at
            accepted_at_ms = received_at * 1000.0
            if (
                event_at is not None
                and 0.0 < event_at <= now_wall
                and 0.0 < original_receipt <= now_wall
                and quote_timestamp_quality_allows_hard_readiness(cached_tick)
            ):
                with self._authoritative_tick_lock:
                    self.last_tick_time = max(
                        self.last_tick_time, min(event_at, received_at)
                    )
            self._last_quote_ts_ms[symbol] = accepted_at_ms
            bid = _coerce_float(cached_tick.get("bid"))
            ask = _coerce_float(cached_tick.get("ask"))
            if (
                bid is not None
                and ask is not None
                and 0 < bid <= ask
                and hasattr(self, "_last_mid")
            ):
                self._last_mid[symbol] = ((bid + ask) / 2.0, accepted_at_ms)
        staleness_seconds = 0.0
        try:
            staleness_seconds = max(time.time() - float(wallclock), 0.0)
        except Exception:  # pragma: no cover - defensive fallback
            staleness_seconds = 0.0
        try:
            METRICS.observe_tick(
                symbol=symbol,
                latency_seconds=None,
                staleness_seconds=staleness_seconds,
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in MarketDataManager._store_tick: %s",
                exc,
                extra={
                    "event": "market_data_staleness_metric_error",
                    "symbol": symbol,
                },
            )
        return True

    @staticmethod
    def _tick_event_wallclock(tick: Mapping[str, Any]) -> float | None:
        """Return the market-event timestamp used to reject out-of-order writes."""

        for key in (
            "exchange_timestamp",
            "last_trade_time",
            "broker_timestamp",
            "timestamp",
            "timestamp_ms",
            "received_at",
        ):
            parsed = MarketDataManager._parse_wallclock(tick.get(key))
            if parsed is not None:
                return parsed
        return None

    @staticmethod
    def _is_full_websocket_quote(tick: Mapping[str, Any]) -> bool:
        source = str(tick.get("source") or "").strip().lower()
        websocket_source = source in {"ws", "ws_full", "full", "websocket"}
        depth = tick.get("depth")
        full_quote = bool(
            isinstance(depth, Mapping)
            and isinstance(depth.get("buy"), (list, tuple))
            and depth.get("buy")
            and isinstance(depth.get("sell"), (list, tuple))
            and depth.get("sell")
        )
        return websocket_source and full_quote

    @staticmethod
    def _is_rest_tick(tick: Mapping[str, Any]) -> bool:
        return str(tick.get("source") or "").strip().lower() in {
            "poll",
            "rest",
            "rest_poll",
            "fallback",
            "quote",
            "rest_quote",
            "rest_ltp",
            "ltp",
        }

    def _should_replace_cached_tick(
        self,
        symbol: str,
        current: Mapping[str, Any],
        incoming: Mapping[str, Any],
        *,
        now_wall: float,
    ) -> bool:
        """Enforce timestamp and transport authority at the canonical cache writer."""

        current_event = self._tick_event_wallclock(current)
        incoming_event = self._tick_event_wallclock(incoming)
        current_proven = quote_timestamp_quality_allows_hard_readiness(dict(current))
        incoming_proven = quote_timestamp_quality_allows_hard_readiness(dict(incoming))
        # A synthetic/receipt-only cache time cannot order real market events.
        # Preserve chronology when both observations have market-time proof.
        if (
            current_event is not None
            and incoming_event is not None
            and incoming_event < current_event
            and (current_proven or not incoming_proven)
        ):
            return False
        incoming_degraded = (
            not self._is_full_websocket_quote(incoming) or not incoming_proven
        )
        if (
            current_proven
            and incoming_degraded
            and self._is_full_websocket_quote(current)
        ):
            current_received = self._tick_wallclock(current)
            if current_received is not None and current_event is not None:
                threshold = self._ltp_stale_threshold_for_symbol(symbol)
                arrival_fresh = 0 <= now_wall - current_received <= threshold
                event_fresh = 0 <= now_wall - current_event <= threshold
                if arrival_fresh and event_fresh:
                    return False
        return True

    async def _publish_tick_message_with_priority(
        self, bus: Any, msg: Message, *, symbol: str, priority: int, bucket: str
    ) -> None:
        """Publish tick message while protecting high-priority symbols from queue pressure."""
        queues = getattr(bus, "queues", None)
        queue = queues.get(MessageType.TICK) if isinstance(queues, Mapping) else None
        if queue is None:
            await bus.publish(msg)
            return
        if priority == 0:
            self._log_open_position_priority_if_needed(symbol)
        try:
            queue.put_nowait(msg)
            self._bus_priority_counts[bucket] += 1
            return
        except asyncio.QueueFull:
            pass

        if priority >= 2:
            self._bus_latest_coalesced_ticks[symbol] = dict(msg.data or {})
            self._bus_backpressure_coalesced_by_priority[bucket] += 1
            self._bus_backpressure_drops_by_priority[bucket] += 1
            self._emit_priority_summaries_if_due()
            return

        retained: list[Message] = []
        removed = False
        removed_reason = ""
        removed_bucket = ""
        removed_symbol = ""
        try:
            while True:
                existing = queue.get_nowait()
                self._mark_queue_item_done(queue)
                existing_symbol = str(
                    (getattr(existing, "data", {}) or {}).get("symbol") or "UNKNOWN"
                )
                existing_priority, existing_bucket = self._tick_priority(
                    existing_symbol
                )
                if not removed and existing_priority > priority:
                    removed = True
                    removed_reason = "drop_lower_priority"
                    removed_bucket = existing_bucket
                    removed_symbol = existing_symbol
                    continue
                if (
                    not removed
                    and existing_symbol == symbol
                    and existing_priority >= priority
                ):
                    removed = True
                    removed_reason = "coalesce_same_symbol"
                    removed_bucket = existing_bucket
                    removed_symbol = existing_symbol
                    continue
                retained.append(existing)
        except asyncio.QueueEmpty:
            pass
        for item in retained:
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                break
        if removed:
            if removed_reason == "coalesce_same_symbol":
                self._bus_backpressure_coalesced_by_priority[
                    removed_bucket or bucket
                ] += 1
            else:
                self._bus_backpressure_drops_by_priority[removed_bucket or bucket] += 1
        elif priority == 0:
            try:
                removed = queue.get_nowait()
                self._mark_queue_item_done(queue)
                removed_symbol = str(
                    (getattr(removed, "data", {}) or {}).get("symbol") or "UNKNOWN"
                )
                self._bus_backpressure_drops_by_priority["open_position"] += 1
                self._logger.critical(
                    "MDM_OPEN_POSITION_TICK_FORCED_DROP dropped_symbol=%s incoming_symbol=%s",
                    removed_symbol,
                    symbol,
                    extra={
                        "event": "MDM_OPEN_POSITION_TICK_FORCED_DROP",
                        "dropped_symbol": removed_symbol,
                        "incoming_symbol": symbol,
                    },
                )
            except asyncio.QueueEmpty:
                pass
        else:
            self._bus_latest_coalesced_ticks[symbol] = dict(msg.data or {})
            self._bus_backpressure_coalesced_by_priority[bucket] += 1
            self._bus_backpressure_drops_by_priority[bucket] += 1
            self._emit_priority_summaries_if_due()
            return
        try:
            queue.put_nowait(msg)
            self._bus_priority_counts[bucket] += 1
        except asyncio.QueueFull:
            self._bus_latest_coalesced_ticks[symbol] = dict(msg.data or {})
            self._bus_backpressure_coalesced_by_priority[bucket] += 1
            self._bus_backpressure_drops_by_priority[bucket] += 1
        self._emit_priority_summaries_if_due()

    def _publish_tick_to_bus_safe(self, tick: dict[str, Any]) -> None:
        """Publish a normalized tick to MessageBus without ever crashing MDM."""
        bus = getattr(self, "bus", None) or getattr(self, "_tick_bus", None)
        if bus is None or not self._bus_is_running():
            return
        loop = (
            getattr(self, "_main_loop", None)
            or getattr(self, "_event_loop", None)
            or getattr(self, "event_loop", None)
        )
        if loop is None or loop.is_closed():
            log_throttled(
                self._logger,
                "mdm_bus_publish_skipped_loop_unavailable",
                "MDM_BUS_PUBLISH_SKIPPED reason=loop_unavailable symbol=%s"
                % tick.get("symbol"),
                interval_sec=30.0,
                level=logging.WARNING,
            )
            return
        payload = to_json_safe(dict(tick))
        ts = pd.to_datetime(payload.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(ts) or getattr(ts, "year", 1970) < 2020:
            ts = pd.Timestamp.utcnow()
        payload["timestamp"] = pd.Timestamp(ts).isoformat()
        payload["timestamp_ms"] = float(pd.Timestamp(ts).timestamp() * 1000.0)
        payload["received_at"] = float(payload.get("received_at") or time.time())
        try:
            msg = Message(
                type=MessageType.TICK,
                data=payload,
                source="market_data_manager",
                timestamp=time.time(),
            )
            _symbol = str(payload.get("symbol") or tick.get("symbol") or "UNKNOWN")
            _priority, _bucket = self._tick_priority(_symbol)
            future = asyncio.run_coroutine_threadsafe(
                self._publish_tick_message_with_priority(
                    bus, msg, symbol=_symbol, priority=_priority, bucket=_bucket
                ),
                loop,
            )
            self._emit_priority_summaries_if_due()

            def _done(fut: Any) -> None:
                try:
                    fut.result()
                except Exception as exc:
                    _bp_sym = tick.get("symbol") or "UNKNOWN"
                    _bp_counts = getattr(self, "_bus_backpressure_counts", None)
                    if _bp_counts is None:
                        self._bus_backpressure_counts: dict[str, int] = {}
                        _bp_counts = self._bus_backpressure_counts
                    _bp_counts[_bp_sym] = _bp_counts.get(_bp_sym, 0) + 1
                    _bp_priority, _bp_bucket = self._tick_priority(str(_bp_sym))
                    self._bus_backpressure_drops_by_priority[_bp_bucket] += 1
                    log_throttled(
                        self._logger,
                        "mdm_bus_publish_failed",
                        "MDM_BUS_PUBLISH_FAILED symbol=%s error=%r" % (_bp_sym, exc),
                        interval_sec=10.0,
                        level=logging.ERROR,
                    )
                    # Emit per-symbol backpressure once; then summarize every 30s.
                    log_throttled(
                        self._logger,
                        f"mdm_bus_backpressure:{_bp_sym}",
                        "MDM_BUS_BACKPRESSURE symbol=%s dropped_ticks=1 coalesced_ticks=1 latest_cache_updated=True"
                        % _bp_sym,
                        interval_sec=30.0,
                        level=logging.WARNING,
                    )
                    # Manual 30s window so counts reset after each summary — the
                    # summary reports the active window, not cumulative-since-startup.
                    _now_bp = time.monotonic()
                    _last_bp_summary = getattr(self, "_last_bus_bp_summary_ts", 0.0)
                    if _now_bp - _last_bp_summary >= 30.0:
                        self._last_bus_bp_summary_ts = _now_bp
                        self._logger.warning(
                            "MDM_BUS_BACKPRESSURE_SUMMARY dropped_ticks=%d symbols=%d",
                            sum(_bp_counts.values()),
                            len(_bp_counts),
                        )
                        _bp_counts.clear()

            future.add_done_callback(_done)
        except Exception as exc:
            log_throttled(
                self._logger,
                "mdm_bus_publish_submit_failed",
                "MDM_BUS_PUBLISH_SUBMIT_FAILED symbol=%s error=%r"
                % (tick.get("symbol"), exc),
                interval_sec=10.0,
                level=logging.ERROR,
            )

    def _bus_is_running(self) -> bool:
        """Check message bus running status safely. Args: none. Returns: bool. Raises: none."""
        bus = getattr(self, "bus", None) or getattr(self, "_tick_bus", None)
        if bus is None:
            return False
        running_attr = getattr(bus, "running", None)
        if isinstance(running_attr, bool):
            return running_attr
        if callable(running_attr):
            try:
                return bool(running_attr())
            except Exception:
                return False
        is_running_method = getattr(bus, "is_running", None)
        if callable(is_running_method):
            try:
                return bool(is_running_method())
            except Exception:
                return False
        return bool(getattr(bus, "_running", False))

    def _dispatch_awaitable_callback_result(
        self,
        result: Any,
        *,
        symbol: str,
        callback: Any,
    ) -> None:
        """Schedule awaitable callback results. Args: result/symbol/callback. Returns: none. Raises: none."""
        if result is None or not inspect.isawaitable(result):
            return

        async def _await_result(awaitable: Any) -> None:
            try:
                await awaitable
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log_throttled(
                    self._logger,
                    f"tick_async_callback_failed_{symbol}",
                    "Async tick callback failed symbol=%s callback=%s error=%r"
                    % (symbol, getattr(callback, "__qualname__", repr(callback)), exc),
                    interval_sec=10.0,
                    level=logging.ERROR,
                    exc_info=True,
                )

        loop = getattr(self, "_main_loop", None) or getattr(self, "_event_loop", None)
        if loop is not None and loop.is_running():
            try:
                if loop is asyncio.get_running_loop():
                    loop.create_task(_await_result(result))
                else:
                    asyncio.run_coroutine_threadsafe(_await_result(result), loop)
                return
            except RuntimeError:
                pass

        try:
            running_loop = asyncio.get_running_loop()
            running_loop.create_task(_await_result(result))
            return
        except RuntimeError:
            log_throttled(
                self._logger,
                f"tick_async_callback_dropped_{symbol}",
                "Async tick callback dropped symbol=%s reason=no_running_loop callback=%s"
                % (symbol, getattr(callback, "__qualname__", repr(callback))),
                interval_sec=10.0,
                level=logging.WARNING,
            )

    def _is_selected_option_tick_symbol(self, symbol: str) -> bool:
        """Return whether *symbol* is the active selected CE or PE."""
        candidates: set[str] = set()
        for attr in (
            "_selected_ce_symbol",
            "_selected_pe_symbol",
            "selected_ce_symbol",
            "selected_pe_symbol",
        ):
            value = getattr(self, attr, None)
            if value:
                candidates.add(str(value))
        basket = getattr(self, "_active_contract_basket", None) or getattr(
            self, "_active_basket", None
        )
        if basket is not None:
            for key in ("selected_ce", "selected_pe"):
                try:
                    value = self._basket_value(basket, key, None)
                except Exception:
                    value = None
                if value:
                    candidates.add(str(value))
        if not candidates:
            return False
        try:
            canonical = self._canonical_symbol(symbol)
        except Exception:
            canonical = str(symbol or "")
        normalized_candidates = set()
        for item in candidates:
            try:
                normalized_candidates.add(self._canonical_symbol(item))
            except Exception:
                normalized_candidates.add(str(item))
        return canonical in normalized_candidates or str(symbol) in candidates

    def _ingest_normalized_tick(self, tick: Mapping[str, Any]) -> None:
        """Ingest one canonical live tick. Args: tick; Returns: none; Raises: none."""
        symbol = str(tick["symbol"])
        source = str(tick.get("source") or "unknown").lower()
        tick_payload = dict(tick)
        self._emit_tick(symbol, tick_payload, source=source)

    def _capture_replay_tick(self, tick: Mapping[str, Any]) -> None:
        """Archive exactly delivered observations without changing market quality."""
        provider = getattr(self, "replay_metadata_provider", None)
        if (
            provider is None
            or os.getenv("REPLAY_CAPTURE_ENABLED", "true").lower() != "true"
        ):
            return
        with self._replay_capture_lock:
            try:
                from nifty_scalper_bot.config.paths import get_data_dir
                from nifty_scalper_bot.storage.replay_archive import ReplayArchive

                now = datetime.now(timezone.utc)
                # Post-close quote refreshes must not mutate the session tape
                # while postmarket analysis is reading it. This is a capture-only
                # boundary; tick delivery and protective management are unchanged.
                if get_market_session_state(now) not in {"preopen", "open"}:
                    return
                if self._replay_archive is None:
                    # Buffer bursts without blocking the live tick path. The
                    # session ceiling is bounded/configurable; exceeding it
                    # invalidates evidence rather than silently truncating it.
                    def _bounded_int(
                        name: str, default: int, low: int, high: int
                    ) -> int:
                        try:
                            value = int(os.getenv(name, str(default)))
                            return max(low, min(high, value))
                        except (ValueError, TypeError):
                            return default

                    capacity = _bounded_int(
                        "REPLAY_CAPTURE_QUEUE_CAPACITY", 16384, 1024, 65536
                    )
                    max_mb = _bounded_int(
                        "REPLAY_CAPTURE_MAX_SESSION_MB",
                        DEFAULT_REPLAY_CAPTURE_MAX_SESSION_MB,
                        128,
                        2048,
                    )
                    self._replay_archive = ReplayArchive(
                        get_data_dir() / "replay_archive",
                        capacity=capacity,
                        max_session_bytes=max_mb * 1024 * 1024,
                        upstream_provider=lambda: {
                            "raw_ws_receipts": int(self._raw_ws_receipts_total),
                            "submitted": int(self._tick_submitted_total),
                            "processed": int(self._tick_processed_total),
                            "dropped": int(self._tick_dropped_total),
                            "coalesced": int(self._tick_coalesced_total),
                            "legacy_queue_dropped": int(self._tick_queue_dropped),
                            **{
                                "coalesced_priority:"
                                + bucket: int(
                                    self._tick_coalesced_by_priority.get(bucket, 0)
                                )
                                for bucket in (
                                    "open_position",
                                    "selected_option",
                                    "spot_future_context",
                                    "near_atm",
                                    "context_or_far",
                                    "protected",
                                )
                            },
                        },
                    )
                basket = getattr(self, "_active_contract_basket", None)
                # Capture each basket and its latest accepted history revision.
                # Read the revision before copying so a concurrent import
                # causes a refresh on the next tick, not a lost invalidation.
                history_revision = getattr(self, "_replay_history_revision", 0)
                generation_revision = self._subscription_generation
                raw_version = (
                    basket.get("basket_version") or basket.get("version")
                    if isinstance(basket, Mapping)
                    else getattr(basket, "basket_version", None)
                    or getattr(basket, "version", None)
                )
                if isinstance(raw_version, (str, int, float)) and raw_version:
                    fast_key = (
                        now.astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat(),
                        str(raw_version),
                        history_revision,
                        generation_revision,
                    )
                    if fast_key == self._replay_snapshot_key:
                        self._replay_archive.record("tick", tick, now)
                        return
                basket_payload = to_json_safe(basket) if basket is not None else {}
                if not isinstance(basket_payload, dict) or not basket_payload:
                    return
                key = (
                    now.astimezone(ZoneInfo("Asia/Kolkata")).date().isoformat(),
                    str(
                        basket_payload.get("basket_version")
                        or basket_payload.get("version")
                        or basket_payload
                    ),
                    history_revision,
                    generation_revision,
                )
                if key != self._replay_snapshot_key:
                    metadata = provider()
                    # Record the authoritative token-bound generation, not
                    # an inference from a quote or the global counter alone.
                    with self._lock:
                        subscription_generations = {
                            sym: [token, generation]
                            for sym, (token, generation) in (
                                self._symbol_token_generation.items()
                            )
                            if token in self._desired_tokens
                            and self._current_symbol_token_locked(sym) == token
                        }
                    symbols = list((basket_payload.get("token_by_symbol") or {}).keys())
                    symbols += list(basket_payload.get("option_symbols") or [])
                    symbols += list(basket_payload.get("all_symbols") or [])
                    symbols += [
                        "NSE:NIFTY",
                        str(basket_payload.get("futures_symbol") or ""),
                        str(basket_payload.get("selected_ce") or ""),
                        str(basket_payload.get("selected_pe") or ""),
                    ]
                    history = {
                        sym: self.get_ohlc_bars(sym, limit=500)
                        for sym in dict.fromkeys(
                            shared_canonical_symbol(item) for item in symbols if item
                        )
                        if sym
                    }
                    self._replay_archive.record(
                        "snapshot",
                        {
                            **metadata,
                            "basket": basket_payload,
                            "history": history,
                            "subscription_generations": subscription_generations,
                        },
                        now,
                    )
                    self._replay_snapshot_key = key
                self._replay_archive.record("tick", tick, now)
            except Exception as exc:  # noqa: BLE001 - archive cannot break trading
                log_throttled(
                    self._logger,
                    "replay_capture_failed",
                    "REPLAY_CAPTURE_FAILED error_type=%s",
                    type(exc).__name__,
                    interval_sec=60.0,
                    level=logging.WARNING,
                )

    def _emit_tick(self, symbol: str, tick: dict[str, Any], *, source: str) -> None:
        source = str(source or "unknown").lower()
        tick.pop("_volume_delta_normalized", None)
        raw_receipt = tick.pop("_replay_raw_receipt", None)
        accepted_current_generation_tick = False
        if source == "ws":
            now_mono = time.monotonic()
            self._last_ws_tick_mono = now_mono
            canonical_symbol = self._canonical_symbol(symbol)
            token_value = tick.get("instrument_token") or tick.get("token")
            try:
                token_int = int(token_value) if token_value is not None else None
            except (TypeError, ValueError):
                token_int = None
            with self._lock:
                generation = tick.get("_mdm_subscription_generation")
                if (
                    generation is not None
                    and generation
                    != self._generation_for_raw_ingress(canonical_symbol, token_int)
                ):
                    return
                current_token = self._current_symbol_token_locked(canonical_symbol)
                token_expected = (
                    token_int is not None and token_int in self._desired_tokens
                )
                requires_token_bound_generation = canonical_symbol.startswith(
                    "NFO:"
                ) and canonical_symbol.endswith(("CE", "PE", "FUT"))
                if requires_token_bound_generation and (
                    token_int is None
                    or token_int != current_token
                    or not token_expected
                ):
                    # An unsubscribed basket token can briefly deliver while
                    # KiteTicker processes the unsubscribe. Preserve rejection
                    # but do not classify that normal race as a feed failure.
                    retired = bool(
                        token_int is not None
                        and token_int == current_token
                        and not token_expected
                    )
                    if retired:
                        self._candle_metrics["ws_retired_token_dropped_total"] += 1
                    else:
                        self._mismatched_generation_tick_counts[canonical_symbol] += 1
                    event = (
                        "WS_RETIRED_TOKEN_TICK_DROPPED"
                        if retired
                        else "WS_GENERATION_TICK_REJECTED"
                    )
                    log_throttled(
                        self._logger,
                        f"{event}:{canonical_symbol}",
                        "%s symbol=%s token=%s expected_token=%s desired=%s",
                        event,
                        canonical_symbol,
                        token_int,
                        current_token,
                        token_expected,
                        interval_sec=60.0,
                        level=logging.DEBUG if retired else logging.WARNING,
                        extra={
                            "event": event,
                            "symbol": canonical_symbol,
                            "token": token_int,
                            "expected_token": current_token,
                            "desired": token_expected,
                        },
                    )
                    return
                else:
                    # A received-only or synthetic WS packet is transport
                    # activity, not validated current-generation market proof.
                    valid_market_time = quote_timestamp_quality_allows_hard_readiness(
                        tick
                    )
                    received_at = self._tick_received_at_epoch(tick)
                    receipt_age = time.time() - received_at
                    receipt_mono = now_mono - receipt_age
                    if (
                        token_int is not None
                        and valid_market_time
                        and receipt_age >= 0.0
                        and receipt_mono > 0.0
                    ):
                        self._confirmed_subscriptions.add(token_int)
                        previous_receipt = self._last_valid_live_tick_mono.get(
                            canonical_symbol, 0.0
                        )
                        if receipt_mono > previous_receipt:
                            self._last_valid_live_tick_mono[canonical_symbol] = (
                                receipt_mono
                            )
                            receipts = self._live_ws_receipts_60s.get(canonical_symbol)
                            if receipts is None:
                                receipts = deque(maxlen=4096)
                                self._live_ws_receipts_60s[canonical_symbol] = receipts
                            receipts.append(receipt_mono)
                            while receipts and receipts[0] < now_mono - 60.0:
                                receipts.popleft()
                        self._symbol_first_tick_generation[canonical_symbol] = (
                            self._symbol_subscription_generation.get(
                                canonical_symbol, self._subscription_generation
                            )
                        )
                        self._active_subscribed_symbols.add(canonical_symbol)
                        accepted_current_generation_tick = True
            if accepted_current_generation_tick:
                self.verify_websocket_recovery(now_mono=now_mono)
            try:
                now = time.monotonic()
                last_logged = float(self._ws_stored_tick_log_at.get(symbol, 0.0))
                if last_logged <= 0.0 or (now - last_logged) >= 60.0:
                    self._ws_stored_tick_log_at[symbol] = now
                    self._logger.debug(
                        "MDM_TICK_CACHE_UPDATED symbol=%s token=%s source=ws",
                        symbol,
                        token_int,
                        extra={
                            "event": "MDM_TICK_CACHE_UPDATED",
                            "symbol": symbol,
                            "token": token_int,
                            "source": "ws",
                        },
                    )
                    self._logger.debug(
                        "WS_TICK_STORED symbol=%s token=%s ltp=%s source=ws age_ms=0",
                        symbol,
                        token_int,
                        tick.get("ltp") or tick.get("last_price") or tick.get("price"),
                        extra={
                            "event": "WS_TICK_STORED",
                            "symbol": symbol,
                            "token": token_int,
                            "ltp": tick.get("ltp")
                            or tick.get("last_price")
                            or tick.get("price"),
                            "source": "ws",
                            "age_ms": 0,
                        },
                    )
            except Exception:
                pass
        stage_started = time.perf_counter()
        stored = self._store_tick(symbol, tick)
        duration_ms = (time.perf_counter() - stage_started) * 1000.0
        self._record_tick_latency("cache_store", duration_ms)
        if duration_ms >= 50.0:
            self._log_slow_tick_stage(
                stage="cache_store",
                symbol=symbol,
                duration_ms=duration_ms,
                source=source,
            )
        # Current-generation WS ticks must still reach DataHub/Runner even when
        # the cache writer rejects the payload as not-newer. Readiness uses
        # _last_valid_live_tick_mono (updated above), so a synthetic/future
        # cached timestamp would otherwise look fresh while live evaluation
        # silently stops. REST/poll rejects stay cache-only.
        if not stored:
            if source != "ws":
                return
            generation = tick.get("_mdm_subscription_generation")
            with self._lock:
                if (
                    generation is not None
                    and generation
                    != self._generation_for_raw_ingress(
                        self._canonical_symbol(symbol), None
                    )
                ):
                    return
        try:
            canonical_emit_symbol = self._canonical_symbol(symbol)
        except Exception:
            canonical_emit_symbol = symbol
        if self._is_selected_option_tick_symbol(canonical_emit_symbol):
            self._mdm_selected_tick_count = (
                int(getattr(self, "_mdm_selected_tick_count", 0) or 0) + 1
            )
            self._last_mdm_selected_tick_at = time.monotonic()
        callbacks: list[TickCallback]
        tick_payload = to_json_safe(dict(tick))
        ts_payload = pd.to_datetime(
            tick_payload.get("timestamp"), utc=True, errors="coerce"
        )
        if pd.isna(ts_payload) or ts_payload.year < 2020:
            ts_payload = pd.Timestamp.utcnow()
        tick_payload["timestamp"] = ts_payload.isoformat()
        tick_payload["timestamp_ms"] = float(
            pd.Timestamp(ts_payload).timestamp() * 1000.0
        )
        tick_payload["received_at"] = float(
            tick_payload.get("received_at") or time.time()
        )
        stage_started = time.perf_counter()
        replay_payload = {**tick_payload, "symbol": symbol, "source": source}
        if raw_receipt is not None:
            replay_payload["_replay_raw_receipt"] = raw_receipt
        self._capture_replay_tick(replay_payload)
        duration_ms = (time.perf_counter() - stage_started) * 1000.0
        self._record_tick_latency("replay_capture", duration_ms)
        if duration_ms >= 50.0:
            self._log_slow_tick_stage(
                stage="replay_capture",
                symbol=symbol,
                duration_ms=duration_ms,
                source=source,
            )
        with self._lock:
            self._last_tick_source[canonical_emit_symbol] = source
            callbacks = list(self._subscribers.get(canonical_emit_symbol, ()))
            if not callbacks:
                callbacks = list(self._subscribers.get(symbol, ()))
            self._tick_counter += 1
        stage_started = time.perf_counter()
        self._publish_tick_to_bus_safe(
            {
                **dict(tick_payload),
                "symbol": symbol,
                "source": source,
                "trace_id": tick_payload.get("trace_id")
                or f"{symbol}-{time.monotonic_ns()}",
            }
        )
        duration_ms = (time.perf_counter() - stage_started) * 1000.0
        self._record_tick_latency("bus_publish", duration_ms)
        if duration_ms >= 50.0:
            self._log_slow_tick_stage(
                stage="bus_publish",
                symbol=symbol,
                duration_ms=duration_ms,
                source=source,
            )
        subscriber_count = len(callbacks)
        if subscriber_count == 0 and source == "ws":
            selected_or_active = (
                symbol in self._active_subscribed_symbols
                or symbol in self._tracked_symbols
            )
            first_seen_map = getattr(self, "_first_seen_at_by_symbol", None)
            if first_seen_map is None:
                first_seen_map = {}
                self._first_seen_at_by_symbol = first_seen_map
            first_seen_at = first_seen_map.get(symbol)
            if first_seen_at is None:
                first_seen_map[symbol] = time.monotonic()
            else:
                age = time.monotonic() - first_seen_at
                if selected_or_active and age > 30:
                    bus_running = self._bus_is_running()
                    if bus_running:
                        log_throttled(
                            self._logger,
                            f"mdm_tick_bus_only_delivery_{symbol}",
                            "MDM_TICK_BUS_ONLY_DELIVERY symbol=%s age_s=%.1f"
                            % (symbol, age),
                            interval_sec=120,
                            level=logging.DEBUG,
                            extra={
                                "event": "MDM_TICK_BUS_ONLY_DELIVERY",
                                "symbol": symbol,
                                "age_s": age,
                            },
                        )
                    else:
                        log_throttled(
                            self._logger,
                            f"mdm_tick_no_direct_subscriber_{symbol}",
                            "MDM_TICK_NO_DIRECT_SUBSCRIBER symbol=%s age_s=%.1f note=bus_unavailable"
                            % (symbol, age),
                            interval_sec=60,
                            level=logging.WARNING,
                            extra={
                                "event": "MDM_TICK_NO_DIRECT_SUBSCRIBER",
                                "symbol": symbol,
                                "age_s": age,
                            },
                        )
        _price_val = tick.get("ltp") or tick.get("last_price") or tick.get("price")
        _token_val = tick.get("instrument_token") or tick.get("token")
        try:
            self._logger.debug(
                "MDM_TICK_RECEIVED symbol=%s source=%s subscribers=%d",
                symbol,
                source,
                subscriber_count,
                extra={
                    "event": "MDM_TICK_RECEIVED",
                    "symbol": symbol,
                    "token": _token_val,
                    "price": _price_val,
                    "source": source,
                    "has_subscribers": subscriber_count > 0,
                    "subscriber_count": subscriber_count,
                    "emitted": subscriber_count > 0,
                    "reason": "tick_received",
                },
            )
            if source == "ws" and _token_val is not None:
                token_int = int(_token_val)
                first_for_token = token_int not in self._confirmed_subscriptions
                self._confirmed_subscriptions.add(token_int)
                if first_for_token:
                    self._logger.info(
                        "MDM_WS_FIRST_TICK symbol=%s token=%s ltp=%s",
                        symbol,
                        token_int,
                        _price_val,
                        extra={
                            "event": "MDM_WS_FIRST_TICK",
                            "symbol": symbol,
                            "token": token_int,
                            "ltp": _price_val,
                        },
                    )
                self._pending_subscriptions.discard(token_int)
                self._pending_subscription_tokens.discard(token_int)
            if source == "ws" and symbol == "NSE:NIFTY":
                if not self._spot_ws_first_tick_seen:
                    self._spot_ws_first_tick_seen = True
                tick_age = 0.0
                try:
                    tick_age = max(
                        time.time()
                        - float(self._last_tick_time.get(symbol, 0.0) or 0.0),
                        0.0,
                    )
                except Exception:
                    tick_age = 0.0
                log_throttled(
                    self._logger,
                    "mdm_ws_tick_received_nse_nifty",
                    "MDM_WS_TICK_RECEIVED symbol=NSE:NIFTY",
                    interval_sec=60.0,
                    level=logging.DEBUG,
                    extra={
                        "event": "MDM_WS_TICK_RECEIVED",
                        "symbol": "NSE:NIFTY",
                        "age": round(tick_age, 3),
                    },
                )
        except Exception:  # pragma: no cover - defensive
            pass
        self.bump_heartbeat()
        now_mono = time.monotonic()
        tick_stats_interval = float(os.getenv("TICK_STATS_INTERVAL", "5.0"))
        if now_mono - self._last_tick_log_time >= tick_stats_interval:
            with self._lock:
                if now_mono - self._last_tick_log_time >= tick_stats_interval:
                    self._last_tick_log_time = now_mono
                    cached_count = len(self._tick_cache)
                    tick_count = self._tick_counter
                    self._tick_counter = 0
                    rate_interval = max(
                        now_mono - self._last_tick_rate_snapshot_at,
                        1e-6,
                    )
                    rates = {
                        sym: (count - self._last_tick_rate_snapshot.get(sym, 0))
                        / rate_interval
                        for sym, count in self._ticks_received_per_symbol.items()
                        if sym in self._active_subscribed_symbols
                    }
                    history_lengths = {
                        sym: len(self._raw_tick_history.get(sym, ()))
                        for sym in sorted(self._active_subscribed_symbols)
                    }
                    self._last_tick_rate_snapshot = dict(
                        self._ticks_received_per_symbol
                    )
                    self._last_tick_rate_snapshot_at = now_mono
            self._logger.debug(
                "EVENT|tick_stats|cached=%d|ticks_last_5s=%d",
                cached_count,
                tick_count,
            )
            self._logger.debug(
                "Condition met: mdm_tick_health",
                extra={
                    "event": "mdm_tick_health",
                    "ticks_per_second_by_symbol": rates,
                    "history_length_by_symbol": history_lengths,
                },
            )
        if now_mono - self._last_tick_stats_log >= 120.0:
            self._last_tick_stats_log = now_mono
            with self._lock:
                live_symbols = len(self._symbols_with_tick)
                subscribed = len(self._active_subscribed_symbols)
                stale_symbols_list = [
                    sym
                    for sym in self._active_subscribed_symbols
                    if (time.time() - float(self._last_tick_time.get(sym, 0.0) or 0.0))
                    >= self._option_stale_seconds
                ]
                stale_symbols = sum(1 for sym in stale_symbols_list)
            log_throttled_live(
                self._logger,
                logging.INFO,
                "MARKET_DATA_HEALTH_SUMMARY",
                f"MARKET_DATA_HEALTH_SUMMARY:{self._is_ws_connected()}:{subscribed}:{live_symbols}:{stale_symbols}",
                float(
                    os.getenv("LOG_THROTTLE_MARKET_DATA_HEALTH_SECONDS", "300") or "300"
                ),
                "MARKET_DATA_HEALTH_SUMMARY ws_connected=%s subscribed=%d live_symbols=%d stale_symbols=%d poll_fallbacks=%d bus_running=%s",
                self._is_ws_connected(),
                subscribed,
                live_symbols,
                stale_symbols,
                int(getattr(self, "_poll_fallback_count", 0)),
                bool(getattr(getattr(self, "bus", None), "running", False)),
                extra={
                    "event": "MARKET_DATA_HEALTH_SUMMARY",
                    "ws_connected": self._is_ws_connected(),
                    "subscribed": subscribed,
                    "live_symbols": live_symbols,
                    "stale_symbols": stale_symbols,
                },
            )
            # The 120-second health cadence is outside the tick hot path.
            # Reuse existing percentile samples and the normal log archiver.
            self._log_tick_latency_summary()
            now_epoch = time.time()
            last_detail_emit = float(
                getattr(self, "_last_stale_detail_emit_epoch", 0.0) or 0.0
            )
            if (now_epoch - last_detail_emit) >= 30.0:
                fresh_symbols = sorted(
                    [
                        sym
                        for sym in self._active_subscribed_symbols
                        if sym not in stale_symbols_list
                    ]
                )
                stale_age_map = {
                    sym: int(
                        max(
                            0.0,
                            (
                                now_epoch
                                - float(self._last_tick_time.get(sym, 0.0) or 0.0)
                            )
                            * 1000.0,
                        )
                    )
                    for sym in stale_symbols_list
                }
                active_basket = getattr(self, "_active_contract_basket", None)
                selected_ce_symbol = (
                    str(
                        self._basket_value(active_basket, "selected_ce", None)
                        or self._basket_value(active_basket, "atm_ce", None)
                        or getattr(self, "_selected_ce_symbol", None)
                        or getattr(self, "selected_ce_symbol", None)
                        or ""
                    )
                    or None
                )
                selected_pe_symbol = (
                    str(
                        self._basket_value(active_basket, "selected_pe", None)
                        or self._basket_value(active_basket, "atm_pe", None)
                        or getattr(self, "_selected_pe_symbol", None)
                        or getattr(self, "selected_pe_symbol", None)
                        or ""
                    )
                    or None
                )
                selected_ce_stale = bool(
                    selected_ce_symbol and selected_ce_symbol in stale_symbols_list
                )
                selected_pe_stale = bool(
                    selected_pe_symbol and selected_pe_symbol in stale_symbols_list
                )
                selected_ce_age_ms = (
                    stale_age_map.get(selected_ce_symbol)
                    if selected_ce_symbol
                    else None
                )
                selected_pe_age_ms = (
                    stale_age_map.get(selected_pe_symbol)
                    if selected_pe_symbol
                    else None
                )
                live_orders_armed = bool(
                    getattr(
                        self,
                        "_live_orders_armed",
                        getattr(self, "live_orders_armed", True),
                    )
                )
                impact_on_trading = "diagnostic_only"
                if (selected_ce_stale or selected_pe_stale) and not live_orders_armed:
                    impact_on_trading = "live_orders_disarmed"
                elif selected_ce_stale or selected_pe_stale:
                    impact_on_trading = "none"
                market_mode = get_runtime_market_mode()
                postmarket_quiet = post_market_quiet_mode_enabled() and market_mode in {
                    "POST_MARKET",
                    "HOLIDAY",
                }
                if postmarket_quiet:
                    summary_interval = post_market_market_data_summary_seconds()
                    if (now_epoch - last_detail_emit) >= summary_interval:
                        self._last_stale_detail_emit_epoch = now_epoch
                        self._logger.info(
                            "MARKET_DATA_POSTMARKET_SUMMARY stale_symbols=%d subscribed=%d ws_connected=%s",
                            len(stale_symbols_list),
                            subscribed,
                            self._is_ws_connected(),
                            extra={
                                "event": "MARKET_DATA_POSTMARKET_SUMMARY",
                                "stale_symbols": len(stale_symbols_list),
                                "subscribed": subscribed,
                                "ws_connected": self._is_ws_connected(),
                                "market_mode": market_mode,
                                "selected_ce_symbol": selected_ce_symbol,
                                "selected_pe_symbol": selected_pe_symbol,
                            },
                        )
                if not postmarket_quiet:
                    self._last_stale_detail_emit_epoch = now_epoch
                    log_on_change(
                        self._logger,
                        key="MARKET_DATA_STALE_SYMBOLS_DETAIL",
                        state=(
                            tuple(sorted(stale_symbols_list)),
                            self._is_ws_connected(),
                            selected_ce_stale,
                            selected_pe_stale,
                        ),
                        message="MARKET_DATA_STALE_SYMBOLS_DETAIL stale_count=%d fresh_count=%d ws_connected=%s"
                        % (
                            len(stale_symbols_list),
                            len(fresh_symbols),
                            self._is_ws_connected(),
                        ),
                        reminder_seconds=float(
                            os.getenv("LOG_THROTTLE_MARKET_DATA_HEALTH_SECONDS", "300")
                            or "300"
                        ),
                        level=logging.INFO,
                        extra={
                            "event": "MARKET_DATA_STALE_SYMBOLS_DETAIL",
                            "total_symbols": subscribed,
                            "stale_count": len(stale_symbols_list),
                            "fresh_count": len(fresh_symbols),
                            "stale_symbols": sorted(stale_symbols_list),
                            "stale_age_ms_by_symbol": stale_age_map,
                            "fresh_symbols": fresh_symbols,
                            "selected_ce_symbol": selected_ce_symbol,
                            "selected_pe_symbol": selected_pe_symbol,
                            "selected_ce_stale": selected_ce_stale,
                            "selected_pe_stale": selected_pe_stale,
                            "selected_ce_age_ms": selected_ce_age_ms,
                            "selected_pe_age_ms": selected_pe_age_ms,
                            "ws_connected": self._is_ws_connected(),
                            "subscribed_count": subscribed,
                            "impact_on_trading": impact_on_trading,
                        },
                    )
        try:
            self._m_ticks.inc()
        except Exception:  # pragma: no cover - optional metrics
            pass
        for callback in callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    loop = self._main_loop
                    if loop is not None and loop.is_running():
                        # Default-argument capture prevents closure bug where
                        # all lambdas in the for-loop share the last `callback`.
                        loop.call_soon_threadsafe(
                            lambda _cb=callback, _tp=tick_payload: safe_task(
                                _cb(dict(_tp))
                            )
                        )
                    else:
                        with self._lock:
                            self._async_dispatch_drops += 1
                            async_dispatch_drops = self._async_dispatch_drops
                        now = time.monotonic()
                        if now - self._last_async_drop_log > 5.0:
                            self._logger.warning(
                                "Async tick dispatch drops=%d",
                                async_dispatch_drops,
                                extra={"event": "async_dispatch_drops"},
                            )
                            self._last_async_drop_log = now
                        self._logger.warning(
                            "Async tick callback dropped — main loop not wired",
                            extra={
                                "event": "async_callback_no_loop",
                                "symbol": symbol,
                            },
                        )
                else:
                    stage_started = time.perf_counter()
                    try:
                        result = callback(dict(tick_payload))
                    finally:
                        duration_ms = (time.perf_counter() - stage_started) * 1000.0
                        if duration_ms >= 50.0:
                            self._log_slow_tick_stage(
                                stage="tick_subscriber_callback",
                                symbol=symbol,
                                duration_ms=duration_ms,
                                source=source,
                                callback=callback,
                            )
                    self._dispatch_awaitable_callback_result(
                        result,
                        symbol=symbol,
                        callback=callback,
                    )
            except Exception as exc:
                log_throttled(
                    self._logger,
                    f"tick_callback_failed_{symbol}",
                    "Tick callback failed symbol=%s error=%r" % (symbol, exc),
                    interval_sec=10.0,
                    level=logging.ERROR,
                    exc_info=True,
                )
        try:
            delivered = subscriber_count > 0
            direct_subscribers = subscriber_count
            bus_publish_attempted = bool(getattr(self, "bus", None))
            bus_running = bool(getattr(getattr(self, "bus", None), "running", False))
            self._logger.debug(
                "MDM_TICK_EMITTED symbol=%s delivered=%s subscribers=%d source=%s",
                symbol,
                delivered,
                subscriber_count,
                source,
                extra={
                    "event": "MDM_TICK_EMITTED",
                    "symbol": symbol,
                    "token": _token_val,
                    "delivered_to_subscribers": delivered,
                    "subscriber_count": subscriber_count,
                    "source": source,
                    "emitted": delivered,
                    "reason": "subscribers_present" if delivered else "no_subscribers",
                },
            )
            # Emit a single INFO-level event the FIRST time a subscriber
            # receives (or fails to receive) a tick for a symbol — this is
            # the critical breakpoint that reveals whether the MDM→DataHub
            # bridge is live for that symbol, without flooding per-tick.
            first_emit_log_tracker = getattr(self, "_first_emit_logged", None)
            if first_emit_log_tracker is None:
                first_emit_log_tracker = set()
                self._first_emit_logged = first_emit_log_tracker
            emit_key = (symbol, delivered)
            if emit_key not in first_emit_log_tracker:
                first_emit_log_tracker.add(emit_key)
                self._logger.info(
                    "MDM_TICK_EMITTED_FIRST symbol=%s direct_delivered=%s direct_subscribers=%d bus_running=%s source=%s",
                    symbol,
                    delivered,
                    direct_subscribers,
                    bus_running,
                    source,
                    extra={
                        "event": "MDM_TICK_EMITTED",
                        "symbol": symbol,
                        "token": _token_val,
                        "direct_delivered_to_subscribers": delivered,
                        "direct_subscriber_count": direct_subscribers,
                        "bus_publish_attempted": bus_publish_attempted,
                        "bus_running": bus_running,
                        "source": source,
                        "first_emit": True,
                    },
                )
        except Exception:  # pragma: no cover - defensive
            pass

    async def warmup_history(
        self,
        symbols: list[str],
        lookback_minutes: int = 30,
    ) -> None:
        """Compatibility warmup; delegates to canonical ensure_history only."""
        target_bars = max(1, int(lookback_minutes))
        required_bars = min(30, target_bars)

        for symbol in symbols:
            await self.ensure_history(
                symbol,
                interval="minute",
                required_bars=required_bars,
                target_bars=target_bars,
                reason="warmup_history",
            )

    def _is_ws_connected(self) -> bool:
        """Args: none; Returns: websocket connectivity; Raises: none."""

        try:
            if self._ws is None:
                return bool(self._ws_connected)
            return bool(self._ws.is_connected())
        except Exception:  # noqa: BLE001
            return bool(self._ws_connected)

    def _is_ws_healthy(self) -> bool:
        """Return WS health. Args: none. Returns: bool. Raises: None."""

        try:
            connected = self._is_ws_connected()
            now_mono = time.monotonic()
            last_tick_age = (
                max(0.0, now_mono - self._last_ws_tick_mono)
                if self._last_ws_tick_mono > 0
                else float("inf")
            )
            event_loop_lag = max(0.0, float(self._event_loop_lag_seconds))
            return connected and last_tick_age < 2.0 and event_loop_lag < 0.5
        except Exception as exc:  # noqa: BLE001
            self._logger.error("Failure in _is_ws_healthy: %s", exc)
            return False

    def _start_health_monitor(self) -> None:
        """Args: none; Returns: none; Raises: none."""

        if (
            self._health_monitor_thread is not None
            and self._health_monitor_thread.is_alive()
        ):
            return
        self._health_monitor_stop.clear()
        self._health_monitor_thread = threading.Thread(
            target=self._health_monitor_loop,
            name="mdm-health-monitor",
            daemon=True,
        )
        self._health_monitor_thread.start()

    def _health_monitor_loop(self) -> None:
        """Args: none; Returns: none; Raises: none."""

        while not self._health_monitor_stop.wait(1.0):
            try:
                self._check_zombie_ticks()
            except RuntimeError as exc:
                self._logger.critical(
                    "Failure in _health_monitor_loop (degraded, process preserved): %s",
                    exc,
                    extra={"event": "mdm_health_monitor_circuit_break"},
                    exc_info=exc,
                )
                if self._health_monitor_stop.wait(5.0):
                    break
            except Exception as exc:  # noqa: BLE001
                self._logger.error(
                    "Failure in _health_monitor_loop: %s",
                    exc,
                    extra={"event": "mdm_health_monitor_error"},
                    exc_info=exc,
                )

    def _check_zombie_ticks(self) -> None:
        """Args: none; Returns: none; Raises: none."""

        from nifty_scalper_bot.utils.market_hours import is_market_open

        market_open = bool(is_market_open())
        if not market_open:
            self._zombie_market_was_open = False
            self._zombie_stale_logged = False
            return
        opening_transition = self._zombie_market_was_open is False
        self._zombie_market_was_open = True
        self._monitor_spot_ws_health()
        ws_healthy = self._is_ws_healthy()
        connected = self._is_ws_connected()

        now_mono = time.monotonic()
        with self._lock:
            required = self._required_live_symbols()
            candidate_symbols = sorted(required)
            if opening_transition:
                for sym in candidate_symbols:
                    self._required_symbol_since_mono[sym] = now_mono
                self._logger.info(
                    "MDM_MARKET_OPEN_SYMBOL_GRACE_RESET symbols=%d grace_s=%.1f",
                    len(candidate_symbols),
                    self._required_symbol_missing_grace_sec,
                    extra={
                        "event": "MDM_MARKET_OPEN_SYMBOL_GRACE_RESET",
                        "symbols": candidate_symbols,
                        "grace_s": self._required_symbol_missing_grace_sec,
                    },
                )
            since_by_symbol = {
                sym: self._required_symbol_since_mono.get(sym)
                for sym in candidate_symbols
            }
        if not candidate_symbols:
            self._zombie_stale_logged = False
            return

        stale_symbols: list[str] = []
        missing_symbols: list[str] = []
        fresh_symbols: list[str] = []
        required_grace_symbols: list[str] = []
        for sym in candidate_symbols:
            required_since = since_by_symbol.get(sym)
            within_required_grace = (
                required_since is not None
                and now_mono - required_since < self._required_symbol_missing_grace_sec
            )
            if within_required_grace:
                required_grace_symbols.append(sym)
                continue
            age = self.time_since_last_live_ws_tick(sym)
            if age is None:
                missing_symbols.append(sym)
                continue
            if age > self._zombie_tick_threshold_sec:
                stale_symbols.append(sym)
            else:
                fresh_symbols.append(sym)
        stale_or_missing_symbols = stale_symbols + missing_symbols
        stale_ratio = len(stale_or_missing_symbols) / max(len(candidate_symbols), 1)
        heartbeat_age = (
            None
            if self._last_hb_mono is None
            else max(0.0, time.monotonic() - self._last_hb_mono)
        )
        self._logger.info(
            "Condition met: mdm_zombie_summary",
            extra={
                "event": "mdm_zombie_summary",
                "active_symbols": len(candidate_symbols),
                "stale_symbols": len(stale_symbols),
                "missing_symbols": len(missing_symbols),
                "fresh_symbols": len(fresh_symbols),
                "stale_ratio": round(stale_ratio, 3),
                "threshold_seconds": self._zombie_tick_threshold_sec,
                "required_symbols": len(required),
                "heartbeat_age_s": heartbeat_age,
                "required_grace_symbols": required_grace_symbols,
            },
        )
        spot_stale = "NSE:NIFTY" in stale_or_missing_symbols
        fut_stale = any(
            self._is_context_symbol(sym) and sym != "NSE:NIFTY"
            for sym in stale_or_missing_symbols
        )
        heartbeat_stale = (
            heartbeat_age is not None
            and heartbeat_age > self._zombie_tick_threshold_sec
        )
        desired_tokens = set(getattr(self, "_desired_tokens", set()) or set())
        confirmed_tokens = set(
            getattr(self, "_confirmed_subscriptions", set()) or set()
        )
        subscription_divergence = bool(
            desired_tokens and confirmed_tokens and (desired_tokens - confirmed_tokens)
        )
        if subscription_divergence:
            self._subscription_divergence_since_mono = (
                self._subscription_divergence_since_mono or now_mono
            )
        else:
            self._subscription_divergence_since_mono = None
        divergence_age = (
            0.0
            if self._subscription_divergence_since_mono is None
            else now_mono - self._subscription_divergence_since_mono
        )
        recovery_after_divergence = (
            self._last_symbol_level_recovery_mono is not None
            and self._subscription_divergence_since_mono is not None
            and self._last_symbol_level_recovery_mono
            >= self._subscription_divergence_since_mono
        )
        subscription_transport_failure = (
            subscription_divergence
            and divergence_age >= self._required_symbol_missing_grace_sec
            and recovery_after_divergence
            and (heartbeat_stale or not ws_healthy)
        )
        backlog_classification = self.classify_transport_backlog()
        transport_classification = backlog_classification.get(
            "transport_classification"
        )
        processing_backlog = transport_classification == "processing_backlog"
        raw_transport_silent = transport_classification == "transport_silent"
        symbol_subscription_stale = (
            transport_classification == "symbol_subscription_stale"
        )
        active_future = self.get_active_nifty_future_symbol_cached()
        symbol_recovery_exceeded = False
        if active_future in stale_or_missing_symbols:
            recovery_state = self.verify_symbol_subscription_recovery(active_future)
            attempt_started = float(
                recovery_state.get("attempt_started_mono", 0.0) or 0.0
            )
            attempts = int(recovery_state.get("attempts", 0) or 0)
            verification_timeout = float(
                getattr(self, "_ws_recovery_timeout_sec", 15.0) or 15.0
            )
            symbol_recovery_exceeded = bool(
                attempts >= 2
                and not recovery_state.get("ok")
                and attempt_started
                and now_mono - attempt_started >= verification_timeout
            )
        # A broad set of stale symbols is not, by itself, proof that the
        # WebSocket transport failed. A healthy socket can continue receiving
        # heartbeats while one subscription generation is incomplete. Global
        # reconnects are therefore reserved for explicit transport evidence:
        # heartbeat/socket unhealthy, or classify_transport_backlog's genuine
        # transport_silent signal (no raw packets at all, distinct from an
        # isolated stale symbol subscription). subscription_transport_failure
        # and symbol_recovery_exceeded are dropped from this gate: both can
        # fire for a single stuck symbol subscription (e.g. one illiquid
        # option strike) while the transport is demonstrably healthy,
        # invalidating quotes for the whole restart+re-verification window.
        global_restart_eligible = bool(
            backlog_classification.get("global_restart_eligible")
            and raw_transport_silent
        )
        transport_failure = bool(
            stale_or_missing_symbols
            and not processing_backlog
            and (not connected or heartbeat_stale or raw_transport_silent)
        )
        restart_diagnostics = {
            "connected": connected,
            "ws_healthy": ws_healthy,
            "heartbeat_stale": heartbeat_stale,
            "heartbeat_age_s": heartbeat_age,
            "last_raw_ws_packet_age_s": backlog_classification.get("raw_receive_age_s"),
            "last_accepted_ws_tick_age_s": backlog_classification.get(
                "processed_tick_age_s"
            ),
            "event_loop_lag_s": max(
                0.0, float(getattr(self, "_event_loop_lag_seconds", 0.0) or 0.0)
            ),
            "processing_backlog": processing_backlog,
            "transport_classification": transport_classification,
            "global_restart_eligible": global_restart_eligible,
            "subscription_divergence": subscription_divergence,
            "stale_ratio": round(stale_ratio, 3),
            "required_grace_symbols": required_grace_symbols,
        }
        if stale_or_missing_symbols and not transport_failure:
            recovery_last = getattr(self, "_symbol_recovery_last_attempt_mono", None)
            if not isinstance(recovery_last, dict):
                recovery_last = {}
                self._symbol_recovery_last_attempt_mono = recovery_last
            recovery_cooldown_s = max(
                float(getattr(self, "_symbol_recovery_cooldown_s", 5.0) or 5.0),
                1.0,
            )
            dispatched_symbols: list[str] = []
            for sym in stale_or_missing_symbols:
                last_attempt = float(recovery_last.get(sym, 0.0) or 0.0)
                if now_mono - last_attempt < recovery_cooldown_s:
                    continue
                recovery_last[sym] = now_mono
                age = self.time_since_last_live_ws_tick(sym)
                if sym == self.get_active_nifty_future_symbol_cached():
                    recovery = self._attempt_symbol_subscription_recovery(
                        sym,
                        reason="symbol_subscription_stale",
                        now_mono=now_mono,
                    )
                    dispatched = bool(
                        recovery.get("attempted") or recovery.get("pending")
                    )
                    recovery_reason = str(
                        recovery.get("reason") or "symbol_subscription_stale"
                    )
                else:
                    # REST refreshes do not restore WebSocket subscriptions.
                    # Reassert a required option whether it has never ticked
                    # OR its previously valid WS tick has become stale. Keep
                    # the fallback request for safe quote/recovery handling,
                    # but never treat REST data as proof of WS freshness.
                    subscription_recovery: dict[str, Any] = {}
                    if sym in required and sym.endswith(("CE", "PE")):
                        subscription_recovery = (
                            self._attempt_symbol_subscription_recovery(
                                sym,
                                reason=(
                                    "required_option_first_tick_missing"
                                    if sym in missing_symbols
                                    else "required_option_ws_tick_stale"
                                ),
                                now_mono=now_mono,
                            )
                        )
                    fallback_dispatched = self.request_fallback_refresh(
                        sym, reason="ws_symbol_stale_recovery"
                    )
                    dispatched = bool(
                        fallback_dispatched or subscription_recovery.get("attempted")
                    )
                    recovery_reason = (
                        "missing_first_ws_tick"
                        if sym in missing_symbols
                        else "stale_ws_tick"
                    )
                if not dispatched:
                    continue
                dispatched_symbols.append(sym)
                self._last_symbol_level_recovery_mono = now_mono
                # Per-manager throttling preserves the FIRST structured
                # warning for each stale symbol (including in fresh sessions)
                # without repeating an unchanged incident every 30 seconds.
                last_warning_by_symbol = getattr(
                    self, "_stale_recovery_warning_mono", None
                )
                if not isinstance(last_warning_by_symbol, dict):
                    last_warning_by_symbol = {}
                    self._stale_recovery_warning_mono = last_warning_by_symbol
                last_warning = last_warning_by_symbol.get(sym)
                if last_warning is not None and now_mono - float(last_warning) < 300.0:
                    continue
                last_warning_by_symbol[sym] = now_mono
                self._logger.warning(
                    "WS_SYMBOL_STALE_RECOVERY symbol=%s required=%s stale_age_s=%s heartbeat_age_s=%s reason=%s",
                    sym,
                    sym in required,
                    age,
                    heartbeat_age,
                    recovery_reason,
                    extra={
                        "event": "WS_SYMBOL_STALE_RECOVERY",
                        "symbol": sym,
                        "required": sym in required,
                        "stale_age_s": age,
                        "heartbeat_age_s": heartbeat_age,
                        "ws_healthy": ws_healthy,
                        "connected": connected,
                        "heartbeat_stale": heartbeat_stale,
                        "last_raw_ws_packet_age_s": restart_diagnostics[
                            "last_raw_ws_packet_age_s"
                        ],
                        "last_accepted_ws_tick_age_s": restart_diagnostics[
                            "last_accepted_ws_tick_age_s"
                        ],
                        "event_loop_lag_s": restart_diagnostics["event_loop_lag_s"],
                        "processing_backlog": processing_backlog,
                        "transport_classification": transport_classification,
                        "global_restart_eligible": global_restart_eligible,
                        "subscription_divergence": subscription_divergence,
                        "subscription_divergence_age_s": divergence_age,
                        "reason": recovery_reason,
                    },
                )
            log_throttled(
                self._logger,
                "ws_global_restart_suppressed_symbol_recovery",
                "WS_GLOBAL_RESTART_SUPPRESSED stale_symbols=%d missing_symbols=%d heartbeat_age_s=%s reason=symbol_level_recovery"
                % (len(stale_symbols), len(missing_symbols), heartbeat_age),
                interval_sec=300.0,
                level=logging.WARNING,
                extra={
                    "event": "WS_GLOBAL_RESTART_SUPPRESSED",
                    "stale_symbols": stale_symbols,
                    "missing_symbols": missing_symbols,
                    "recovery_dispatched_symbols": dispatched_symbols,
                    **restart_diagnostics,
                    "heartbeat_age_s": heartbeat_age,
                    "ws_healthy": ws_healthy,
                    "subscription_divergence": subscription_divergence,
                    "subscription_divergence_age_s": divergence_age,
                    "reason": "symbol_level_recovery",
                },
            )
            self._zombie_stale_logged = False
            return

        if stale_ratio < 0.70 and not transport_failure:
            self._zombie_stale_logged = False
            # Recovery observed — reset exponential backoff counter
            # so the next genuine stall restarts at the base cooldown.
            if self._zombie_restart_consecutive:
                self._zombie_restart_consecutive = 0
            return

        if not self._zombie_stale_logged and stale_or_missing_symbols:
            self._logger.critical(
                "CRITICAL zombie_tick_detected symbols=%s threshold=%.2fs",
                stale_or_missing_symbols[:8],
                self._zombie_tick_threshold_sec,
                extra={
                    "event": "mdm_zombie_tick_detected",
                    "symbols": stale_or_missing_symbols,
                    "stale_ratio": stale_ratio,
                },
            )
            self._zombie_stale_logged = True

        suppression = self._global_restart_suppression_reason(now_mono)
        if suppression:
            self._log_global_restart_suppressed(suppression, now_mono)
            return

        # Dispatch first; the trigger has its own backoff/coalesce gates.
        # Logging TRIGGERED only when a restart actually dispatched prevents
        # duplicate TRIGGERED log storms when the trigger early-returns.
        dispatched = self._trigger_zombie_ws_restart()
        if not dispatched:
            self._log_global_restart_suppressed("trigger_backoff", now_mono)
            return
        self._logger.critical(
            "WS_GLOBAL_RESTART_TRIGGERED stale_symbols=%d heartbeat_age_s=%s reason=transport_failure",
            len(stale_or_missing_symbols),
            heartbeat_age,
            extra={
                "event": "WS_GLOBAL_RESTART_TRIGGERED",
                "symbols": stale_symbols,
                "missing_symbols": missing_symbols,
                **restart_diagnostics,
                "heartbeat_age_s": heartbeat_age,
                "ws_healthy": ws_healthy,
                "subscription_divergence": subscription_divergence,
                "subscription_divergence_age_s": divergence_age,
                "reason": "transport_failure",
            },
        )

    def _global_restart_suppression_reason(self, now: float) -> str | None:
        if getattr(self, "_ws_restart_inflight", False):
            return "inflight"
        deadline = getattr(self, "_ws_restart_deadline_mono", None)
        if deadline is not None and now < float(deadline):
            return "verification_window"
        cooldown = max(
            float(getattr(self, "_ws_recovery_timeout_sec", 15.0) or 15.0), 15.0
        )
        last = float(getattr(self, "_zombie_last_restart_attempt_at", 0.0) or 0.0)
        if last and now - last < cooldown:
            return "cooldown"
        return None

    def _log_global_restart_suppressed(self, reason: str, now: float) -> None:
        last_by_reason = getattr(self, "_global_restart_suppressed_last_mono", None)
        if not isinstance(last_by_reason, dict):
            last_by_reason = {}
            self._global_restart_suppressed_last_mono = last_by_reason
        last = float(last_by_reason.get(reason, 0.0) or 0.0)
        if last and now - last < 15.0:
            return
        last_by_reason[reason] = now
        self._logger.warning(
            "WS_GLOBAL_RESTART_SUPPRESSED reason=%s",
            reason,
            extra={"event": "WS_GLOBAL_RESTART_SUPPRESSED", "reason": reason},
        )

    def _trigger_zombie_ws_restart(self) -> bool:
        """Args: none; Returns: True when a restart was dispatched; Raises: none."""

        now = time.monotonic()
        if now < self._zombie_breaker_open_until:
            return False
        recovery = self.verify_websocket_recovery(now_mono=now)
        if recovery.get("state") in {
            "reconnect_requested",
            "waiting_for_connection",
            "waiting_for_subscriptions",
            "waiting_for_first_ticks",
        }:
            self._logger.info(
                "MDM_ZOMBIE_WS_RESTART_COALESCED generation=%s state=%s",
                recovery.get("restart_generation"),
                recovery.get("state"),
                extra={
                    "event": "MDM_ZOMBIE_WS_RESTART_COALESCED",
                    **recovery,
                },
            )
            return False

        # Exponential backoff between consecutive zombie restart
        # triggers.  WebSocketManager itself already does full-jitter
        # backoff on the reconnect, so this protects MDM against
        # flapping-trigger storms.
        cooldown = min(
            self._zombie_restart_cooldown_sec
            * (2 ** max(0, self._zombie_restart_consecutive - 1)),
            self._zombie_restart_cooldown_max_sec,
        )
        # Apply full jitter so multiple zombie detectors don't line up.
        cooldown *= 0.5 + uniform(0.0, 0.5)

        since_last = now - self._zombie_last_restart_attempt_at
        if since_last < cooldown:
            return False
        self._zombie_last_restart_attempt_at = now

        ws = self._ws
        if ws is None:
            return False
        with self._ws_restart_lock:
            if self._ws_restart_inflight:
                self._logger.info(
                    "MDM_ZOMBIE_WS_RESTART_COALESCED generation=%s",
                    self._ws_restart_generation,
                    extra={
                        "event": "MDM_ZOMBIE_WS_RESTART_COALESCED",
                        "restart_generation": self._ws_restart_generation,
                        "state": "inflight",
                    },
                )
                return False
            with self._lock:
                desired_snapshot = set(self._desired_tokens)
                affected: dict[str, int] = {}
                unresolved: set[int] = set()
                for token in list(desired_snapshot):
                    sym = self._resolve_symbol_for_token(int(token))
                    if sym:
                        affected[self._canonical_symbol(sym)] = int(token)
                    else:
                        unresolved.add(int(token))
                self._subscription_generation += 1
                generation = self._subscription_generation
                for canonical, token in affected.items():
                    self._symbol_subscription_generation[canonical] = generation
                    self._symbol_token_generation[canonical] = (
                        int(token),
                        generation,
                    )
                    self._symbol_first_tick_generation.pop(canonical, None)
                    self._last_valid_live_tick_mono.pop(canonical, None)
                    self._live_ws_receipts_60s.pop(canonical, None)
                    self._last_tick_ts.pop(canonical, None)
                    self._last_tick_snapshot.pop(canonical, None)
                    self._last_cumulative_volume_by_symbol.pop(canonical, None)
            self._ws_restart_inflight = True
            self._ws_restart_state = "reconnect_requested"
            self._ws_restart_generation += 1
            self._ws_restart_started_at = now
            self._ws_restart_deadline_mono = now + self._ws_recovery_timeout_sec
            self._ws_restart_affected = affected
            self._ws_restart_unresolved_tokens = unresolved
            self._ws_restart_fail_reason = None
            self._ws_restart_diagnostics = {
                "restart_generation": self._ws_restart_generation,
                # A required symbol absent from desired subscriptions is
                # unresolved, not silently omitted from the recovery proof.
                "required_symbols": sorted(
                    self._required_live_symbols()
                    if getattr(self, "_active_contract_basket", None)
                    else set(affected)
                ),
                "initiator": "mdm_zombie_watchdog",
                "reason": "transport_failure",
                "started_at": now,
                "desired_tokens": sorted(desired_snapshot),
                "affected_symbols": sorted(affected),
                "unresolved_tokens": sorted(unresolved),
            }

        reconnect = getattr(ws, "force_reconnect", None)
        if not callable(reconnect):
            self._fail_ws_recovery("force_reconnect_unavailable")
            self._zombie_restart_failures += 1
            return False
        dispatched = False
        try:
            reconnect()
            dispatched = True
            with self._ws_restart_lock:
                if self._ws_restart_inflight:
                    self._ws_restart_state = "waiting_for_subscriptions"
            self._reconcile_ws_subscriptions()
            # Re-prime quotes for affected symbols via the canonical fallback
            # path so tradable quotes recover even before the first post-restart
            # WS tick arrives (restart intentionally clears last-tick state).
            for _sym in sorted(affected):
                try:
                    self.request_fallback_refresh(
                        _sym, reason="ws_restart_quote_reprime"
                    )
                except Exception:  # noqa: BLE001 - best-effort re-prime
                    pass
            recovery = self.verify_websocket_recovery(now_mono=time.monotonic())
            self._zombie_restart_consecutive += 1
            self._zombie_restart_attempts.append(now)
            while (
                self._zombie_restart_attempts
                and (now - self._zombie_restart_attempts[0]) > 120.0
            ):
                self._zombie_restart_attempts.popleft()
            self._logger.warning(
                "Condition met: mdm_zombie_ws_restart",
                extra={
                    "event": "mdm_zombie_ws_restart",
                    "failure_count": self._zombie_restart_failures,
                    "consecutive": self._zombie_restart_consecutive,
                    "cooldown_sec": round(cooldown, 2),
                    "recovery_state": recovery.get("state"),
                },
            )
        except Exception as exc:  # noqa: BLE001
            self._fail_ws_recovery(type(exc).__name__)
            self._zombie_restart_failures += 1
            self._logger.error(
                "Failure in _trigger_zombie_ws_restart: %s",
                exc,
                extra={"event": "mdm_zombie_ws_restart_error"},
                exc_info=exc,
            )

        if len(self._zombie_restart_attempts) > 5:
            self._logger.critical(
                "Failure in _trigger_zombie_ws_restart: restart circuit breaker tripped",
                extra={
                    "event": "mdm_zombie_restart_circuit_breaker",
                    "attempts_in_2m": len(self._zombie_restart_attempts),
                },
            )
            raise RuntimeError("WebSocket restart circuit breaker exceeded: >5 in 120s")

        if self._zombie_restart_failures > self._zombie_restart_limit:
            self._zombie_breaker_open_until = now + self._zombie_restart_window
            self._zombie_restart_failures = 0
            self._logger.error(
                "Failure in _trigger_zombie_ws_restart: circuit breaker open",
                extra={
                    "event": "mdm_zombie_circuit_open",
                    "open_seconds": self._zombie_restart_window,
                },
            )
        return dispatched

    def _fail_ws_recovery(self, reason: str) -> None:
        with self._ws_restart_lock:
            self._ws_restart_state = "failed"
            self._ws_restart_inflight = False
            self._ws_restart_started_at = None
            self._ws_restart_deadline_mono = None
            self._ws_restart_fail_reason = reason
        self._logger.error(
            "MDM_ZOMBIE_WS_RECOVERY_FAILED reason=%s generation=%s",
            reason,
            self._ws_restart_generation,
            extra={
                "event": "MDM_ZOMBIE_WS_RECOVERY_FAILED",
                "reason": reason,
                "restart_generation": self._ws_restart_generation,
            },
        )

    def verify_websocket_recovery(
        self, *, now_mono: float | None = None
    ) -> dict[str, Any]:
        """Verify websocket recovery state without assuming reconnect success."""
        now_value = time.monotonic() if now_mono is None else float(now_mono)
        connected = self._is_ws_connected()
        with self._ws_restart_lock:
            affected = dict(self._ws_restart_affected)
            unresolved = set(self._ws_restart_unresolved_tokens)
            deadline = self._ws_restart_deadline_mono
            restart_generation = self._ws_restart_generation
            state = self._ws_restart_state
            inflight = self._ws_restart_inflight
            fail_reason = self._ws_restart_fail_reason
            restart_diagnostics = getattr(self, "_ws_restart_diagnostics", {})
            required_proof = tuple(restart_diagnostics.get("required_symbols", ()))
            if state == "failed":
                return {
                    "ok": False,
                    "reason": fail_reason or "recovery_failed",
                    "state": "failed",
                    "inflight": False,
                    "restart_generation": restart_generation,
                    "connected": connected,
                    "desired_tokens": [],
                    "dispatched_tokens": [],
                    "confirmed_tokens": [],
                    "dispatch_attempted": False,
                    "affected_symbols": sorted(affected),
                    "unresolved_tokens": sorted(unresolved),
                    "missing_current_generation_ticks": sorted(
                        required_proof or affected
                    ),
                }
            with self._lock:
                desired = set(self._desired_tokens)
                dispatched = set(self._dispatched_subscriptions)
                confirmed = set(self._confirmed_subscriptions)
                sub_generations = dict(self._symbol_subscription_generation)
                tick_generations = dict(self._symbol_first_tick_generation)
                tick_monos = dict(self._last_valid_live_tick_mono)
                token_reader = self._current_symbol_token_locked
                current_tokens = {symbol: token_reader(symbol) for symbol in affected}
        dispatch_attempted = desired <= dispatched if desired else True
        affected_ready = True
        missing_ticks: list[str] = []
        required_set = set(required_proof or affected)
        for symbol in sorted(required_set):
            token = affected.get(symbol)
            sub_gen = sub_generations.get(symbol)
            tick_gen = tick_generations.get(symbol)
            receipt_mono = tick_monos.get(symbol)
            started_mono = float(self._ws_restart_started_at or 0.0)
            timeout_seconds = float(self._ws_recovery_timeout_sec or 15.0)
            receipt_fresh = (
                receipt_mono is not None
                and receipt_mono >= started_mono
                and 0.0 <= now_value - receipt_mono <= timeout_seconds
            )
            has_tick = (
                token is not None
                and token in desired
                and token in confirmed
                and sub_gen is not None
                and tick_gen is not None
                and tick_gen == sub_gen
                and current_tokens.get(symbol) == token
                and receipt_fresh
            )
            if not has_tick:
                affected_ready = False
                missing_ticks.append(symbol)
        reason = "ok"
        terminal_state = state
        if not inflight and state not in {"failed", "recovered"}:
            terminal_state = state
        elif not connected:
            reason = "websocket_not_connected"
            terminal_state = "waiting_for_connection"
        elif desired and unresolved:
            reason = "affected_token_mapping_incomplete"
            terminal_state = "waiting_for_subscriptions"
        elif desired and not affected:
            reason = "affected_token_mapping_incomplete"
            terminal_state = "waiting_for_subscriptions"
        elif not dispatch_attempted:
            reason = "resubscription_not_attempted"
            terminal_state = "waiting_for_subscriptions"
        elif not affected_ready:
            reason = "waiting_for_current_generation_ticks"
            terminal_state = "waiting_for_first_ticks"
        if (
            inflight
            and deadline is not None
            and now_value >= deadline
            and reason != "ok"
        ):
            self._fail_ws_recovery(reason)
            terminal_state = "failed"
            inflight = False
        elif inflight and reason == "ok":
            with self._ws_restart_lock:
                self._ws_restart_state = "recovered"
                self._ws_restart_inflight = False
                self._ws_restart_started_at = None
                self._ws_restart_deadline_mono = None
                self._ws_restart_fail_reason = None
                self._zombie_restart_failures = 0
            terminal_state = "recovered"
            inflight = False
        elif inflight:
            with self._ws_restart_lock:
                self._ws_restart_state = terminal_state
        return {
            "ok": reason == "ok",
            "reason": reason,
            "state": terminal_state,
            "inflight": inflight,
            "restart_generation": restart_generation,
            "connected": connected,
            "desired_tokens": sorted(desired),
            "dispatched_tokens": sorted(dispatched),
            "confirmed_tokens": sorted(confirmed),
            "dispatch_attempted": dispatch_attempted,
            "affected_symbols": sorted(affected),
            "unresolved_tokens": sorted(unresolved),
            "missing_current_generation_ticks": missing_ticks,
            "required_symbols_proof": sorted(required_set),
        }

    def _start_rest_poll(self) -> None:
        if self._rest_poll_thread is not None and self._rest_poll_thread.is_alive():
            return
        self._rest_poll_stop.clear()
        self._rest_poll_thread = threading.Thread(
            target=self._rest_poll_loop,
            name="mdm-rest-poll",
            daemon=True,
        )
        self._rest_poll_thread.start()

    def _rest_poll_loop(self) -> None:
        """High-frequency batched polling loop (Production-Grade).

        Optimized for <500ms latency. Batches requests and uses smart sleep.
        Includes self-healing logic for session expiry and rate limits.
        """
        # SCOUT CONFIGURATION: 0.5s target interval
        target_interval = 1.5
        self._logger.info(
            f"🚀 Scout Polling Started. Target Interval: {target_interval}s",
            extra={"event": "scout_poll_started"},
        )

        # Move margin checks to a slower cadence (60s) to prevent blocking ticks
        last_margin_refresh = 0.0
        margin_interval = 60.0
        consecutive_errors = 0
        last_ws_healthy: bool | None = None
        last_poll_active: bool | None = None

        while not self._rest_poll_stop.is_set():
            loop_start = time.time()

            ws_healthy = self._is_ws_healthy()
            poll_active = bool(self._rest_poll_enabled) and (not ws_healthy)
            if ws_healthy and last_ws_healthy is not True:
                self._logger.info("WS HEALTHY")
            if poll_active and last_poll_active is not True:
                self._logger.info("POLLING ACTIVE")
            last_ws_healthy = ws_healthy
            last_poll_active = poll_active
            if not poll_active:
                if self._rest_poll_stop.wait(1.0):
                    break
                continue

            try:
                # 1. Throttled Margin Refresh (Non-Blocking Priority)
                if (loop_start - last_margin_refresh) > margin_interval:
                    try:
                        self.refresh_margin_snapshot()
                        last_margin_refresh = loop_start
                    except Exception as exc:
                        self._logger.error(f"Margin refresh failed: {exc}")

                # 2. Identify Symbols
                symbols = self._symbols_for_poll()
                if not symbols:
                    # Idle wait if nothing to track
                    if self._rest_poll_stop.wait(1.0):
                        break
                    continue

                # 3. Batch Fetch (Critical Optimization)
                # Zerodha accepts up to 500 symbols per call. using 200 for safety.
                batch_size = 200
                for i in range(0, len(symbols), batch_size):
                    if self._rest_poll_stop.is_set():
                        break

                    batch = symbols[i : i + batch_size]
                    try:
                        # Fetch all quotes in ONE HTTP call
                        quotes = self._broker.quote_any(batch) or {}
                        arrival_time = time.time()

                        # Ingest immediately
                        for symbol, data in quotes.items():
                            # CRITICAL: Inject local timestamp for Stale Data logic
                            data["_local_timestamp"] = arrival_time
                            self.ingest_rest_quote(symbol, data)

                        # Success: reset error counters and recover quote API.
                        consecutive_errors = 0
                        if not self._quote_api_available:
                            self._mark_quote_api_status(available=True, error=None)

                    except Exception as exc:
                        # [FIX] Handle Batch-Level Failures
                        self._logger.warning(
                            f"Batch poll failed for {len(batch)} symbols: {exc}",
                            extra={"event": "scout_batch_fail"},
                        )
                        raise  # Re-raise to trigger main loop error handling logic below

            except Exception as exc:
                error_msg = str(exc).lower()
                consecutive_errors += 1

                # Degrade REST quote polling on auth/session errors without killing
                # the process so WebSocket feeds and active position protection live.
                if (
                    "403" in error_msg
                    or "401" in error_msg
                    or "unauthorized" in error_msg
                    or "access denied" in error_msg
                ):
                    backoff = min(60.0, 5.0 * max(1, consecutive_errors))
                    self._mark_quote_api_status(available=False, error=str(exc))
                    self._logger.critical(
                        "Scout REST auth degraded (retry in %.1fs): %s",
                        backoff,
                        exc,
                        extra={
                            "event": "scout_session_auth_degraded",
                            "error": str(exc),
                            "backoff": backoff,
                        },
                    )
                    if self._rest_poll_stop.wait(backoff):
                        break
                    continue

                # [FIX 2] Handle Rate Limits Gracefully
                elif "rate limit" in error_msg or "429" in error_msg:
                    self._logger.warning(
                        "⚠️ Rate Limit Hit! Cooling down Scout Poller...",
                        extra={"event": "scout_rate_limit"},
                    )
                    target_interval = min(
                        5.0, target_interval + 0.5
                    )  # Permanently slow down
                    if self._rest_poll_stop.wait(5.0):
                        break
                    continue

                # [FIX 3] Exponential Backoff for Network Blips
                else:
                    backoff = min(30.0, 0.5 * (2**consecutive_errors))
                    self._logger.error(
                        f"Scout Loop Error (Attempt {consecutive_errors}): {exc}",
                        exc_info=True,
                        extra={"event": "scout_critical_error", "backoff": backoff},
                    )
                    if self._rest_poll_stop.wait(backoff):
                        break
                    continue

            # 4. Smart Sleep (Maintain Rhythm)
            elapsed = time.time() - loop_start
            sleep_time = max(0.0, target_interval - elapsed)

            if self._rest_poll_stop.wait(sleep_time):
                break

    def _symbols_for_poll(self) -> list[str]:
        """Derive poll candidates across subscribers, cache, and tracking.

        Args:
            None.

        Returns:
            Ordered list of symbols selected for REST polling.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered _symbols_for_poll",
            extra={"event": "mdm_symbols_for_poll_enter"},
        )
        try:
            with self._lock:
                candidates = set(self._subscribers.keys())
                if not candidates:
                    candidates.update(self._latest_ticks.keys())
                candidates.update(self._tracked_symbols)
            ordered = sorted(symbol for symbol in candidates if symbol)
            now_dt = datetime.now(timezone.utc)
            if self._active_subscribed_symbols or self._tracked_symbols:
                ordered = self._poll_candidates(now_dt)
            else:
                ordered = [
                    sym for sym in ordered if self._should_poll_symbol(sym, now_dt)
                ]
            limit = self._rest_poll_max_symbols
            if limit > 0 and len(ordered) > limit:
                self._logger.debug(
                    "Condition met: mdm_symbols_for_poll_limited",
                    extra={
                        "event": "mdm_symbols_for_poll_limited",
                        "limit": limit,
                        "count": len(ordered),
                    },
                )
                ordered = ordered[:limit]
            ceiling = self._poll_batch_ceiling
            if ceiling > 0 and len(ordered) > ceiling:
                ordered = ordered[:ceiling]
            filtered: list[str] = []
            for sym in ordered:
                if self.is_context_symbol_suspended(sym):
                    continue
                if self._is_nifty_future_symbol_expired(sym):
                    self._logger.warning(
                        "EXPIRED_FUTURE_SUPPRESSED symbol=%s stage=symbols_for_poll",
                        sym,
                        extra={
                            "event": "EXPIRED_FUTURE_SUPPRESSED",
                            "symbol": sym,
                            "stage": "symbols_for_poll",
                        },
                    )
                    continue
                filtered.append(sym)
            return filtered
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in _symbols_for_poll: %s",
                exc,
                extra={"event": "mdm_symbols_for_poll_error"},
                exc_info=exc,
            )
            return []

    def ensure_tracking(
        self, symbol: str, *, seed: bool = True, subscribe: bool = True
    ) -> bool:
        """Ensure *symbol* is tracked for REST polling and optional seeding.

        Args:
            symbol: Trading symbol identifier to watch.
            seed: Flag indicating whether to seed the cache from broker REST.
            subscribe: Whether to request WS subscription intent for symbol.

        Returns:
            ``True`` when the symbol was accepted for tracking, else ``False``.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered ensure_tracking",
            extra={"event": "mdm_ensure_tracking_enter", "symbol": symbol},
        )
        sym = enforce_canonical(normalize_symbol(str(symbol or "")))
        if not sym:
            self._logger.info(
                "Condition met: mdm_ensure_tracking_blank",
                extra={"event": "mdm_ensure_tracking_blank"},
            )
            return False
        if sym.count(":") != 1:
            raise RuntimeError(f"Malformed canonical symbol: {sym}")
        if self._is_nifty_future_symbol_expired(sym):
            active = self.get_active_nifty_future_symbol_cached()
            if active and self._canonical_symbol(active) != sym:
                self.rotate_active_nifty_future_context(
                    sym, active, reason="ensure_tracking_expired_future"
                )
            self._logger.warning(
                "EXPIRED_FUTURE_SUPPRESSED symbol=%s active=%s stage=ensure_tracking",
                sym,
                active,
                extra={
                    "event": "EXPIRED_FUTURE_SUPPRESSED",
                    "symbol": sym,
                    "active_symbol": active,
                    "stage": "ensure_tracking",
                },
            )
            return False
        try:
            with self._lock:
                self._tracked_symbols.add(sym)
            self._logger.info(
                "Condition met: mdm_tracking_added",
                extra={"event": "mdm_tracking_added", "symbol": sym},
            )
            if subscribe and self._is_ws_healthy():
                self.request_symbol_subscription(sym)
            if seed and not self._seed_completed and not self._is_ws_healthy():
                if sym not in self._seeded_symbols:
                    seeded = self._seed_quote_from_broker(sym)
                    if seeded:
                        self._seeded_symbols.add(sym)
                        self._logger.info(
                            "Condition met: mdm_seed_success",
                            extra={"event": "mdm_seed_success", "symbol": sym},
                        )
            return True
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in ensure_tracking: %s",
                exc,
                extra={"event": "mdm_ensure_tracking_error", "symbol": sym},
                exc_info=exc,
            )
            return False

    def untrack(self, symbol: str) -> bool:
        """Remove *symbol* from the REST polling tracking set if present.

        Args:
            symbol: Trading symbol identifier to remove.

        Returns:
            ``True`` if the symbol was tracked prior to removal, else ``False``.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered untrack",
            extra={"event": "mdm_untrack_enter", "symbol": symbol},
        )
        sym = enforce_canonical(normalize_symbol(str(symbol or "")))
        if not sym:
            self._logger.info(
                "Condition met: mdm_untrack_blank",
                extra={"event": "mdm_untrack_blank"},
            )
            return False
        if sym.count(":") != 1:
            raise RuntimeError(f"Malformed canonical symbol: {sym}")
        try:
            with self._lock:
                existed = sym in self._tracked_symbols
                self._tracked_symbols.discard(sym)
            self._logger.info(
                "Condition met: mdm_tracking_removed",
                extra={
                    "event": "mdm_tracking_removed",
                    "symbol": sym,
                    "existed": existed,
                },
            )
            return existed
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in untrack: %s",
                exc,
                extra={"event": "mdm_untrack_error", "symbol": sym},
                exc_info=exc,
            )
            return False

    def list_tracked(self) -> list[str]:
        """Return the sorted list of currently tracked symbols.

        Args:
            None.

        Returns:
            Sorted list of tracked symbol identifiers.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered list_tracked",
            extra={"event": "mdm_list_tracked_enter"},
        )
        try:
            with self._lock:
                snapshot = sorted(self._tracked_symbols)
            return snapshot
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in list_tracked: %s",
                exc,
                extra={"event": "mdm_list_tracked_error"},
                exc_info=exc,
            )
            return []

    def _looks_like_option(self, symbol: str) -> bool:
        """Return whether *symbol* resembles an option or future contract.

        Args:
            symbol: Trading symbol candidate.

        Returns:
            ``True`` when the symbol appears to be a derivative contract.
            ``False`` otherwise.

        Raises:
            None.
        """

        normalized = (symbol or "").upper()
        return "FUT" in normalized or normalized.endswith(("CE", "PE"))

    def is_tracked(self, symbol: str) -> bool:
        """Return ``True`` if *symbol* is currently tracked for polling.

        Args:
            symbol: Trading symbol identifier to inspect.

        Returns:
            Boolean indicating tracking membership.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered is_tracked",
            extra={"event": "mdm_is_tracked_enter", "symbol": symbol},
        )
        try:
            sym = enforce_canonical(normalize_symbol(str(symbol or "")))
            if not sym:
                return False
            with self._lock:
                return sym in self._tracked_symbols
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in is_tracked: %s",
                exc,
                extra={"event": "mdm_is_tracked_error", "symbol": symbol},
                exc_info=exc,
            )
            return False

    def tracked_snapshot(self) -> list[str]:
        """Return a snapshot of tracked symbols for UI layers.

        Args:
            None.

        Returns:
            Sorted list of tracked symbol identifiers.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered tracked_snapshot",
            extra={"event": "mdm_tracked_snapshot_enter"},
        )
        try:
            return self.list_tracked()
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in tracked_snapshot: %s",
                exc,
                extra={"event": "mdm_tracked_snapshot_error"},
                exc_info=exc,
            )
            return []

    def _seed_quote_from_broker(self, symbol: str) -> bool:
        """Fetch a single REST quote for *symbol* and seed the cache once."""
        self._logger.debug(
            "Entered _seed_quote_from_broker",
            extra={"event": "mdm_seed_quote_enter", "symbol": symbol},
        )
        outcome = "failure"

        try:
            symbol = enforce_canonical(normalize_symbol(str(symbol)))
            if symbol.count(":") != 1:
                raise RuntimeError(f"Malformed canonical symbol: {symbol}")
            broker = getattr(self, "_broker", None)
            if broker is None or not hasattr(broker, "get_quote"):
                return False
            if self._is_ws_healthy():
                return False
            if symbol in self._seeded_symbols:
                return False

            payload = broker.get_quote(symbol)
            if not isinstance(payload, Mapping) or not payload:
                return False

            quote_payload = payload
            naked_symbol = symbol.split(":", 1)[-1]
            if symbol in payload and isinstance(payload.get(symbol), Mapping):
                quote_payload = cast(Mapping[str, Any], payload[symbol])
            elif naked_symbol in payload and isinstance(
                payload.get(naked_symbol), Mapping
            ):
                quote_payload = cast(Mapping[str, Any], payload[naked_symbol])

            token = (
                quote_payload.get("instrument_token")
                or quote_payload.get("token")
                or payload.get("instrument_token")
                or payload.get("token")
            )
            ltp = _coerce_positive_float(
                quote_payload.get("last_price")
                or quote_payload.get("ltp")
                or quote_payload.get("LastTradedPrice")
            )
            depth = (
                quote_payload.get("depth")
                if isinstance(quote_payload.get("depth"), Mapping)
                else {}
            )
            buy_levels = depth.get("buy") if isinstance(depth, Mapping) else []
            sell_levels = depth.get("sell") if isinstance(depth, Mapping) else []
            buy_top = (
                buy_levels[0] if isinstance(buy_levels, list) and buy_levels else {}
            )
            sell_top = (
                sell_levels[0] if isinstance(sell_levels, list) and sell_levels else {}
            )
            bid = _coerce_positive_float(
                quote_payload.get("bid")
                or quote_payload.get("best_bid")
                or quote_payload.get("buy_price")
                or buy_top.get("price")
            )
            ask = _coerce_positive_float(
                quote_payload.get("ask")
                or quote_payload.get("best_ask")
                or quote_payload.get("sell_price")
                or sell_top.get("price")
            )
            bid_qty = _coerce_int(
                quote_payload.get("bid_qty")
                or quote_payload.get("buy_qty")
                or quote_payload.get("buy_quantity")
                or buy_top.get("quantity")
            )
            ask_qty = _coerce_int(
                quote_payload.get("ask_qty")
                or quote_payload.get("sell_qty")
                or quote_payload.get("sell_quantity")
                or sell_top.get("quantity")
            )
            spread = None
            mid = None
            if bid is not None and ask is not None and ask > bid:
                spread = ask - bid
                mid = (ask + bid) / 2.0

            now_ts = pd.Timestamp.utcnow()
            tick = {
                "symbol": symbol,
                "ltp": ltp,
                "last_price": ltp,
                "bid": bid,
                "ask": ask,
                "best_bid": bid,
                "best_ask": ask,
                "bid_qty": bid_qty,
                "ask_qty": ask_qty,
                "buy_qty": bid_qty,
                "sell_qty": ask_qty,
                "mid": mid,
                "spread": spread,
                "depth": depth,
                "depth_available": bool(buy_levels or sell_levels),
                "tradable_quote": bool(
                    bid is not None and ask is not None and bid > 0 and ask > bid
                ),
                "timestamp": now_ts.isoformat(),
                "timestamp_ms": float(now_ts.timestamp() * 1000.0),
                "received_at": time.time(),
                "source": "rest",
            }
            if token is not None:
                tick["instrument_token"] = int(token)
                tick["token"] = int(token)

            if ltp is not None:
                self._emit_tick(symbol, tick, source="rest")
            else:
                with self._lock:
                    self._latest_ticks[symbol] = tick
                    self._last_tick_source[symbol] = "rest"
            self._seeded_symbols.add(symbol)
            self._seed_completed = True
            outcome = "success"
            return True

        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in _seed_quote_from_broker: %s",
                exc,
                extra={"event": "mdm_seed_quote_error", "symbol": symbol},
                exc_info=exc,
            )
            return False
        finally:
            try:
                METRICS.record_mdm_rest_seed(symbol=symbol, outcome=outcome)
            except Exception as metric_exc:  # noqa: BLE001
                self._logger.debug(
                    "mdm_seed_metric_failed",
                    extra={
                        "event": "mdm_seed_metric_failed",
                        "symbol": symbol,
                        "error": str(metric_exc),
                    },
                )

    def get_quote(self, symbol: str) -> dict[str, Any] | None:
        """Return the most recent normalized quote for *symbol*.

        Args:
            symbol: Trading symbol identifier.

        Returns:
            Latest cached quote dictionary if present, else ``None``.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered get_quote",
            extra={"event": "mdm_get_quote_enter", "symbol": symbol},
        )
        canonical_symbol = self._canonical_symbol(symbol)
        try:
            latest = self.get_latest_tick(canonical_symbol)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in get_quote: %s",
                exc,
                extra={
                    "event": "mdm_get_quote_failed",
                    "symbol": canonical_symbol,
                    "error": str(exc),
                },
            )
            return None
        if latest is None:
            return None
        # Read-only: freshness and mid-price age are stamped on accepted
        # ingress, not by a consumer repeatedly requesting the same quote.
        return dict(latest)

    def resolve_active_nifty_future_symbol(
        self, now: datetime | None = None
    ) -> str | None:
        """Return active future from committed basket only; InstrumentManager owns selection."""
        return self.get_active_nifty_future_symbol_cached(now=now)

    def get_active_nifty_future_symbol_cached(
        self, *, now: datetime | None = None, ttl_seconds: float = 30.0
    ) -> str | None:
        basket = getattr(self, "_active_contract_basket", None)
        symbol = self._basket_value(basket, "futures_symbol", None)
        canonical = canonical_nifty_future_symbol(symbol)
        if canonical:
            return self._canonical_symbol(canonical)
        # Pre-commit, the basket has no futures_symbol yet; this method is polled
        # many times during startup. The app-level resolver handles the fallback
        # (FUTURES_CONTEXT_RESOLVED_FROM_INSTRUMENTS), so emit at most once per
        # minute instead of flooding the log on every call.
        log_throttled(
            self._logger,
            "futures_context_unavailable_basket_missing",
            "FUTURES_CONTEXT_UNAVAILABLE_BASKET_MISSING",
            interval_sec=60.0,
            level=logging.WARNING,
            extra={"event": "FUTURES_CONTEXT_UNAVAILABLE_BASKET_MISSING"},
        )
        return None

    def _set_active_nifty_future_cache(
        self, symbol: str, *, ttl_seconds: float = 30.0
    ) -> str:
        return self._canonical_symbol(symbol)

    def _resolve_active_nifty_future_from_instruments(
        self, instruments: Iterable[Mapping[str, Any]], now: datetime | None = None
    ) -> str | None:
        raise RuntimeError(
            "MDM does not resolve active futures from instruments; use InstrumentManager basket"
        )

    def maybe_rotate_nifty_futures_context(
        self,
        current_symbol: str | None,
        *,
        reason: str,
        trace_id: str | None = None,
        now: datetime | None = None,
    ) -> str | None:
        return self.maybe_rotate_nifty_futures_context_result(
            current_symbol,
            reason=reason,
            trace_id=trace_id,
            now=now,
        ).symbol

    def maybe_rotate_nifty_futures_context_result(
        self,
        current_symbol: str | None,
        *,
        reason: str,
        trace_id: str | None = None,
        now: datetime | None = None,
        selected_option_symbols: Sequence[str] | None = None,
    ) -> FuturesContextRotationResult:
        active = self.get_active_nifty_future_symbol_cached(now=now)
        source = "basket"
        if not active:
            self._logger.warning(
                "FUTURES_CONTEXT_STALE_OR_UNRESOLVED current_symbol=%s reason=%s",
                current_symbol,
                reason,
                extra={
                    "event": "FUTURES_CONTEXT_STALE_OR_UNRESOLVED",
                    "current_symbol": current_symbol,
                    "reason": reason,
                    "trace_id": trace_id,
                    "source": "unresolved",
                },
            )
            return FuturesContextRotationResult(
                None, current_symbol, False, True, reason, "unresolved"
            )
        if current_symbol and self._canonical_symbol(
            current_symbol
        ) == self._canonical_symbol(active):
            self.purge_stale_nifty_futures(active, reason=reason)
            return FuturesContextRotationResult(
                current_symbol, current_symbol, False, False, reason, source
            )
        old_symbol = current_symbol
        self.rotate_active_nifty_future_context(
            old_symbol, active, reason=reason, trace_id=trace_id
        )
        self.purge_stale_nifty_futures(active, reason=reason)
        self._logger.warning(
            "FUTURES_CONTEXT_SYMBOL_ROTATED old_symbol=%s new_symbol=%s reason=%s",
            old_symbol,
            active,
            reason,
            extra={
                "event": "FUTURES_CONTEXT_SYMBOL_ROTATED",
                "old_symbol": old_symbol,
                "new_symbol": active,
                "reason": reason,
                "trace_id": trace_id,
                "source": source,
            },
        )
        return FuturesContextRotationResult(
            active, old_symbol, True, False, reason, source
        )

    def _is_nifty_future_symbol_expired(
        self, symbol: str, *, now: datetime | None = None
    ) -> bool:
        canonical = canonical_nifty_future_symbol(symbol)
        if not canonical:
            return False
        active = self.get_active_nifty_future_symbol_cached(now=now)
        if active:
            return canonical_nifty_future_symbol(active) != canonical
        return is_nifty_future_expired(canonical, now=now)

    def purge_stale_nifty_futures(
        self,
        active_symbol: str | None = None,
        *,
        reason: str = "active_future_rotation",
    ) -> list[int]:
        """Purge stale NIFTY futures symbols/tokens from runtime subscription state."""
        active = canonical_nifty_future_symbol(
            active_symbol
        ) or canonical_nifty_future_symbol(self.get_active_nifty_future_symbol_cached())
        if not active:
            return []

        stale_symbols: set[str] = set()
        stale_tokens: set[int] = set()

        def _mark_symbol(value: Any) -> None:
            canonical = canonical_nifty_future_symbol(value)
            if canonical and canonical != active:
                stale_symbols.add(canonical)

        def _mark_token(value: Any) -> None:
            try:
                token_int = int(value)
            except (TypeError, ValueError):
                return
            if token_int > 0:
                stale_tokens.add(token_int)

        with self._lock:
            # Subscription cleanup must scale with the live runtime universe, not
            # the full instrument catalogue. _token_by_symbol and
            # _symbol_by_token can contain ~50k instruments in production;
            # scanning those maps for every subscription request blocked the
            # asyncio loop during startup.
            runtime_symbols: set[str] = set(self._tracked_symbols)
            runtime_symbols.update(self._active_subscribed_symbols)
            for cache_name in (
                "_latest_ticks",
                "_tick_cache",
                "_last_tick_snapshot",
                "_history",
            ):
                cache = getattr(self, cache_name, {})
                if isinstance(cache, dict):
                    runtime_symbols.update(str(symbol) for symbol in cache.keys())

            runtime_tokens: set[int] = set()
            for token_set_name in (
                "_desired_tokens",
                "_pending_subscription_tokens",
                "_pending_subscriptions",
                "_dispatched_subscriptions",
                "_confirmed_subscriptions",
            ):
                values: Iterable[Any] = getattr(self, token_set_name, set()) or set()
                for value in values:
                    try:
                        token_int = int(value)
                    except (TypeError, ValueError):
                        continue
                    if token_int > 0:
                        runtime_tokens.add(token_int)

            for token_int in runtime_tokens:
                mapped_symbol = self._symbol_by_token.get(
                    token_int
                ) or self._token_to_symbol.get(token_int)
                if mapped_symbol:
                    runtime_symbols.add(str(mapped_symbol))

            for symbol in runtime_symbols:
                _mark_symbol(symbol)

            reqs = dict(getattr(self, "_readiness_requirements", {}) or {})
            for key, value in list(reqs.items()):
                canonical = canonical_nifty_future_symbol(value)
                if canonical and canonical != active:
                    stale_symbols.add(canonical)
                    if key == "futures":
                        reqs[key] = active
                    else:
                        reqs.pop(key, None)
            reqs["futures"] = active
            self._readiness_requirements = reqs

            for symbol in list(stale_symbols):
                token = self._token_by_symbol.get(symbol) or self._symbol_to_token.get(
                    symbol
                )
                if token is not None:
                    _mark_token(token)
                self._tracked_symbols.discard(symbol)
                self._active_subscribed_symbols.discard(symbol)
                self._subscribers.pop(symbol, None)
                self._latest_ticks.pop(symbol, None)
                self._tick_cache.pop(symbol, None)
                self._last_tick_snapshot.pop(symbol, None)
                self._raw_tick_history.pop(symbol, None)
                self._ohlc.pop(self._bar_symbol_key(symbol), None)
                self._last_tick_time.pop(symbol, None)
                self._last_tick_ts.pop(symbol, None)
                self._last_tick_wallclock.pop(symbol, None)
                self._last_quote_ts_ms.pop(symbol, None)
                self._last_tick_source.pop(symbol, None)
                self._last_signature.pop(symbol, None)
                self._last_tick_hash.pop(symbol, None)
                self._symbols_with_tick.discard(symbol)
                self._ticks_received_per_symbol.pop(symbol, None)
                self._last_rest_refresh_attempt.pop(symbol, None)
                self._quote_direct_miss_count.pop(symbol, None)
                self._quote_direct_miss_until.pop(symbol, None)
                self._quote_direct_miss_reason.pop(symbol, None)
                mapped_token = self._token_by_symbol.pop(symbol, None)
                if mapped_token is not None:
                    _mark_token(mapped_token)
                mapped_token = self._symbol_to_token.pop(symbol, None)
                if mapped_token is not None:
                    _mark_token(mapped_token)
                self._suspended_context_symbols.add(symbol)
                self._suspended_context_symbol_until[symbol] = time.monotonic() + (
                    48.0 * 3600.0
                )

            for token in list(stale_tokens):
                mapped_symbol = self._symbol_by_token.get(
                    token
                ) or self._token_to_symbol.get(token)
                canonical = canonical_nifty_future_symbol(mapped_symbol)
                if canonical == active:
                    stale_tokens.discard(token)
                    continue
                self._symbol_by_token.pop(token, None)
                self._token_to_symbol.pop(token, None)
                self._desired_tokens.discard(token)
                self._pending_subscription_tokens.discard(token)
                self._pending_subscriptions.discard(token)
                self._dispatched_subscriptions.discard(token)
                self._confirmed_subscriptions.discard(token)
        ws_tokens: list[int] = []
        ws = self._ws
        if ws is not None:
            snapshot = getattr(ws, "tokens_snapshot", None)
            if callable(snapshot):
                try:
                    ws_tokens = [int(token) for token in snapshot()]
                except Exception:
                    ws_tokens = []
            else:
                raw_tokens = getattr(ws, "_tokens", set()) or set()
                ws_tokens = sorted(int(token) for token in raw_tokens)
        for token in list(ws_tokens):
            if token not in self._desired_tokens:
                stale_tokens.add(token)
        unknown_tokens: list[int] = []
        for token in sorted(self._desired_tokens):
            if self._resolve_symbol_for_token(int(token)) is None:
                unknown_tokens.append(int(token))
        # Log once with count + sample — never once per token (avoids log spam)
        if unknown_tokens:
            self._logger.warning(
                "UNKNOWN_TOKENS_IN_DESIRED_SUBSCRIPTIONS count=%d sample=%s",
                len(unknown_tokens),
                unknown_tokens[:20],
                extra={
                    "event": "UNKNOWN_TOKENS_IN_DESIRED_SUBSCRIPTIONS",
                    "count": len(unknown_tokens),
                    "sample": unknown_tokens[:20],
                },
            )
        purged_tokens = sorted(stale_tokens)
        if purged_tokens or any(
            token not in self._desired_tokens for token in ws_tokens
        ):
            self._reconcile_ws_subscriptions()
        # Log counts + small sample only — never log full token lists (noisy, useless)
        self._logger.info(
            "FUTURES_PURGE_STATE active=%s desired_tokens=%d ws_tokens=%d "
            "purged_tokens_count=%d unknown_tokens_count=%d unknown_tokens_sample=%s",
            active,
            len(self._desired_tokens),
            len(ws_tokens),
            len(purged_tokens),
            len(unknown_tokens),
            unknown_tokens[:20],
            extra={
                "event": "FUTURES_PURGE_STATE",
                "active_symbol": active,
                "desired_tokens": len(self._desired_tokens),
                "ws_tokens": len(ws_tokens),
                "purged_tokens_count": len(purged_tokens),
                "unknown_tokens_count": len(unknown_tokens),
                "unknown_tokens_sample": unknown_tokens[:20],
            },
        )
        hub = getattr(self, "data_hub", None) or getattr(self, "_data_hub", None)
        purge_hub = getattr(hub, "purge_symbol_aliases", None)
        if callable(purge_hub):
            purge_hub(symbols=sorted(stale_symbols), tokens=purged_tokens)
        if stale_symbols or purged_tokens:
            purge_key = (
                active,
                tuple(sorted(purged_tokens)),
                tuple(sorted(stale_symbols)),
            )
            repeated = getattr(self, "_last_futures_purge_key", None) == purge_key
            self._last_futures_purge_key = purge_key
            self._logger.log(
                logging.DEBUG if repeated else logging.WARNING,
                "FUTURES_STALE_SUBSCRIPTION_PURGED active=%s purged_symbols_count=%d purged_tokens_count=%d reason=%s repeated=%s",
                active,
                len(stale_symbols),
                len(purged_tokens),
                reason,
                repeated,
                extra={
                    "event": "FUTURES_STALE_SUBSCRIPTION_PURGED",
                    "active_symbol": active,
                    "repeated": repeated,
                    "purged_symbols_count": len(stale_symbols),
                    "purged_symbols_sample": sorted(stale_symbols)[:10],
                    "purged_tokens_count": len(purged_tokens),
                    "purged_tokens_sample": purged_tokens[:10],
                    "reason": reason,
                },
            )
        return purged_tokens

    def rotate_active_nifty_future_context(
        self,
        old_symbol: str | None,
        new_symbol: str,
        *,
        reason: str,
        trace_id: str | None = None,
    ) -> None:
        old_canonical = self._canonical_symbol(old_symbol or "") if old_symbol else ""
        new_canonical = self._canonical_symbol(new_symbol)
        if not new_canonical:
            raise RuntimeError("rotate_active_nifty_future_context requires new_symbol")
        old_token_to_unsubscribe: int | None = None
        with self._lock:
            already_suspended_old = bool(
                old_canonical and old_canonical in self._suspended_context_symbols
            )
            if old_canonical and old_canonical != new_canonical:
                old_token = self._token_by_symbol.get(old_canonical)
                self._tracked_symbols.discard(old_canonical)
                self._active_subscribed_symbols.discard(old_canonical)
                self._subscribers.pop(old_canonical, None)
                self._latest_ticks.pop(old_canonical, None)
                self._tick_cache.pop(old_canonical, None)
                self._raw_tick_history.pop(old_canonical, None)
                self._ohlc.pop(self._bar_symbol_key(old_canonical), None)
                self._last_tick_time.pop(old_canonical, None)
                self._last_tick_wallclock.pop(old_canonical, None)
                self._last_quote_ts_ms.pop(old_canonical, None)
                self._last_tick_source.pop(old_canonical, None)
                self._last_signature.pop(old_canonical, None)
                self._last_tick_hash.pop(old_canonical, None)
                self._symbols_with_tick.discard(old_canonical)
                self._ticks_received_per_symbol.pop(old_canonical, None)
                self._last_rest_refresh_attempt.pop(old_canonical, None)
                self._quote_direct_miss_count.pop(old_canonical, None)
                self._quote_direct_miss_until.pop(old_canonical, None)
                self._quote_direct_miss_reason.pop(old_canonical, None)
                self._suspended_context_symbols.add(old_canonical)
                self._suspended_context_symbol_until[old_canonical] = (
                    time.monotonic() + (48.0 * 3600.0)
                )
                if old_token is not None:
                    old_token_int = int(old_token)
                    old_token_to_unsubscribe = old_token_int
                    if self._token_by_symbol.get(old_canonical) == old_token_int:
                        self._token_by_symbol.pop(old_canonical, None)
                    if self._symbol_to_token.get(old_canonical) == old_token_int:
                        self._symbol_to_token.pop(old_canonical, None)
                    if self._symbol_by_token.get(old_token_int) == old_canonical:
                        self._symbol_by_token.pop(old_token_int, None)
                    if self._token_to_symbol.get(old_token_int) == old_canonical:
                        self._token_to_symbol.pop(old_token_int, None)
                    self._desired_tokens.discard(old_token)
                    self._pending_subscription_tokens.discard(old_token)
                    self._pending_subscriptions.discard(old_token)
                    self._dispatched_subscriptions.discard(old_token)
                    self._confirmed_subscriptions.discard(old_token)
            self._tracked_symbols.add(new_canonical)
            self._suspended_context_symbols.discard(new_canonical)
            self._suspended_context_symbol_until.pop(new_canonical, None)
        if old_token_to_unsubscribe is not None:
            ws = self._ws
            if ws is not None and hasattr(ws, "unsubscribe_tokens"):
                try:
                    ws.unsubscribe_tokens([old_token_to_unsubscribe])
                except (RuntimeError, ValueError, TypeError):
                    self._logger.warning(
                        "FUTURES_CONTEXT_WS_UNSUBSCRIBE_FAILED symbol=%s token=%s",
                        old_canonical,
                        old_token_to_unsubscribe,
                        extra={
                            "event": "FUTURES_CONTEXT_WS_UNSUBSCRIBE_FAILED",
                            "symbol": old_canonical,
                            "token": old_token_to_unsubscribe,
                        },
                    )
        self.request_symbol_subscription(new_canonical)
        self._set_active_nifty_future_cache(new_canonical)
        reqs = dict(self._readiness_requirements)
        reqs["futures"] = new_canonical
        self._readiness_requirements = reqs
        self.purge_stale_nifty_futures(new_canonical, reason=reason)
        rotated = bool(old_canonical and old_canonical != new_canonical)
        if rotated and not already_suspended_old:
            self._logger.warning(
                "FUTURES_CONTEXT_ROTATED old=%s new=%s reason=%s",
                old_canonical or None,
                new_canonical,
                reason,
                extra={
                    "event": "FUTURES_CONTEXT_ROTATED",
                    "old_symbol": old_canonical or None,
                    "new_symbol": new_canonical,
                    "reason": reason,
                    "trace_id": trace_id,
                },
            )
        self._logger.info(
            "ACTIVE_FUTURE_READY symbol=%s reason=%s",
            new_canonical,
            reason,
            extra={
                "event": "ACTIVE_FUTURE_READY",
                "symbol": new_canonical,
                "reason": reason,
                "trace_id": trace_id,
            },
        )

    def get_symbol_snapshot(self, symbol: str) -> MarketSnapshot:
        """Return a unified MarketSnapshot for one symbol."""
        canonical = self._canonical_symbol(symbol)
        tick = self.get_latest_tick(canonical) or {}
        ltp = _coerce_float(tick.get("ltp") or tick.get("last_price"))
        bid, ask, _spread_pct, resolved_bid_ask_source = resolve_quote_bid_ask_spread(
            tick
        )
        mid = None
        if bid is not None and ask is not None and bid > 0 and ask > 0:
            mid = (float(bid) + float(ask)) / 2.0
        age = None
        event_epoch = self._tick_event_wallclock(tick)
        now_epoch = time.time()
        if (
            event_epoch is not None
            and 0.0 <= now_epoch - event_epoch
            and quote_timestamp_quality_allows_hard_readiness(tick)
        ):
            age = now_epoch - event_epoch
        with self._lock:
            source = str(
                self._last_tick_source.get(canonical) or tick.get("source") or "unknown"
            ).lower()
            recent_cutoff = time.time() - 60.0
            history = list(self._raw_tick_history.get(canonical, ()))
            real_ticks = sum(
                1
                for row in history
                if str(row.get("source") or source).lower() == "ws"
                and (self._tick_wallclock(row) or 0.0) >= recent_cutoff
            )
            receipts = self._live_ws_receipts_60s.get(canonical)
            if receipts is not None:
                cutoff = time.monotonic() - 60.0
                while receipts and receipts[0] < cutoff:
                    receipts.popleft()
                real_ticks = max(real_ticks, len(receipts))
            bars = self.get_ohlc_bars(canonical, limit=1)
        if ltp is None:
            latest_bar = bars[-1] if bars else {}
            candle_close = (
                _coerce_float(latest_bar.get("close"))
                if isinstance(latest_bar, Mapping)
                else None
            )
            if candle_close is not None and candle_close > 0:
                ltp = candle_close
                source = "ws_candle_fallback"
                self._logger.info(
                    "SPOT_SNAPSHOT_FROM_CANDLE_FALLBACK symbol=%s ltp=%s",
                    canonical,
                    round(candle_close, 4),
                    extra={
                        "event": "SPOT_SNAPSHOT_FROM_CANDLE_FALLBACK",
                        "symbol": canonical,
                        "ltp": candle_close,
                        "source": source,
                    },
                )
        latest = bars[-1] if bars else {}
        latest_candle_provisional = (
            bool(latest.get("provisional")) if isinstance(latest, Mapping) else False
        )
        latest_candle_synthetic = (
            bool(latest.get("synthetic")) if isinstance(latest, Mapping) else False
        )
        ohlc_valid = bool(bars)
        depth = tick.get("depth")
        depth_available = bool(
            isinstance(depth, Mapping) and depth.get("buy") and depth.get("sell")
        )
        bid_missing = bool(tick.get("bid_missing")) or bid is None or bid <= 0
        ask_missing = bool(tick.get("ask_missing")) or ask is None or ask <= 0
        bid_ask_source = str(
            tick.get("bid_ask_source")
            or resolved_bid_ask_source
            or ("market_depth" if depth_available else "missing")
        ).lower()
        source_ok = bid_ask_source in {
            "market_depth",
            "quote",
            "rest_quote",
            "ws_full",
            "depth",
            "top_level",
            "best_bid_ask",
        }
        quote_source = str(tick.get("source") or "").lower()
        rest_quote_source = quote_source in {"rest", "rest_quote", "quote"}
        tradable_quote = (
            (not bid_missing and not ask_missing)
            and source_ok
            and (self._quote_api_available or not rest_quote_source)
            and tick.get("tradable_quote") is not False
            and tick.get("hard_readiness_eligible") is not False
            and quote_timestamp_quality_allows_hard_readiness(tick)
        )
        snapshot = MarketSnapshot(
            symbol=str(symbol),
            canonical_symbol=canonical,
            ltp=ltp,
            bid=bid,
            ask=ask,
            mid=mid,
            tick_age_s=age,
            source=source,
            real_ticks_last_60s=real_ticks,
            latest_candle_provisional=latest_candle_provisional,
            latest_candle_synthetic=latest_candle_synthetic,
            ohlc_valid=ohlc_valid,
            depth_available=depth_available,
            bid_missing=bid_missing,
            ask_missing=ask_missing,
            bid_ask_source=bid_ask_source,
            tradable_quote=tradable_quote,
        )
        age_value = snapshot.tick_age_s
        stale_threshold = self._ltp_stale_threshold_for_symbol(canonical)
        if age_value is not None and age_value > stale_threshold:
            self._logger.debug(
                "MARKET_SNAPSHOT_STALE symbol=%s age=%s",
                canonical,
                round(age_value, 3),
            )
        else:
            self._logger.debug(
                "MARKET_SNAPSHOT_READY symbol=%s ltp=%s source=%s age=%s",
                canonical,
                snapshot.ltp,
                snapshot.source,
                round(age_value, 3) if age_value is not None else None,
            )
        return snapshot

    def get_orderbook(self, symbol: str, *, levels: int = 5) -> dict[str, Any] | None:
        """Return aggregated order book metrics for *symbol*."""

        self._logger.debug(
            "Entered get_orderbook",
            extra={
                "event": "mdm_get_orderbook_enter",
                "symbol": symbol,
                "levels": levels,
            },
        )
        normalized = self._canonical_symbol(symbol)
        if not normalized:
            self._logger.info(
                "Condition met: get_orderbook_missing_symbol",
                extra={"event": "mdm_get_orderbook_missing_symbol"},
            )
            return None
        depth_limit = levels if isinstance(levels, int) and levels > 0 else 5
        try:
            quote = self.get_quote(normalized)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in get_orderbook: %s",
                exc,
                extra={
                    "event": "mdm_get_orderbook_failed",
                    "symbol": normalized,
                    "error": str(exc),
                },
            )
            return None
        if not isinstance(quote, Mapping):
            return None
        depth = quote.get("depth")
        if not isinstance(depth, Mapping):
            return None
        buy_levels = _normalize_order_levels(depth.get("buy"), depth_limit)
        sell_levels = _normalize_order_levels(depth.get("sell"), depth_limit)
        if not buy_levels and not sell_levels:
            return None
        best_bid = buy_levels[0]["price"] if buy_levels else None
        best_ask = sell_levels[0]["price"] if sell_levels else None
        spread = None
        if best_bid is not None and best_ask is not None:
            spread = max(0.0, best_ask - best_bid)
        total_bid_qty = sum(level["quantity"] for level in buy_levels)
        total_ask_qty = sum(level["quantity"] for level in sell_levels)
        total_bid_notional = sum(
            level["quantity"] * level["price"] for level in buy_levels
        )
        total_ask_notional = sum(
            level["quantity"] * level["price"] for level in sell_levels
        )
        liquidity_score: float | None = None
        total_liquidity = total_bid_qty + total_ask_qty
        if spread is not None and spread > 0:
            liquidity_score = total_liquidity / spread
        elif total_liquidity > 0:
            liquidity_score = total_liquidity
        mid_price = None
        if best_bid is not None and best_ask is not None:
            mid_price = (best_bid + best_ask) / 2.0
        snapshot = {
            "symbol": normalized,
            "levels": depth_limit,
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread": spread,
            "mid": mid_price,
            "buy": buy_levels,
            "sell": sell_levels,
            "total_bid_qty": total_bid_qty,
            "total_ask_qty": total_ask_qty,
            "total_bid_notional": total_bid_notional,
            "total_ask_notional": total_ask_notional,
            "liquidity_score": liquidity_score,
            "timestamp_ms": self._now_ms(),
        }
        return snapshot

    @staticmethod
    def _bar_timestamp_key(row: Mapping[str, Any]) -> datetime | None:
        """Return UTC minute key using the canonical market timestamp policy."""

        ts = row.get("timestamp") if isinstance(row, Mapping) else None
        if ts is None and isinstance(row, Mapping):
            ts = row.get("date")
        try:
            market_ts = coerce_market_timestamp(ts)
        except (TypeError, ValueError, OSError):
            return None
        return (
            market_ts.tz_convert(timezone.utc)
            .floor("min")
            .to_pydatetime()
            .replace(second=0, microsecond=0)
        )

    @staticmethod
    def _completed_bar_precedence(row: Mapping[str, Any]) -> int:
        """Return deterministic precedence for duplicate completed candle timestamps."""

        if bool(row.get("provisional")):
            return -1
        source = str(row.get("source") or "").lower()
        if source in {"ws_candle", "live", "websocket", "ws"}:
            return 30
        if source in {"historical", "broker", "broker_history"}:
            return 20
        return 10

    @staticmethod
    def _normalize_bar_timestamp(
        row: Mapping[str, Any],
    ) -> tuple[datetime, datetime] | None:
        raw = row.get("timestamp")
        if raw is None:
            raw = row.get("date")
        if raw is None:
            return None
        try:
            market_ts = coerce_market_timestamp(raw).floor("min")
        except Exception:
            return None
        if pd.isna(market_ts):
            return None
        utc_key = market_ts.tz_convert("UTC").to_pydatetime()
        return utc_key, market_ts.to_pydatetime()

    def get_ohlc_bars(
        self, symbol: str, *, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return canonical finalized OHLC directly from CandleEngine.

        ``_ohlc`` is a compatibility/diagnostic projection only. Production
        readiness, hydration and strategy consumers must remain correct even
        when that projection is stale or absent.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")
        if limit == 0:
            return []
        normalized = self._canonical_symbol(symbol)
        try:
            engine = self.get_candle_engine(normalized)
            completed = list(engine.get_completed_bars() or [])
        except Exception:
            completed = []
        if completed:
            bars: list[dict[str, Any]] = []
            for raw in completed:
                if not isinstance(raw, Mapping):
                    continue
                row = dict(raw)
                if bool(row.get("provisional") or row.get("is_provisional")):
                    continue
                if row.get("is_complete") is False:
                    continue
                row.setdefault("symbol", normalized)
                row.setdefault("source", "candle_engine")
                bars.append(row)
            return bars[-limit:] if limit is not None else bars

        # Compatibility only for deliberately partial legacy/test objects
        # that never passed through the production constructor. A normally
        # initialized runtime never falls back to the projection.
        fully_initialized = hasattr(self, "_raw_tick_history") and hasattr(
            self, "_settings"
        )
        if fully_initialized:
            return []
        projection = getattr(self, "_ohlc", {}) or {}
        key = self._bar_symbol_key(normalized)
        rows = [dict(row) for row in projection.get(key, ()) or ()]
        return rows[-limit:] if limit is not None else rows

    def get_latest_closed_bar(self, symbol: str) -> dict[str, Any] | None:
        """Return the latest canonical finalized OHLC bar without exposing a forming candle."""
        bars = self.get_ohlc_bars(symbol, limit=1)
        return dict(bars[-1]) if bars else None

    def get_ohlc(self, symbol: str) -> list[dict[str, Any]]:
        """Return finalized candles for *symbol*. Args: symbol. Returns: list of candles. Raises: None."""
        return self.get_ohlc_bars(symbol)

    @property
    def market_data(self) -> dict[str, Any]:
        """Return derived market data snapshots such as OHLC bars."""

        snapshot: dict[str, Any] = {}
        with self._lock:
            ohlc_snapshot = {symbol: list(bars) for symbol, bars in self._ohlc.items()}
        for symbol, bars in ohlc_snapshot.items():
            snapshot[f"{symbol}_bars"] = bars
        return snapshot

    def _candidate_quote_keys(self, symbol: str) -> list[str | int]:
        """Return ordered broker keys for fetching quotes.

        Args:
            symbol: Trading symbol identifier provided by the caller.

        Returns:
            list[str | int]: Prioritised keys suitable for broker quote APIs.

        Raises:
            None.
        """

        raw_symbol = str(symbol or "").strip()
        if raw_symbol.isdigit():
            return [int(raw_symbol)]
        normalized = self._canonical_symbol(raw_symbol)
        if not normalized:
            return []
        base_symbol = normalized.split(":", 1)[-1]
        initial: list[str | int] = []
        if ":" in normalized:
            initial.append(normalized)
            if base_symbol:
                initial.append(base_symbol)
                if self._looks_like_option(base_symbol):
                    initial.append(f"NFO:{base_symbol}")
                else:
                    initial.append(f"NSE:{base_symbol}")
        else:
            if self._looks_like_option(base_symbol):
                initial.append(f"NFO:{base_symbol}")
            else:
                initial.append(f"NSE:{base_symbol}")
            initial.append(base_symbol)
        resolver = getattr(self, "_resolver", None)
        lookup_keys: list[str] = []
        if normalized:
            lookup_keys.append(normalized)
        if base_symbol and base_symbol not in lookup_keys:
            lookup_keys.append(base_symbol)
        for key in lookup_keys:
            if resolver is None:
                break
            try:
                meta = resolver.lookup(key)
            except Exception as exc:  # noqa: BLE001
                self._logger.info(
                    "resolver_lookup_failed",
                    extra={"symbol": key, "error": str(exc)},
                )
                continue
            if not isinstance(meta, Mapping):
                continue
            tradingsymbol = str(meta.get("tradingsymbol") or "").upper()
            exchange = str(meta.get("exchange") or "NFO").upper()
            token = meta.get("instrument_token") or meta.get("token")
            if tradingsymbol:
                initial.append(tradingsymbol)
                initial.append(f"{exchange}:{tradingsymbol}")
            if token is not None:
                try:
                    initial.append(int(token))
                except (TypeError, ValueError):
                    self._logger.info(
                        "resolver_token_invalid",
                        extra={"symbol": key, "token": token},
                    )
        seen: set[str | int] = set()
        ordered: list[str | int] = []
        for candidate in initial:
            if candidate in seen or candidate in {"", None}:
                continue
            seen.add(candidate)
            ordered.append(candidate)

        if not ordered:
            # mapping failure — surface immediately rather than silently fallback
            self._logger.error(
                "Token-to-symbol mapping empty",
                extra={"initial": initial, "lookup_keys": lookup_keys},
                exc_info=False,
            )
            raise ValueError(
                f"Token-to-symbol mapping failed for input: {initial[:10]}"
            )
        return ordered

    def _broker_quote_any(self, key: str | int) -> dict[str, Any] | None:
        """Fetch a quote for the provided broker key.

        Args:
            key: Broker symbol or token accepted by the broker client.

        Returns:
            dict[str, Any] | None: Quote dictionary when available.

        Raises:
            None.
        """

        broker = getattr(self, "_broker", None)
        if broker is None:
            return None
        normalized_key: str | int = key
        if isinstance(key, str) and not key.strip().isdigit():
            normalized_key = self._canonical_symbol(key)
        return self._broker_quote(broker, normalized_key)

    def _broker_quote(
        self, broker: Any, broker_symbol: str | int
    ) -> dict[str, Any] | None:
        """Fetch quote via broker.quote/get_quote variants. Args: broker + symbol. Returns: quote dict or None. Raises: none."""
        try:
            aliases: list[str] = []
            if isinstance(broker_symbol, int):
                aliases.append(str(int(broker_symbol)))
            else:
                aliases.extend(
                    [
                        str(broker_symbol),
                        str(broker_symbol).upper(),
                        str(broker_symbol).split(":", 1)[-1],
                    ]
                )
            quote_fn = getattr(broker, "quote", None)
            if callable(quote_fn):
                raw_quote = quote_fn([broker_symbol])  # type: ignore[arg-type]
                if isinstance(raw_quote, Mapping):
                    for alias in aliases:
                        payload = raw_quote.get(alias)
                        if isinstance(payload, Mapping):
                            self._mark_quote_api_status(available=True)
                            return dict(payload)
                    for payload in raw_quote.values():
                        if isinstance(payload, Mapping):
                            self._mark_quote_api_status(available=True)
                            return dict(payload)
            get_quote_fn = getattr(broker, "get_quote", None)
            if callable(get_quote_fn):
                for arg in ([broker_symbol], broker_symbol):
                    raw_quote = get_quote_fn(arg)  # type: ignore[misc]
                    if isinstance(raw_quote, Mapping):
                        for alias in aliases:
                            payload = raw_quote.get(alias)
                            if isinstance(payload, Mapping):
                                self._mark_quote_api_status(available=True)
                                return dict(payload)
                        if any(
                            key in raw_quote
                            for key in ("ltp", "last_price", "bid", "ask")
                        ):
                            self._mark_quote_api_status(available=True)
                            return dict(raw_quote)
                        for payload in raw_quote.values():
                            if isinstance(payload, Mapping):
                                self._mark_quote_api_status(available=True)
                                return dict(payload)
            quote_any_fn = getattr(broker, "quote_any", None)
            if callable(quote_any_fn):
                raw_any = quote_any_fn([broker_symbol])  # type: ignore[arg-type]
                if isinstance(raw_any, Mapping):
                    for alias in aliases:
                        payload = raw_any.get(alias)
                        if isinstance(payload, Mapping):
                            self._mark_quote_api_status(available=True)
                            return dict(payload)
                    for payload in raw_any.values():
                        if isinstance(payload, Mapping):
                            self._mark_quote_api_status(available=True)
                            return dict(payload)
            if isinstance(broker_symbol, int):
                get_quote_by_token = getattr(broker, "get_quote_by_token", None)
                if callable(get_quote_by_token):
                    raw_token_quote = get_quote_by_token(int(broker_symbol))
                    if isinstance(raw_token_quote, Mapping):
                        self._mark_quote_api_status(available=True)
                        return dict(raw_token_quote)
        except Exception as exc:  # noqa: BLE001
            if self._is_quote_access_denied(exc):
                self._mark_quote_api_status(available=False, error="access_denied")
            self._logger.debug(
                "Failure in _broker_quote: %s",
                exc,
                extra={"event": "mdm_quote_fetch_failed", "key": broker_symbol},
            )
        return None

    def refresh_quote_now(
        self, symbol: str, *, trace_id: str | None = None
    ) -> dict[str, Any] | None:
        """Force a REST quote fetch and stamp caches immediately.

        Args:
            symbol: Trading symbol identifier.
            trace_id: Optional correlation token used for logging.

        Returns:
            dict[str, Any] | None: Latest quote payload copied into the cache.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered refresh_quote_now",
            extra={
                "event": "mdm_refresh_quote_enter",
                "symbol": symbol,
                "trace_id": trace_id,
            },
        )
        candidates: list[str | int] = self._candidate_quote_keys(symbol)
        if not candidates:
            candidates = [symbol]
        self._logger.info(
            "reference_price_refresh",
            extra={
                "symbol": symbol,
                "age_ms": self.quote_age_ms(symbol) if symbol else None,
                "trace_id": trace_id,
            },
        )
        for key in candidates:
            quote = self._broker_quote_any(key)
            self._logger.info(
                "refresh_attempt",
                extra={
                    "symbol": symbol,
                    "key": key,
                    "ok": bool(quote),
                    "trace_id": trace_id,
                },
            )
            if not quote:
                # log each failed candidate at debug level; keep failure reason
                self._logger.debug(
                    "refresh candidate returned no quote",
                    extra={"symbol": symbol, "key": key, "trace_id": trace_id},
                )
                continue
            # Normalize through the standard REST tick pipeline so all
            # freshness markers (_last_tick_time, _last_tick_wallclock,
            # _last_quote_ts_ms, _latest_ticks) are updated consistently.
            canonical_symbol = self._canonical_symbol(symbol)
            prepared = self._prepare_rest_tick(quote, source="rest")
            with self._lock:
                prev = self._latest_ticks.get(canonical_symbol)
            normalized_tick = self._normalize_tick(canonical_symbol, prepared, prev)
            if normalized_tick is not None:
                # Only the accepted canonical tick writer may update mid-price
                # or its freshness. A delayed REST reply can lose authority to
                # a newer FULL WS quote while this fetch is in flight.
                self._emit_tick(canonical_symbol, normalized_tick, source="rest")
                return self.get_latest_tick(canonical_symbol)
            # A broker reply without a validated price is not a quote tick.
            # Do not overwrite a more complete live WS quote or renew its age.
            self._logger.warning(
                "MDM_REST_QUOTE_REJECTED_NO_VALID_TICK symbol=%s key=%s",
                canonical_symbol,
                key,
                extra={
                    "event": "MDM_REST_QUOTE_REJECTED_NO_VALID_TICK",
                    "symbol": canonical_symbol,
                },
            )
        self._logger.error(
            "refresh_quote_failed_all_candidates",
            extra={
                "symbol": symbol,
                "candidates": candidates,
                "trace_id": trace_id,
            },
            exc_info=True,
        )
        return None

    def has_quote(self, symbol: str) -> bool:
        """Return whether cached quote data appears usable.

        Args:
            symbol: Trading symbol identifier.

        Returns:
            bool: ``True`` when cached quotes provide pricing fields.

        Raises:
            None.
        """

        quote = self.get_quote(symbol)
        if not isinstance(quote, Mapping):
            return False
        for key in ("ltp", "price", "last_price", "bid", "ask"):
            if _coerce_float(quote.get(key)) is not None:
                return True
        return False

    def quote_age_ms(self, symbol: str | int) -> int:
        """Return the age in milliseconds of the cached quote for *symbol*.

        Args:
            symbol: Trading symbol identifier.

        Returns:
            Milliseconds since last quote if known, else a large sentinel value.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered quote_age_ms",
            extra={"event": "mdm_quote_age_enter", "symbol": symbol},
        )
        try:
            resolved_symbol: str | None
            if isinstance(symbol, int):
                with self._lock:
                    resolved_symbol = self._symbol_by_token.get(int(symbol))
            elif str(symbol).strip().isdigit():
                with self._lock:
                    resolved_symbol = self._symbol_by_token.get(
                        int(str(symbol).strip())
                    )
            else:
                resolved_symbol = self._canonical_symbol(str(symbol))
            if not resolved_symbol:
                return 1_000_000_000
            with self._lock:
                ts_ms = self._last_quote_ts_ms.get(resolved_symbol)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in quote_age_ms: %s",
                exc,
                extra={
                    "event": "mdm_quote_age_failed",
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return 1_000_000_000
        if ts_ms is None:
            return 1_000_000_000
        age_ms = self._now_ms() - float(ts_ms)
        return int(age_ms) if math.isfinite(age_ms) and age_ms >= 0 else 1_000_000_000

    def cached_mid(self, symbol: str) -> tuple[float | None, int | None]:
        """Return cached mid-price and age for *symbol* if available.

        Args:
            symbol: Trading symbol identifier.

        Returns:
            Tuple of mid price and age in milliseconds if cached,
            otherwise ``(None, None)``.

        Raises:
            None.
        """

        self._logger.debug(
            "Entered cached_mid",
            extra={"event": "mdm_cached_mid_enter", "symbol": symbol},
        )
        try:
            mid_entry = self._last_mid.get(symbol)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in cached_mid: %s",
                exc,
                extra={
                    "event": "mdm_cached_mid_failed",
                    "symbol": symbol,
                    "error": str(exc),
                },
            )
            return None, None
        if not mid_entry:
            return None, None
        mid_price, ts_ms = mid_entry
        age_ms = self._now_ms() - float(ts_ms)
        if not math.isfinite(age_ms) or age_ms < 0:
            return None, None
        return float(mid_price), int(age_ms)

    def _jittered_interval(self, base: float) -> float:
        """Return a jittered interval preserving *base* expectation."""

        jitter_pct = max(self._poll_jitter_pct, 0.0)
        if jitter_pct <= 0.0:
            return base
        lower = max(0.0, 1.0 - jitter_pct)
        upper = 1.0 + jitter_pct
        try:
            interval = base * uniform(lower, upper)
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "Failure in _jittered_interval: %s",
                exc,
                extra={
                    "event": "mdm_jitter_failed",
                    "interval": base,
                    "error": str(exc),
                },
            )
            return base
        return max(interval, 0.01)

    def _poll_symbol(self, symbol: str) -> None:
        """Poll the broker for *symbol* and update cached ticks.

        Args:
            symbol: Trading symbol identifier requested for refresh.

        Returns:
            None.

        Raises:
            None.
        """
        symbol = self._canonical_symbol(symbol)
        try:
            quote = self._broker.get_quote(symbol)
            if not quote or not isinstance(quote, dict):
                self._log_poll_error(symbol, "empty_quote")
                return
            quote = self._prepare_rest_tick(quote, source="rest")
            with self._lock:
                previous = self._latest_ticks.get(symbol)
            normalized = self._normalize_tick(symbol, quote, previous)
            if normalized is None:
                self._log_poll_error(symbol, "quote_normalization_failed")
                return
            normalized_live = self.normalize_live_tick(normalized, source="poll")
            if normalized_live is None:
                self._log_poll_error(symbol, "quote_normalization_failed")
                return
            ws_age = self._tick_age_seconds(symbol)
            stale_threshold = (
                self._polling_policy.context_stale_seconds
                if self._is_context_symbol(symbol)
                else self._polling_policy.option_stale_seconds
            )
            if (
                ws_age is not None
                and ws_age <= stale_threshold
                and self._last_tick_source.get(symbol) == "ws"
            ):
                self._logger.debug(
                    "poll_tick_skipped_fresh_ws symbol=%s ws_age=%.3f threshold=%.3f",
                    symbol,
                    ws_age,
                    stale_threshold,
                    extra={
                        "event": "poll_tick_skipped_fresh_ws",
                        "symbol": symbol,
                        "ws_age": float(ws_age),
                        "threshold": float(stale_threshold),
                    },
                )
                return
            self._poll_fallback_count = (
                int(getattr(self, "_poll_fallback_count", 0)) + 1
            )
            normalized_live["source"] = "rest_poll"
            normalized_live["timestamp_source"] = "rest_poll"
            if not (
                normalized_live.get("instrument_token") or normalized_live.get("token")
            ):
                token = self._token_by_symbol.get(symbol)
                if token is not None:
                    normalized_live["instrument_token"] = token
            self._candle_metrics["fallback_quote_tick_total"] += 1
            self._enqueue_tick_threadsafe(dict(normalized_live))
            self._logger.info(
                "POLL_TICK_INGESTED symbol=%s ltp=%s",
                symbol,
                normalized_live.get("ltp"),
                extra={"event": "POLL_TICK_INGESTED", "symbol": symbol},
            )
        except Exception as exc:
            self._log_poll_error(symbol, exc)

    def _log_poll_error(self, symbol: str, err: Exception | str) -> None:
        """Throttle poll error logs. Args: symbol/err. Returns: none. Raises: none."""
        now = time.monotonic()
        key = str(symbol or "UNKNOWN")
        last = self._poll_error_last_log.get(key, 0.0)
        if now - last < self._polling_policy.error_log_throttle_seconds:
            return
        self._poll_error_last_log[key] = now
        self._logger.warning(
            "POLL_QUOTE_FAILED symbol=%s err=%s",
            key,
            err,
            extra={"event": "POLL_QUOTE_FAILED", "symbol": key, "error": str(err)},
        )

    def _is_context_symbol(self, symbol: str) -> bool:
        """Return whether symbol is context feed. Args: symbol; Returns: bool; Raises: none."""
        s = str(symbol or "").upper()
        return s == "NSE:NIFTY" or (s.startswith("NFO:NIFTY") and s.endswith("FUT"))

    def _is_option_symbol(self, symbol: str) -> bool:
        """Return whether symbol is NIFTY option. Args: symbol; Returns: bool; Raises: none."""
        s = str(symbol or "").upper()
        return s.startswith("NFO:NIFTY") and (s.endswith("CE") or s.endswith("PE"))

    def _tick_age_seconds(
        self, symbol: str, now: datetime | None = None
    ) -> float | None:
        """Return tick age in seconds. Args: symbol, now; Returns: age or none; Raises: none."""
        live_age = self.time_since_last_live_ws_tick(symbol)
        if live_age is not None:
            return live_age
        now = now or datetime.now(timezone.utc)
        ts = self._last_tick_time.get(symbol)
        if ts is None:
            return None
        if isinstance(ts, datetime):
            ts_dt = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        else:
            ts_dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
        return max(0.0, (now - ts_dt).total_seconds())

    def _should_poll_symbol(self, symbol: str, now: datetime) -> bool:
        """Decide REST poll fallback need. Args: symbol, now; Returns: bool; Raises: none."""
        sym = self._canonical_symbol(symbol)
        with self._lock:
            active = set(self._active_subscribed_symbols) or set(self._tracked_symbols)
            if active and sym not in active:
                return False
            if not self._is_ws_connected():
                return True
            age = self._tick_age_seconds(sym, now)
        if age is None:
            return True
        threshold = (
            self._polling_policy.context_stale_seconds
            if self._is_context_symbol(sym)
            else self._polling_policy.option_stale_seconds
        )
        return age >= threshold

    def _poll_candidates(self, now: datetime) -> list[str]:
        """Build stale-only poll candidates. Args: now. Returns: symbols. Raises: none."""
        with self._lock:
            active = set(self._active_subscribed_symbols) | set(self._tracked_symbols)
        ordered = sorted(sym for sym in active if sym)
        stale: list[str] = []
        skipped_fresh = 0
        for sym in ordered:
            if self._should_poll_symbol(sym, now):
                stale.append(sym)
            else:
                skipped_fresh += 1
        limit = max(0, int(self._polling_policy.max_symbols))
        if limit > 0:
            stale = stale[:limit]
        self._logger.info(
            "POLL_CANDIDATES total=%d stale=%d skipped_fresh=%d",
            len(ordered),
            len(stale),
            skipped_fresh,
            extra={"event": "POLL_CANDIDATES"},
        )
        return stale

    def _is_ws_fresh_enough(self, symbol: str, now: datetime) -> bool:
        """Return whether websocket tick freshness is sufficient. Args: symbol, now. Returns: bool. Raises: none."""
        age = self.time_since_last_live_ws_tick(symbol)
        if age is None:
            return False
        threshold = (
            self._polling_policy.context_stale_seconds
            if self._is_context_symbol(symbol)
            else self._polling_policy.option_stale_seconds
        )
        return age < threshold

    def _is_true_market_data_starvation(self, now: datetime) -> bool:
        """Return starvation status after WS/options freshness checks. Args: now. Returns: bool. Raises: none."""
        is_open_fn = getattr(self, "_is_market_open_now", None)
        if callable(is_open_fn) and not bool(is_open_fn()):
            return False
        grace_until = getattr(self, "_ws_reconnect_grace_until", None)
        if isinstance(grace_until, datetime) and now < grace_until:
            return False
        spot_age = self._tick_age_seconds("NSE:NIFTY", now)
        if (
            spot_age is not None
            and spot_age < self._polling_policy.context_stale_seconds
        ):
            return False
        recent_live_symbols = 0
        for sym in list(getattr(self, "_last_tick_time", {}).keys()):
            age = self._tick_age_seconds(sym, now)
            if age is not None and age < self._polling_policy.option_stale_seconds:
                recent_live_symbols += 1
        if recent_live_symbols > 0:
            return False
        return True

    def normalize_live_tick(
        self, raw: Mapping[str, Any], source: str = "ws"
    ) -> dict[str, Any] | None:
        """Normalize live tick. Args: raw/source. Returns: canonical tick or none. Raises: none."""
        token_raw = raw.get("token") or raw.get("instrument_token")
        token: int | None = None
        if token_raw is not None:
            with suppress(Exception):
                token = int(token_raw)
        symbol_raw = raw.get("symbol")
        symbol = str(symbol_raw) if symbol_raw else ""
        if not symbol and token is not None:
            with self._lock:
                symbol = str(
                    self._symbol_by_token.get(token)
                    or self._token_to_symbol.get(token)
                    or ""
                )
        if not symbol:
            return None
        ltp_raw = raw.get("ltp") or raw.get("last_price") or raw.get("price")
        with suppress(Exception):
            ltp = float(ltp_raw)
            if not math.isfinite(ltp) or ltp <= 0:
                return None
            try:
                normalized_ts = normalize_market_tick_timestamp(raw)
            except (TypeError, ValueError, OverflowError):
                if str(source).lower() in {
                    "poll",
                    "rest",
                    "rest_poll",
                    "fallback",
                    "quote",
                    "rest_quote",
                }:
                    return None
                ts = pd.Timestamp.now(tz="UTC")
                timestamp_source = "synthetic"
                source_timestamp_valid = False
            else:
                ts = pd.Timestamp(normalized_ts.timestamp)
                # A second normalization pass must not promote receipt-only
                # event time into a broker timestamp.
                timestamp_source = str(
                    raw.get("timestamp_source") or normalized_ts.source
                ).lower()
                source_timestamp_valid = raw.get("source_timestamp_valid") is not False
            timestamp_quality = str(raw.get("timestamp_quality") or "").lower()
            if not source_timestamp_valid:
                timestamp_quality = "synthetic"
            elif timestamp_source in {
                "received_at",
                "received_ts",
                "received_time",
                "received_at_fallback",
            }:
                timestamp_quality = "received_at"
            elif timestamp_quality not in {
                "synthetic",
                "invalid",
                "unknown",
                "received_at",
            }:
                timestamp_quality = (
                    "exchange" if "exchange" in timestamp_source else "broker"
                )
            ts_py = ts.to_pydatetime().astimezone(timezone.utc)
            bid = _coerce_float(
                raw.get("bid")
                or raw.get("best_bid")
                or raw.get("buy_price")
                or raw.get("best_bid_price")
            )
            ask = _coerce_float(
                raw.get("ask")
                or raw.get("best_ask")
                or raw.get("sell_price")
                or raw.get("best_ask_price")
            )
            depth_obj = (
                raw.get("depth") if isinstance(raw.get("depth"), Mapping) else None
            )
            buy_levels = (
                depth_obj.get("buy") if isinstance(depth_obj, Mapping) else None
            )
            sell_levels = (
                depth_obj.get("sell") if isinstance(depth_obj, Mapping) else None
            )
            bid_ask_source = "missing"
            depth_complete = bool(
                isinstance(buy_levels, list)
                and buy_levels
                and isinstance(sell_levels, list)
                and sell_levels
            )
            if bid is not None and ask is not None:
                bid_ask_source = "ws_full" if depth_complete else "quote"
            elif depth_obj:
                if isinstance(buy_levels, list) and buy_levels:
                    bid = _coerce_float((buy_levels[0] or {}).get("price"))
                if isinstance(sell_levels, list) and sell_levels:
                    ask = _coerce_float((sell_levels[0] or {}).get("price"))
                bid_ask_source = "market_depth"
            bid_qty = _coerce_int(raw.get("bid_qty") or raw.get("buy_qty"))
            ask_qty = _coerce_int(raw.get("ask_qty") or raw.get("sell_qty"))
            if bid_qty is None and isinstance(buy_levels, list) and buy_levels:
                bid_qty = _coerce_int((buy_levels[0] or {}).get("quantity"))
            if ask_qty is None and isinstance(sell_levels, list) and sell_levels:
                ask_qty = _coerce_int((sell_levels[0] or {}).get("quantity"))
            spread = None
            mid = None
            if bid is not None and ask is not None and ask > bid:
                spread = float(ask) - float(bid)
                mid = (float(ask) + float(bid)) / 2.0
            tradable_quote = bool(
                bid is not None and ask is not None and bid > 0 and ask > bid
            )
            if "volume_delta" in raw:
                volume_delta_value = _coerce_int(raw.get("volume_delta")) or 0
            elif "volume" in raw:
                volume_delta_value = _coerce_int(raw.get("volume")) or 0
            else:
                volume_delta_value = 0
            if "volume_cumulative" in raw:
                volume_cumulative_value = _coerce_int(raw.get("volume_cumulative"))
            elif "volume_traded_today" in raw:
                volume_cumulative_value = _coerce_int(raw.get("volume_traded_today"))
            elif "volume_traded" in raw:
                volume_cumulative_value = _coerce_int(raw.get("volume_traded"))
            else:
                volume_cumulative_value = None
            tick_direction = str(raw.get("tick_direction") or "").strip().upper()
            tick_direction_source = raw.get("tick_direction_source")
            if tick_direction not in {"UP", "DOWN", "BUY", "SELL", "FLAT"}:
                tick_direction = ""

            return {
                "symbol": self._canonical_symbol(symbol),
                "token": token,
                "ltp": ltp,
                "bid": bid,
                "ask": ask,
                "best_bid": bid,
                "best_ask": ask,
                "bid_qty": bid_qty,
                "ask_qty": ask_qty,
                "buy_qty": bid_qty,
                "sell_qty": ask_qty,
                "mid": mid,
                "spread": spread,
                "last_price": ltp,
                "instrument_token": token,
                "_mdm_subscription_generation": raw.get("_mdm_subscription_generation"),
                **self._broker_quote_vwap_fields(raw, self._canonical_symbol(symbol)),
                "volume": volume_delta_value,
                "volume_delta": volume_delta_value,
                "volume_cumulative": volume_cumulative_value,
                "volume_delta_untrusted": bool(raw.get("volume_delta_untrusted")),
                "volume_delta_reset": bool(raw.get("volume_delta_reset")),
                "oi": _coerce_int(raw.get("oi")),
                "depth": depth_obj,
                "depth_available": depth_complete,
                "bid_ask_source": bid_ask_source,
                "tradable_quote": tradable_quote,
                "tick_direction": tick_direction or None,
                "tick_direction_source": (
                    str(tick_direction_source)
                    if tick_direction and tick_direction_source
                    else ("market_tick" if tick_direction else None)
                ),
                "timestamp": ts_py,
                "received_at": self._tick_received_at_epoch(raw),
                "timestamp_source": timestamp_source,
                "timestamp_quality": timestamp_quality,
                "source_timestamp_valid": source_timestamp_valid,
                "source": (
                    "poll"
                    if str(source).lower() == "poll"
                    else (
                        str(source).lower()
                        if str(source).lower()
                        in {"rest", "rest_poll", "fallback", "quote", "rest_quote"}
                        else "ws"
                    )
                ),
            }
        return None

    def _ltp_stale_threshold_for_symbol(self, symbol: str) -> float:
        """Return per-symbol stale threshold. Args: symbol. Returns: seconds. Raises: none."""
        market_open = get_market_state() == MarketState.OPEN
        return float(stale_threshold_for_symbol(symbol, market_open))

    def _request_spot_resubscribe_if_due(self, symbol: str, reason: str) -> None:
        """Request throttled spot resubscription when a token is available. Args: symbol/reason. Returns: none. Raises: none."""

        now = time.time()
        if now - self._last_spot_resubscribe_attempt < 120.0:
            return
        self._last_spot_resubscribe_attempt = now
        token = int(
            self._symbol_to_token.get(symbol) or self._token_by_symbol.get(symbol) or 0
        )
        if token <= 0:
            log_throttled(
                self._logger,
                f"spot_resubscribe_token_missing:{symbol}",
                "SPOT_RESUBSCRIBE_SKIPPED symbol=%s reason=token_missing",
                symbol,
                interval_sec=60.0,
                level=logging.WARNING,
                extra={
                    "event": "SPOT_RESUBSCRIBE_SKIPPED",
                    "symbol": symbol,
                    "reason": "token_missing",
                },
            )
            return
        self._logger.info(
            "WS_RESUBSCRIBE_REQUESTED symbol=%s reason=%s",
            symbol,
            reason,
            extra={
                "event": "WS_RESUBSCRIBE_REQUESTED",
                "symbol": symbol,
                "reason": reason,
            },
        )
        self.request_token_subscription(token, symbol=symbol)

    def _monitor_spot_ws_health(self) -> None:
        """Monitor NSE spot tick freshness and trigger throttled resubscribe. Args: none. Returns: none. Raises: none."""
        if get_market_state() != MarketState.OPEN:
            return
        symbol = "NSE:NIFTY"
        if not self.symbol_has_tick(symbol):
            log_throttled(
                self._logger,
                "spot_ws_first_tick_missing",
                "MDM_WS_FIRST_TICK_MISSING symbol=%s reason=no_tick_received connected=%s connect_task_alive=%s ws_tokens=%s",
                symbol,
                self.ws_status_snapshot().get("connected"),
                self.ws_status_snapshot().get("connect_task_alive"),
                self.ws_status_snapshot().get("tokens"),
                interval_sec=60.0,
                level=logging.WARNING,
                extra={
                    "event": "MDM_WS_FIRST_TICK_MISSING",
                    "symbol": symbol,
                    "reason": "no_tick_received",
                    "connected": self.ws_status_snapshot().get("connected"),
                    "connect_task_alive": self.ws_status_snapshot().get(
                        "connect_task_alive"
                    ),
                    "ws_tokens": self.ws_status_snapshot().get("tokens"),
                },
            )
            self._request_spot_resubscribe_if_due(symbol, reason="first_tick_missing")
            return
        age_ms = self.symbol_data_age_ms(symbol)
        threshold_ms = self._ltp_stale_threshold_for_symbol(symbol) * 1000.0
        self._logger.debug(
            "SPOT_WS_HEALTH_CHECK symbol=%s age=%.2fs threshold=%.2fs",
            symbol,
            age_ms / 1000.0,
            threshold_ms / 1000.0,
            extra={
                "event": "SPOT_WS_HEALTH_CHECK",
                "symbol": symbol,
                "age_s": round(age_ms / 1000.0, 3),
                "threshold_s": round(threshold_ms / 1000.0, 3),
            },
        )
        if age_ms <= threshold_ms:
            return
        now = time.time()
        if now - self._last_spot_stale_log >= 60.0:
            self._last_spot_stale_log = now
            self._logger.warning(
                "MDM_WS_TICK_STALE symbol=%s age=%.2fs",
                symbol,
                age_ms / 1000.0,
                extra={
                    "event": "MDM_WS_TICK_STALE",
                    "symbol": symbol,
                    "age_s": round(age_ms / 1000.0, 3),
                },
            )
        self._request_spot_resubscribe_if_due(symbol, reason="stale_index_tick")

    def _has_recent_rest_ticks(self) -> bool:
        cutoff = time.time() - max(self._rest_poll_interval * 2.0, 5.0)
        with self._lock:
            for symbol, ts in self._last_tick_wallclock.items():
                source = self._last_tick_source.get(symbol)
                if source in {"rest", "poll"} and ts >= cutoff:
                    return True
        return False

    @staticmethod
    def _parse_float_env(var: str, *, default: float, minimum: float) -> float:
        try:
            value = float(os.getenv(var, ""))
        except ValueError:
            return max(default, minimum)
        if value <= 0:
            return max(default, minimum)
        return max(value, minimum)

    @staticmethod
    def _parse_int_env(var: str, *, default: int, minimum: int) -> int:
        raw = os.getenv(var)
        if raw is None:
            return max(default, minimum)
        try:
            value = int(float(raw))
        except ValueError:
            return max(default, minimum)
        return max(value, minimum)

    def _ensure_subscription(self, symbol: str) -> None:
        try:
            symbol = self._canonical_symbol(symbol)
            changed = self.request_symbol_subscription(symbol)
            if changed:
                token = self._symbol_to_token.get(symbol)
                if token:
                    if symbol == "NSE:NIFTY":
                        self._logger.info(
                            "SPOT_TOKEN_RESOLVED symbol=%s token=%s",
                            symbol,
                            token,
                            extra={
                                "event": "SPOT_TOKEN_RESOLVED",
                                "symbol": symbol,
                                "token": token,
                            },
                        )
                    self._logger.info(
                        "WS_SUBSCRIBE_REQUESTED symbol=%s token=%s",
                        symbol,
                        token,
                        extra={
                            "event": "WS_SUBSCRIBE_REQUESTED",
                            "symbol": symbol,
                            "token": token,
                        },
                    )
                    if not hasattr(self._ws, "is_connected") or self._is_ws_connected():
                        self._dispatched_subscriptions.add(int(token))
                        self._logger.info(
                            "WS_SUBSCRIBE_DISPATCHED symbol=%s token=%s",
                            symbol,
                            token,
                            extra={
                                "event": "WS_SUBSCRIBE_DISPATCHED",
                                "symbol": symbol,
                                "token": token,
                            },
                        )
                    else:
                        self._pending_subscriptions.add(int(token))
                        self._pending_subscription_tokens.add(int(token))
                        self._logger.info(
                            "WS_SUBSCRIBE_QUEUED symbol=%s token=%s",
                            symbol,
                            token,
                            extra={
                                "event": "WS_SUBSCRIBE_QUEUED",
                                "symbol": symbol,
                                "token": token,
                            },
                        )
        except Exception as exc:  # noqa: BLE001
            # Log both message and details so it shows up even if the logger ignores
            # 'extra'.
            self._logger.error(
                "Failed to subscribe symbol %s: %s",
                symbol,
                exc,
                extra={"symbol": symbol, "error": str(exc)},
            )

    def _release_subscription(self, symbol: str) -> None:
        try:
            self.request_symbol_unsubscription(symbol)
        except Exception as exc:  # noqa: BLE001
            self._logger.debug(
                "Unsubscribe failed",
                extra={"symbol": symbol, "error": str(exc)},
            )

    def _resolve_token(self, symbol: str) -> int | None:
        symbol = self._canonical_symbol(symbol)
        # 1. Check local cache
        token = self._token_by_symbol.get(symbol)
        if token:
            return token

        # 2. Robust fallback: Ask broker for this specific instrument
        try:
            # We strip exchange prefixes if present for the search
            clean_symbol = symbol.split(":")[-1]
            # Route to the correct exchange: derivatives end in FUT/CE/PE → NFO,
            # everything else → NSE.  Previously the call had no exchange argument
            # which defaulted to NSE, so all NFO instruments silently returned None.
            _suffix = clean_symbol.upper()
            _exchange = (
                "NFO"
                if any(_suffix.endswith(s) for s in ("FUT", "CE", "PE"))
                else "NSE"
            )
            # Zerodha's instrument dump lists index spot instruments under
            # their full names ("NIFTY 50", "NIFTY BANK"), not the short
            # aliases used across the bot ("NIFTY") — root cause of the
            # 2026-07-09 SPOT_TOKEN_RESOLUTION_FAILED for NSE:NIFTY.
            _aliases = {clean_symbol, _suffix}
            _index_alias = {
                "NIFTY": "NIFTY 50",
                "NIFTY50": "NIFTY 50",
                "BANKNIFTY": "NIFTY BANK",
                "FINNIFTY": "NIFTY FIN SERVICE",
            }.get(_suffix)
            if _index_alias:
                _aliases.add(_index_alias)
            instruments = self._broker.instruments(_exchange)
            for ins in instruments:
                if ins["tradingsymbol"] in _aliases:
                    t = int(ins["instrument_token"])
                    self.register_symbol(symbol, t)  # Cache it
                    return t
        except Exception as e:
            self._logger.error(f"Failed live token resolution for {symbol}: {e}")
        if symbol == "NSE:NIFTY":
            self._logger.error(
                "SPOT_TOKEN_RESOLUTION_FAILED symbol=%s reason=%s",
                symbol,
                "token_not_found",
                extra={
                    "event": "SPOT_TOKEN_RESOLUTION_FAILED",
                    "symbol": symbol,
                    "reason": "token_not_found",
                },
            )
        return None

    # ------------------------------------------------------------------
    # Helpers

    @staticmethod
    def _extract_symbol(tick: dict[str, Any]) -> str | None:
        for key in ("symbol", "tradingsymbol", "instrument"):
            value = tick.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    @staticmethod
    def _broker_quote_vwap_fields(
        quote: Mapping[str, Any], symbol: str
    ) -> dict[str, Any]:
        """Preserve broker-quoted VWAP only, never infer it from price/close.

        The NIFTY spot index has no exchange-traded volume. No previous quote
        or price substitute is permitted when the current observation lacks
        a finite positive broker average.
        """
        if symbol == "NSE:NIFTY":
            return {}
        for key in ("vwap", "average_price", "average_traded_price"):
            try:
                value = float(quote[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value) and value > 0:
                observed_field = str(quote.get("vwap_source_field") or "")
                if observed_field not in {
                    "vwap",
                    "average_price",
                    "average_traded_price",
                }:
                    observed_field = key
                return {
                    "vwap": value,
                    "average_price": value,
                    "vwap_source_field": observed_field,
                }
        return {}

    def _normalize_tick(
        self,
        symbol: str,
        tick: dict[str, Any],
        previous: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Normalize raw broker ticks into a standard internal format."""

        # 1. Extract LTP (Last Traded Price)
        # Priority: ltp -> last_price -> close -> last
        ltp = self._coerce_float(tick, "ltp", "last_price", "close", "last")

        # Deep search if top-level fails
        if (ltp is None or ltp <= 0) and isinstance(tick, Mapping):
            for value in tick.values():
                if isinstance(value, Mapping):
                    nested_ltp = self._coerce_float(value, "ltp", "last_price", "close")
                    if nested_ltp and nested_ltp > 0:
                        ltp = nested_ltp
                        break

        if ltp is None or not math.isfinite(ltp) or ltp <= 0:
            return None

        # 2. Extract Bid/Ask
        bid = self._coerce_float(tick, "best_bid", "bid", "buy_price", "best_bid_price")
        ask = self._coerce_float(
            tick, "best_ask", "ask", "sell_price", "best_ask_price"
        )

        # 3. Fallback to Depth
        depth = tick.get("depth")
        if not isinstance(depth, Mapping):
            depth = {}

        if bid is None:
            bid = self._coerce_from_depth(depth, "buy")

        if ask is None:
            ask = self._coerce_from_depth(depth, "sell")

        # 4. Preserve missing bid/ask (do not fabricate from LTP)
        if bid is None:
            buy_levels = depth.get("buy")
            if isinstance(buy_levels, list) and not buy_levels:
                self._logger.debug(
                    "Depth present but buy side empty", extra={"symbol": symbol}
                )

        if ask is None:
            sell_levels = depth.get("sell")
            if isinstance(sell_levels, list) and not sell_levels:
                self._logger.debug(
                    "Depth present but sell side empty", extra={"symbol": symbol}
                )

        bid_missing = bid is None or float(bid) <= 0
        ask_missing = ask is None or float(ask) <= 0
        bid_ask_source = "market_depth" if depth else "missing"
        source = tick.get("source")
        if isinstance(source, str) and source:
            source_lower = source.lower()
            if source_lower in {"quote", "rest_quote", "ws_full"} and not depth:
                bid_ask_source = source_lower
        source_ok = bid_ask_source in {"market_depth", "quote", "rest_quote", "ws_full"}
        source_lower = str(source or "").lower()
        rest_quote_source = source_lower in {"rest", "rest_quote", "quote"}
        tradable_quote = (
            (not bid_missing and not ask_missing)
            and source_ok
            and (self._quote_api_available or not rest_quote_source)
        )

        timestamp = self._coerce_timestamp(tick)

        normalized = {
            "symbol": symbol,
            "ltp": float(ltp),
            "last_price": float(ltp),
            **self._broker_quote_vwap_fields(tick, symbol),
            "bid": float(bid) if not bid_missing else None,
            "ask": float(ask) if not ask_missing else None,
            "timestamp": timestamp,
            "received_at": self._parse_wallclock(
                tick.get("received_at") or tick.get("wallclock")
            )
            or time.time(),
            "depth": depth,
            "bid_missing": bid_missing,
            "ask_missing": ask_missing,
            "bid_ask_source": bid_ask_source,
            "tradable_quote": tradable_quote,
            "ltq": tick.get("last_quantity"),
            "oi": self._coerce_float(tick, "oi", "open_interest"),
        }
        if isinstance(source, str) and source:
            normalized["source"] = source
            if tradable_quote and not depth:
                normalized["bid_ask_source"] = source.lower()

        # Preserve explicit live-tick direction through canonical quote
        # normalization. Strategy evaluation may derive a direction from closed
        # bars when this field is absent, but that fallback must never overwrite
        # fresher broker/WebSocket microstructure.
        tick_direction = str(tick.get("tick_direction") or "").strip().upper()
        if tick_direction in {"UP", "DOWN", "BUY", "SELL", "FLAT"}:
            normalized["tick_direction"] = tick_direction
            normalized["tick_direction_source"] = "market_tick"

        broker_timestamp = tick.get("broker_timestamp")
        if broker_timestamp is not None:
            normalized["broker_timestamp"] = broker_timestamp

        # 5. Volume Handling
        # Volume transport contract.
        #
        # Cumulative input is handed to the canonical
        # _normalise_tick_volume_delta(), which owns the per-symbol/token/
        # generation baseline, first-observation zero delta, rollback and
        # out-of-order quarantine and suspicious-jump rejection. Publishing
        # `volume_cumulative` alone is NOT sufficient: that key is diagnostic
        # only and the normalizer never consumes it, so the baseline would
        # never advance and every REST tick would publish delta 0.
        explicit_delta = self._coerce_float(
            tick, "volume_delta", "effective_volume_delta"
        )
        has_cumulative = any(
            tick.get(key) is not None
            for key in (
                "volume_traded_today",
                "volume_traded",
                "total_traded_volume",
                "cumulative_volume",
            )
        )

        if explicit_delta is not None:
            # A genuine interval delta is preserved verbatim, never relabelled.
            normalized["volume_delta"] = float(explicit_delta)
            normalized["effective_volume_delta"] = float(explicit_delta)
            normalized["volume"] = float(explicit_delta)
            cumulative_hint = self._coerce_float(
                tick, "volume_cumulative", "volume_traded_today"
            )
            if cumulative_hint is not None:
                normalized["volume_cumulative"] = float(cumulative_hint)
        elif has_cumulative or (rest_quote_source and tick.get("volume") is not None):
            # Zerodha REST /quote uses plain "volume" for the daily total.
            # Normalize even when a caller has not run _prepare_rest_tick.
            derived = self._normalise_tick_volume_delta(symbol, tick)
            for key in (
                "volume",
                "volume_delta",
                "effective_volume_delta",
                "volume_cumulative",
                "volume_transition",
                "volume_delta_untrusted",
                "volume_baseline_reset",
            ):
                if key in derived:
                    normalized[key] = derived[key]
        else:
            # A price-only tick carries no new trades: never replay volume
            # from an earlier tick into this candle or runner evaluation.
            plain_volume = self._coerce_float(tick, "volume")
            if plain_volume is not None:
                normalized["volume"] = float(plain_volume)

        instrument_token = tick.get("instrument_token") or tick.get("token")
        if instrument_token is not None:
            normalized["instrument_token"] = instrument_token

        return normalized

    @staticmethod
    def _coerce_float(payload: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            value = payload.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _coerce_from_depth(depth: Any, side: str) -> float | None:
        """Return best depth price for side='buy' or side='sell' without fabricating prices."""
        if not isinstance(depth, Mapping):
            return None
        entries = depth.get(side)
        if not isinstance(entries, Iterable) or isinstance(entries, (str, bytes, dict)):
            return None
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            price = entry.get("price")
            if price is None:
                continue
            try:
                value = float(price)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    @staticmethod
    def _coerce_timestamp(tick: dict[str, Any]) -> float:
        value = (
            tick.get("exchange_timestamp")
            or tick.get("last_trade_time")
            or tick.get("timestamp")
            or tick.get("ts")
            or tick.get("ts_ms")
            or tick.get("received_at")
            or tick.get("wallclock")
        )
        parsed = MarketDataManager._parse_wallclock(value)
        return parsed if parsed is not None else time.time()

    @staticmethod
    def _parse_wallclock(value: Any) -> float | None:
        """Parse timestamp-like values into epoch seconds."""
        if isinstance(value, datetime):
            dt = (
                value
                if value.tzinfo is not None
                else value.replace(tzinfo=timezone.utc)
            )
            return float(dt.timestamp())
        if isinstance(value, (int, float)):
            val = float(value)
            if val > 1_000_000_000_000:
                val /= 1000.0
            return val if val > 0 else None
        if isinstance(value, str) and value.strip():
            with suppress(ValueError):
                as_float = float(value.strip())
                return MarketDataManager._parse_wallclock(as_float)
            with suppress(ValueError):
                dt_value = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return MarketDataManager._parse_wallclock(dt_value)
        return None

    def _tick_wallclock(self, tick: Mapping[str, Any]) -> float | None:
        """Return wall-clock for tick freshness; prefer received_at."""
        for key in ("received_at", "wallclock", "timestamp"):
            parsed = self._parse_wallclock(tick.get(key))
            if parsed is not None:
                return parsed
        return None

    @staticmethod
    def _prepare_rest_tick(tick: Mapping[str, Any], *, source: str) -> dict[str, Any]:
        payload = dict(tick)
        # Zerodha REST /quote reports `volume` as volume traded TODAY
        # (cumulative). Generic `volume` on other transports may legitimately
        # be an interval figure, so the retag happens here at the REST
        # boundary only, and only when nothing more specific is present.
        if (
            payload.get("volume") is not None
            and payload.get("volume_delta") is None
            and payload.get("effective_volume_delta") is None
            and payload.get("volume_traded_today") is None
            and payload.get("volume_traded") is None
            and payload.get("total_traded_volume") is None
            and payload.get("cumulative_volume") is None
        ):
            payload["volume_traded_today"] = payload.get("volume")
        broker_timestamp = None
        for candidate in (
            payload.get("timestamp"),
            payload.get("last_trade_time"),
            payload.get("broker_timestamp"),
            payload.get("ts"),
            payload.get("ts_ms"),
        ):
            if candidate in (None, ""):
                continue
            try:
                coerce_market_timestamp(candidate)
            except (TypeError, ValueError, OverflowError):
                continue
            broker_timestamp = candidate
            break
        observed_at = payload.pop("_local_timestamp", None)
        received_at = (
            float(observed_at)
            if isinstance(observed_at, (int, float))
            and not isinstance(observed_at, bool)
            else time.time()
        )
        payload["source"] = source
        payload["received_at"] = received_at
        if broker_timestamp is None:
            payload.pop("timestamp", None)
            return payload
        payload["timestamp"] = broker_timestamp
        return payload

    def _is_duplicate(
        self,
        symbol: str,
        tick: dict[str, Any],
        *,
        now: float | None = None,
    ) -> bool:
        ex_ts = (
            tick.get("exchange_timestamp")
            or tick.get("last_trade_time")
            or tick.get("timestamp")
            or 0
        )

        volume = tick.get("volume_traded_today") or tick.get("volume") or 0
        oi = tick.get("oi") or tick.get("open_interest") or 0

        signature = (
            tick.get("ltp"),
            tick.get("bid"),
            tick.get("ask"),
            int(volume) // 100 if volume else 0,
            int(oi) // 100 if oi else 0,
            int(ex_ts) // 1000 if ex_ts else 0,
        )
        current = float(now) if now is not None else time.monotonic()
        last = self._last_signature.get(symbol)
        if last is None:
            self._last_signature[symbol] = (signature, current)
            return False
        last_signature, last_ts = last
        if signature == last_signature and (current - last_ts) < self._duplicate_window:
            return True
        self._last_signature[symbol] = (signature, current)
        return False

    @staticmethod
    def normalize_history_row(
        symbol: str, row: Any, source: str = "historical"
    ) -> dict[str, Any] | None:
        """Normalize broker/DataHub OHLC row. Args: symbol/row/source. Returns: canonical bar or None. Raises: None."""
        return normalize_history_row(symbol, row, source=source)

    @property
    def _history(self) -> dict[str, Deque[dict[str, Any]]]:
        """Deprecated compatibility alias for raw tick history, not OHLC history."""
        return self._raw_tick_history

    @_history.setter
    def _history(self, value: dict[str, Deque[dict[str, Any]]]) -> None:
        self._raw_tick_history = value

    @property
    def _history_inflight(
        self,
    ) -> dict[tuple[str, str], tuple[int, asyncio.Task[list[dict[str, Any]]]]]:
        """Deprecated compatibility alias for the canonical history coordinator."""
        return self._canonical_history_inflight

    @_history_inflight.setter
    def _history_inflight(
        self,
        value: dict[tuple[str, str], tuple[int, asyncio.Task[list[dict[str, Any]]]]],
    ) -> None:
        self._canonical_history_inflight = value

    # -------------------------------------------------------------------------
    # ✅ "HUNTER-KILLER" FIX: Robust History Fetching
    # -------------------------------------------------------------------------

    def get_last_hydration_result(self, symbol: str) -> HydrationResult | None:
        """Return the latest canonical ensure_history result for one symbol."""
        normalized = shared_canonical_symbol(symbol)
        with self._lock:
            return self._last_hydration_result_by_symbol.get(normalized)

    def history_capacity_for(self, symbol: str, interval: str = "minute") -> int:
        """Return the authoritative CandleEngine retention for ``symbol``.

        Raw tick retention is intentionally unrelated. Hydration targets are
        bounded by CandleEngine because it is the sole finalized-OHLC SSOT.
        """
        del interval
        try:
            normalized = self._canonical_symbol(symbol)
            engine = self.get_candle_engine(normalized)
            return max(1, int(getattr(engine, "max_bars", 0) or 0))
        except Exception:
            return 0

    def _claim_canonical_history_loop(self) -> None:
        """Keep asyncio history locks/tasks on their owning loop.

        One MDM instance is normally bound to one application loop. Sequential
        simulation loops may reuse the instance only after the original loop
        has stopped and all its history tasks have finished; sharing an active
        manager across loops is an error, not an invitation to silently drop
        an in-flight broker response.
        """
        current = asyncio.get_running_loop()
        with getattr(self, "_lock", threading.RLock()):
            prior = getattr(self, "_canonical_history_event_loop", None)
            if prior is current:
                return
            if prior is None:
                self._canonical_history_event_loop = current
                return
            pending = [
                task
                for _, task in getattr(self, "_canonical_history_inflight", {}).values()
                if not task.done()
            ]
            if prior.is_running() or pending:
                raise RuntimeError(
                    "canonical_history_cross_event_loop_active: "
                    "finish hydration on the owning loop before reuse"
                )
            self._canonical_history_lock = asyncio.Lock()
            self._canonical_history_inflight_lock = asyncio.Lock()
            self._canonical_history_inflight = {}
            self._canonical_history_event_loop = current

    async def ensure_history(
        self,
        symbol: str,
        *,
        interval: str = "minute",
        required_bars: int,
        target_bars: int | None = None,
        days: int | None = None,
        role: str | None = None,
        phase: str | None = None,
        reason: str,
        force: bool = False,
        minimum_only: bool = False,
    ) -> HydrationResult:
        """Canonical historical OHLC owner/coordinator for one symbol/interval."""
        normalized = self._canonical_symbol(symbol)
        normalized_interval = str(interval or "minute").lower()
        required = max(1, int(required_bars or 1))
        target = max(required, int(target_bars or required))
        # Spec §3: never request more than the cache can physically retain.
        capacity = self.history_capacity_for(normalized, normalized_interval)
        if capacity > 0:
            target = min(target, capacity)
            required = min(required, capacity)
        lookback_days = int(days or 2)
        key = (normalized, normalized_interval)

        def _cached_count() -> int:
            try:
                return len(self.get_ohlc_bars(normalized) or [])
            except Exception:
                return 0

        def _result(
            *,
            cached_before: int,
            cached_after: int,
            broker_fetch_started: bool,
            joined_inflight: bool,
            broker_fetch_observed: bool,
            fetched_rows: int,
            accepted_rows: int,
            failure_reason: str | None = None,
        ) -> HydrationResult:
            result = HydrationResult(
                symbol=normalized,
                interval=normalized_interval,
                role=role,
                phase=phase,
                reason=reason,
                required_bars=required,
                target_bars=target,
                cached_before=cached_before,
                cached_after=cached_after,
                broker_fetch_started=broker_fetch_started,
                joined_inflight=joined_inflight,
                broker_fetch_observed=broker_fetch_observed,
                fetched_rows=int(fetched_rows or 0),
                accepted_rows=int(accepted_rows or 0),
                minimum_ready=cached_after >= required and failure_reason is None,
                target_ready=cached_after >= target and failure_reason is None,
                failure_reason=failure_reason,
            )
            with self._lock:
                self._last_hydration_result_by_symbol[normalized] = result
            return result

        cached_before = _cached_count()
        skip_reason: str | None = None
        if not force and cached_before >= target:
            skip_reason = "target_cache_sufficient"
        elif not force and minimum_only and cached_before >= required:
            skip_reason = "minimum_cache_sufficient"
        if skip_reason:
            self._logger.info(
                "CANONICAL_HISTORY_FETCH_RESULT symbol=%s role=%s phase=%s reason=%s required_bars=%s target_bars=%s cached_before=%s skip_reason=%s minimum_ready=%s target_ready=%s",
                normalized,
                role,
                phase,
                reason,
                required,
                target,
                cached_before,
                skip_reason,
                cached_before >= required,
                cached_before >= target,
                extra={
                    "event": "CANONICAL_HISTORY_FETCH_RESULT",
                    "symbol": normalized,
                    "role": role,
                    "phase": phase,
                    "reason": reason,
                    "required_bars": required,
                    "target_bars": target,
                    "cached_before": cached_before,
                    "cached_after": cached_before,
                    "skip_reason": skip_reason,
                    "minimum_ready": cached_before >= required,
                    "target_ready": cached_before >= target,
                },
            )
            return _result(
                cached_before=cached_before,
                cached_after=cached_before,
                broker_fetch_started=False,
                joined_inflight=False,
                broker_fetch_observed=False,
                fetched_rows=0,
                accepted_rows=0,
            )

        self._claim_canonical_history_loop()
        if not hasattr(self, "_canonical_history_inflight"):
            self._canonical_history_inflight = {}
        if not hasattr(self, "_canonical_history_inflight_lock"):
            self._canonical_history_inflight_lock = asyncio.Lock()

        async def _run_hydration(
            requested_bars: int, request_cached_before: int
        ) -> HydrationResult:
            fetched_rows = 0
            accepted_rows = 0
            failure_reason: str | None = None
            try:
                rows = await self.fetch_history(
                    normalized,
                    normalized_interval,
                    lookback_days,
                    min_rows=requested_bars,
                )
                fetched_rows = len(rows or [])
                rows = list(rows or [])
                recent_rows = rows[-requested_bars:]
                # Option session VWAP cannot be reconstructed from opening
                # candles plus a late tail: the intervening traded volume is
                # part of the weighted price. Retain the complete latest
                # session already present in this broker response, alongside
                # the requested recent history for readiness/indicators.
                # No additional fetch or alternate history owner is needed.
                if (
                    normalized.endswith(("CE", "PE"))
                    and normalized_interval == "minute"
                    and rows
                ):
                    timestamped_rows = [
                        (parsed[0], row)
                        for row in rows
                        if isinstance(row, Mapping)
                        and (parsed := self._normalize_bar_timestamp(row)) is not None
                    ]
                    if timestamped_rows:
                        latest_local = pd.Timestamp(timestamped_rows[-1][0]).tz_convert(
                            "Asia/Kolkata"
                        )
                        session_open = latest_local.normalize() + pd.Timedelta(
                            hours=9, minutes=15
                        )
                        session_close = session_open + pd.Timedelta(minutes=375)
                        session_rows = [
                            (timestamp, row)
                            for timestamp, row in timestamped_rows
                            if session_open
                            <= pd.Timestamp(timestamp).tz_convert("Asia/Kolkata")
                            < session_close
                        ]
                        recent_timestamped = timestamped_rows[-requested_bars:]
                        retained = dict([*session_rows, *recent_timestamped])
                        rows = [retained[key] for key in sorted(retained)]
                    else:
                        rows = recent_rows
                else:
                    rows = recent_rows
                import_reason: HistoryImportReason = (
                    "startup_bootstrap" if reason == "startup" else "hydration"
                )
                if "ingest_historical_ohlc" in getattr(self, "__dict__", {}):
                    accepted_rows = int(
                        self.ingest_historical_ohlc(normalized, rows) or 0
                    )
                else:
                    accepted_rows = int(
                        self.import_historical_ohlc(
                            normalized, rows, reason=import_reason
                        ).accepted_rows
                    )
                self.update_hydration_status(normalized, self.get_ohlc_bars(normalized))
            except Exception as exc:  # noqa: BLE001 - broker/data boundary diagnostics
                failure_reason = f"{type(exc).__name__}: {exc}"
                self._logger.warning(
                    "CANONICAL_HISTORY_FETCH_RESULT symbol=%s role=%s phase=%s reason=%s exception_type=%s exception_message=%s",
                    normalized,
                    role,
                    phase,
                    reason,
                    type(exc).__name__,
                    str(exc),
                    extra={
                        "event": "CANONICAL_HISTORY_FETCH_RESULT",
                        "symbol": normalized,
                        "role": role,
                        "phase": phase,
                        "reason": reason,
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                    },
                )
            after = _cached_count()
            result = _result(
                cached_before=request_cached_before,
                cached_after=after,
                broker_fetch_started=True,
                joined_inflight=False,
                broker_fetch_observed=True,
                fetched_rows=fetched_rows,
                accepted_rows=accepted_rows,
                failure_reason=failure_reason,
            )
            self._logger.info(
                "CANONICAL_HISTORY_FETCH_RESULT symbol=%s role=%s phase=%s reason=%s required_bars=%s target_bars=%s cached_before=%s fetched_rows=%s accepted_rows=%s cached_after=%s minimum_ready=%s target_ready=%s failure_reason=%s",
                normalized,
                role,
                phase,
                reason,
                required,
                requested_bars,
                request_cached_before,
                fetched_rows,
                accepted_rows,
                after,
                result.minimum_ready,
                result.target_ready,
                failure_reason,
                extra={
                    "event": "CANONICAL_HISTORY_FETCH_RESULT",
                    "symbol": normalized,
                    "role": role,
                    "phase": phase,
                    "reason": reason,
                    "required_bars": required,
                    "target_bars": requested_bars,
                    "cached_before": request_cached_before,
                    "fetched_rows": fetched_rows,
                    "accepted_rows": accepted_rows,
                    "cached_after": after,
                    "minimum_ready": result.minimum_ready,
                    "target_ready": result.target_ready,
                    "failure_reason": failure_reason,
                },
            )
            return result

        joined_observed_fetch = False
        joined_fetched_rows = 0
        joined_accepted_rows = 0
        joined_failure: str | None = None
        joined_any = False
        while True:
            cached_now = _cached_count()
            if not force and cached_now >= target:
                # Returned without this request ever starting a broker task.
                return _result(
                    cached_before=cached_before,
                    cached_after=cached_now,
                    broker_fetch_started=False,
                    joined_inflight=joined_any,
                    broker_fetch_observed=joined_observed_fetch,
                    fetched_rows=joined_fetched_rows,
                    accepted_rows=joined_accepted_rows,
                    failure_reason=joined_failure,
                )
            if not force and minimum_only and cached_now >= required:
                return _result(
                    cached_before=cached_before,
                    cached_after=cached_now,
                    broker_fetch_started=False,
                    joined_inflight=joined_any,
                    broker_fetch_observed=joined_observed_fetch,
                    fetched_rows=joined_fetched_rows,
                    accepted_rows=joined_accepted_rows,
                    failure_reason=joined_failure,
                )
            async with self._canonical_history_inflight_lock:
                current = self._canonical_history_inflight.get(key)
                if current is not None and current[1].done():
                    self._canonical_history_inflight.pop(key, None)
                    current = None
                if current is not None:
                    inflight_bars, inflight_task = current
                    self._logger.info(
                        "CANONICAL_HISTORY_FETCH_RESULT symbol=%s role=%s phase=%s reason=%s required_bars=%s target_bars=%s inflight_bars=%s",
                        normalized,
                        role,
                        phase,
                        reason,
                        required,
                        target,
                        inflight_bars,
                        extra={
                            "event": "CANONICAL_HISTORY_FETCH_RESULT",
                            "symbol": normalized,
                            "role": role,
                            "phase": phase,
                            "reason": reason,
                            "required_bars": required,
                            "target_bars": target,
                            "inflight_bars": inflight_bars,
                        },
                    )
                else:
                    self._logger.info(
                        "CANONICAL_HISTORY_FETCH_RESULT symbol=%s role=%s phase=%s reason=%s required_bars=%s target_bars=%s cached_before=%s",
                        normalized,
                        role,
                        phase,
                        reason,
                        required,
                        target,
                        cached_now,
                        extra={
                            "event": "CANONICAL_HISTORY_FETCH_RESULT",
                            "symbol": normalized,
                            "role": role,
                            "phase": phase,
                            "reason": reason,
                            "required_bars": required,
                            "target_bars": target,
                            "cached_before": cached_now,
                        },
                    )
                    task = asyncio.create_task(_run_hydration(target, cached_now))
                    self._canonical_history_inflight[key] = (target, task)
                    break
            try:
                joined = await inflight_task
                joined_any = True
                joined_observed_fetch = (
                    joined_observed_fetch
                    or joined.broker_fetch_observed
                    or joined.broker_fetch_started
                )
                joined_fetched_rows += int(joined.fetched_rows or 0)
                joined_accepted_rows += int(joined.accepted_rows or 0)
                joined_failure = joined.failure_reason
            finally:
                if inflight_task.done():
                    async with self._canonical_history_inflight_lock:
                        current = self._canonical_history_inflight.get(key)
                        if current and current[1] is inflight_task:
                            self._canonical_history_inflight.pop(key, None)
            # If a larger/sufficient request completed, this caller only joined —
            # it never started a broker task itself (spec §7).
            if inflight_bars >= target:
                cached_after_join = _cached_count()
                return _result(
                    cached_before=cached_before,
                    cached_after=cached_after_join,
                    broker_fetch_started=False,
                    joined_inflight=True,
                    broker_fetch_observed=joined_observed_fetch,
                    fetched_rows=joined_fetched_rows,
                    accepted_rows=joined_accepted_rows,
                    failure_reason=joined_failure,
                )
            # Smaller request completed first; loop, recheck cache, and start target request if needed.

        try:
            result = await task
            if joined_any:
                return _result(
                    cached_before=cached_before,
                    cached_after=result.cached_after,
                    broker_fetch_started=True,
                    joined_inflight=True,
                    broker_fetch_observed=True,
                    fetched_rows=joined_fetched_rows + int(result.fetched_rows or 0),
                    accepted_rows=joined_accepted_rows + int(result.accepted_rows or 0),
                    failure_reason=result.failure_reason,
                )
            return result
        finally:
            async with self._canonical_history_inflight_lock:
                current = self._canonical_history_inflight.get(key)
                if current and current[1] is task:
                    self._canonical_history_inflight.pop(key, None)

    async def hydrate_symbol_history(
        self,
        symbol: str,
        *,
        interval: str = "minute",
        days: int = 2,
        required_bars: int | None = None,
        target_bars: int | None = None,
        max_bars: int | None = None,
        reason: str = "startup",
    ) -> list[dict[str, Any]]:
        """Compatibility wrapper: delegate to canonical ensure_history and return MDM rows.

        max_bars is a legacy alias for target_bars only and is NOT implicitly
        300. An omitted target uses a modest configurable default; required stays
        modest unless explicitly supplied. Explicit target_bars=300 is preserved.
        """
        default_target = int(os.getenv("MDM_COMPAT_HISTORY_TARGET", "60") or 60)
        default_required = int(os.getenv("MDM_COMPAT_REQUIRED_BARS", "30") or 30)
        target = (
            int(target_bars)
            if target_bars is not None
            else int(max_bars) if max_bars is not None else default_target
        )
        target = max(1, target)
        required = min(
            int(required_bars) if required_bars is not None else default_required,
            target,
        )
        result = await self.ensure_history(
            symbol,
            interval=interval,
            required_bars=required,
            target_bars=target,
            days=days,
            reason=reason,
        )
        if result.failure_reason:
            raise RuntimeError(result.failure_reason)
        rows = list(self.get_ohlc_bars(result.symbol) or [])
        return rows[-target:]

    async def fetch_history(
        self, symbol: str, interval: str, days: int = 3, *, min_rows: int = 0
    ) -> list[dict]:
        """Fetch historical data with token, tradingsymbol, wider-window, and spot fallbacks.

        ``min_rows`` is the caller's required closed-bar count (e.g. 50). The
        attempt ladder below only accepts the FIRST non-empty response
        regardless of size unless min_rows is supplied - at 09:59 IST Monday
        the 2-calendar-day window never reaches Friday's session (2 days back
        from Monday is Saturday), so the "token" attempt returned ~41
        elapsed-session rows and the wider "token_wide" attempt was never
        tried (production: mdm_after=41, required_bars=50). With min_rows
        set, a short-but-nonempty response keeps trying wider windows.
        """
        self._claim_canonical_history_loop()
        symbol = (
            self._canonical_symbol(symbol.strip().upper())
            if hasattr(self, "_canonical_symbol")
            else symbol.strip().upper()
        )
        exchange = symbol.split(":", 1)[0] if ":" in symbol else ""
        tradingsymbol = symbol.split(":", 1)[1] if ":" in symbol else symbol
        token = getattr(self, "_token_by_symbol", {}).get(symbol)

        if not token and symbol in {"NSE:NIFTY", "NSE:NIFTY 50", "NIFTY", "NIFTY 50"}:
            for spot_key in ("NSE:NIFTY", "NSE:NIFTY 50", "NIFTY", "NIFTY 50"):
                token = getattr(self, "_token_by_symbol", {}).get(spot_key)
                if token:
                    break

        if not token:
            resolver = getattr(self, "_resolver", None)
            if resolver:
                try:
                    for method in ("resolve", "get_token"):
                        fn = getattr(resolver, method, None)
                        if callable(fn):
                            resolved = fn(symbol)
                            if resolved:
                                token = int(resolved)
                                break
                except (TypeError, ValueError) as exc:
                    self._logger.warning(
                        "HYDRATION_FETCH_RESOLVE_FAILED symbol=%s exception_type=%s exception_message=%s",
                        symbol,
                        type(exc).__name__,
                        str(exc),
                        extra={
                            "event": "HYDRATION_FETCH_RESOLVE_FAILED",
                            "symbol": symbol,
                            "exception_type": type(exc).__name__,
                            "exception_message": str(exc),
                        },
                    )
            if (
                not token
                and self._broker
                and hasattr(self._broker, "get_instrument_token")
            ):
                try:
                    resolved = self._broker.get_instrument_token(symbol)
                    if resolved:
                        token = int(resolved)
                except (TypeError, ValueError) as exc:
                    self._logger.warning(
                        "HYDRATION_FETCH_RESOLVE_FAILED symbol=%s exception_type=%s exception_message=%s",
                        symbol,
                        type(exc).__name__,
                        str(exc),
                        extra={
                            "event": "HYDRATION_FETCH_RESOLVE_FAILED",
                            "symbol": symbol,
                            "exception_type": type(exc).__name__,
                            "exception_message": str(exc),
                        },
                    )

        try:
            token_int = int(token) if token is not None else 0
        except (TypeError, ValueError):
            token_int = 0

        if token_int <= 0:
            self._logger.error(
                "HYDRATION_FETCH_RESULT symbol=%s instrument_token=%s "
                "interval=%s returned_rows=0 accepted_rows=0 "
                "failure_category=history_token_missing",
                symbol,
                token,
                interval,
                extra={
                    "event": "HYDRATION_FETCH_RESULT",
                    "symbol": symbol,
                    "instrument_token": token,
                    "interval": interval,
                    "returned_rows": 0,
                    "accepted_rows": 0,
                    "failure_category": "history_token_missing",
                },
            )
            return []

        if not self._broker:
            self._logger.error(
                "HYDRATION_FETCH_RESULT symbol=%s instrument_token=%s interval=%s returned_rows=0 accepted_rows=0 failure_category=broker_unavailable",
                symbol,
                token_int,
                interval,
                extra={
                    "event": "HYDRATION_FETCH_RESULT",
                    "symbol": symbol,
                    "instrument_token": token_int,
                    "interval": interval,
                    "returned_rows": 0,
                    "accepted_rows": 0,
                    "failure_category": "broker_unavailable",
                },
            )
            return []

        candidates = [
            "historical_data",
            "get_historical_data",
            "history",
            "get_history",
        ]
        fetcher = None
        for owner in (
            self._broker,
            getattr(self._broker, "kite", None),
            getattr(self._broker, "client", None),
        ):
            if owner is None:
                continue
            for method in candidates:
                fn = getattr(owner, method, None)
                if callable(fn):
                    fetcher = fn
                    break
            if fetcher:
                break
        if not callable(fetcher):
            self._logger.error(
                "HYDRATION_FETCH_RESULT symbol=%s instrument_token=%s interval=%s returned_rows=0 accepted_rows=0 failure_category=history_capability_missing",
                symbol,
                token_int,
                interval,
                extra={
                    "event": "HYDRATION_FETCH_RESULT",
                    "symbol": symbol,
                    "instrument_token": token_int,
                    "interval": interval,
                    "returned_rows": 0,
                    "accepted_rows": 0,
                    "failure_category": "history_capability_missing",
                },
            )
            return []

        now = datetime.now(timezone.utc)
        attempt_specs: list[tuple[str, int, int]] = [
            ("token", token_int, int(days)),
        ]
        wide_days = max(int(days), 5)
        if wide_days != int(days):
            attempt_specs.append(("token_wide", token_int, wide_days))
        # Walk further back only when the caller declared a row target that a
        # single prior session may not satisfy (e.g. a holiday-adjacent long
        # weekend). Bounded to a modest ceiling to avoid unbounded broker load.
        if min_rows > 0:
            widest_days = max(wide_days, 10)
            if widest_days != wide_days:
                attempt_specs.append(("token_widest", token_int, widest_days))

        last_error: str | None = None
        best_so_far: list[dict[str, Any]] = []
        best_attempt_meta: tuple[str, datetime, datetime, int] | None = None
        for attempt_name, instrument_key, lookback_days in attempt_specs:
            to_date = now
            from_date = to_date - timedelta(days=max(1, int(lookback_days)))
            self._logger.info(
                "HYDRATION_FETCH_ATTEMPT symbol=%s instrument_token=%s tradingsymbol=%s exchange=%s from_dt=%s to_dt=%s timezone=%s interval=%s required_bars=%s attempt=%s",
                symbol,
                instrument_key,
                tradingsymbol,
                exchange,
                from_date.isoformat(),
                to_date.isoformat(),
                "UTC",
                interval,
                None,
                attempt_name,
                extra={
                    "event": "HYDRATION_FETCH_ATTEMPT",
                    "symbol": symbol,
                    "instrument_token": instrument_key,
                    "tradingsymbol": tradingsymbol,
                    "exchange": exchange,
                    "from_dt": from_date.isoformat(),
                    "to_dt": to_date.isoformat(),
                    "timezone": "UTC",
                    "interval": interval,
                    "attempt": attempt_name,
                },
            )
            try:
                lock = getattr(self, "_canonical_history_lock", None) or getattr(
                    self, "_history_lock", None
                )
                if lock is None:
                    lock = asyncio.Lock()
                    self._canonical_history_lock = lock
                min_interval = float(
                    getattr(
                        self,
                        "_canonical_history_min_interval_sec",
                        getattr(self, "_history_min_interval_sec", 0.0),
                    )
                    or 0.0
                )
                async with lock:
                    now_mono = time.monotonic()
                    wait = min_interval - (now_mono - self._last_history_request_ts)
                    if wait > 0:
                        await asyncio.sleep(wait)
                    self._last_history_request_ts = time.monotonic()
                    try:
                        raw_rows = await asyncio.to_thread(
                            fetcher, instrument_key, from_date, to_date, interval
                        )
                    except (
                        Exception
                    ) as exc:  # noqa: BLE001 - broker boundary with retry diagnostics
                        if "Rate limit exceeded" in str(
                            exc
                        ) or "zerodha.historical" in str(exc):
                            await asyncio.sleep(2.5)
                            self._last_history_request_ts = time.monotonic()
                            raw_rows = await asyncio.to_thread(
                                fetcher, instrument_key, from_date, to_date, interval
                            )
                        else:
                            raise
                rows = list(raw_rows or [])
                normalized = [
                    bar
                    for bar in (
                        self.normalize_history_row(symbol, row, source="historical")
                        for row in rows
                    )
                    if bar is not None
                ]
                normalized.sort(key=lambda item: item["timestamp"])
                deduped = list(
                    {
                        row["timestamp"]
                        .astimezone(timezone.utc)
                        .replace(microsecond=0): row
                        for row in normalized
                    }.values()
                )
                deduped.sort(key=lambda item: item["timestamp"])
                if (
                    min_rows > 0
                    and len(deduped) < min_rows
                    and attempt_name != attempt_specs[-1][0]
                ):
                    if len(deduped) > len(best_so_far):
                        best_so_far = deduped
                        best_attempt_meta = (
                            attempt_name,
                            from_date,
                            to_date,
                            len(rows),
                        )
                    self._logger.info(
                        "HYDRATION_ATTEMPT_INSUFFICIENT_WIDENING symbol=%s attempt=%s returned_rows=%s min_rows=%s",
                        symbol,
                        attempt_name,
                        len(deduped),
                        min_rows,
                        extra={
                            "event": "HYDRATION_ATTEMPT_INSUFFICIENT_WIDENING",
                            "symbol": symbol,
                            "attempt": attempt_name,
                            "returned_rows": len(deduped),
                            "min_rows": min_rows,
                        },
                    )
                    continue
                self._logger.info(
                    "HYDRATION_FETCH_RESULT symbol=%s token=%s tradingsymbol=%s exchange=%s interval=%s attempt=%s returned_rows=%s accepted_rows=%s first_ts=%s last_ts=%s exception_type=%s exception_message=%s",
                    symbol,
                    token_int,
                    tradingsymbol,
                    exchange,
                    interval,
                    attempt_name,
                    len(rows),
                    len(deduped),
                    deduped[0]["timestamp"].isoformat() if deduped else None,
                    deduped[-1]["timestamp"].isoformat() if deduped else None,
                    None,
                    None,
                    extra={
                        "event": "HYDRATION_FETCH_RESULT",
                        "symbol": symbol,
                        "instrument_token": instrument_key,
                        "tradingsymbol": tradingsymbol,
                        "exchange": exchange,
                        "interval": interval,
                        "attempt": attempt_name,
                        "from_dt": from_date.isoformat(),
                        "to_dt": to_date.isoformat(),
                        "timezone": "UTC",
                        "returned_rows": len(rows),
                        "accepted_rows": len(deduped),
                        "failure_category": None,
                    },
                )
                if deduped:
                    if min_rows <= 0 or len(deduped) >= min_rows:
                        return deduped
                    if len(deduped) > len(best_so_far):
                        best_so_far = deduped
            except BrokerAuthenticationError:
                self._logger.error(
                    "HYDRATION_FETCH_RESULT symbol=%s instrument_token=%s tradingsymbol=%s exchange=%s interval=%s attempt=%s returned_rows=0 accepted_rows=0 failure_category=history_authentication_failed",
                    symbol,
                    instrument_key,
                    tradingsymbol,
                    exchange,
                    interval,
                    attempt_name,
                    extra={
                        "event": "HYDRATION_FETCH_RESULT",
                        "symbol": symbol,
                        "instrument_token": instrument_key,
                        "tradingsymbol": tradingsymbol,
                        "exchange": exchange,
                        "interval": interval,
                        "attempt": attempt_name,
                        "from_dt": from_date.isoformat(),
                        "to_dt": to_date.isoformat(),
                        "timezone": "UTC",
                        "returned_rows": 0,
                        "accepted_rows": 0,
                        "exception_type": "BrokerAuthenticationError",
                        "failure_category": "history_authentication_failed",
                    },
                )
                raise
            except (
                Exception
            ) as exc:  # noqa: BLE001 - broker boundary with structured failure
                last_error = str(exc)
                failure_category = (
                    "broker_input_error"
                    if isinstance(exc, (BrokerError, ValueError, TypeError))
                    else "history_http_failure"
                )
                self._logger.warning(
                    "HYDRATION_FETCH_RESULT symbol=%s instrument_token=%s tradingsymbol=%s exchange=%s interval=%s attempt=%s returned_rows=0 accepted_rows=0 exception_type=%s exception_message=%s failure_category=%s",
                    symbol,
                    instrument_key,
                    tradingsymbol,
                    exchange,
                    interval,
                    attempt_name,
                    type(exc).__name__,
                    str(exc),
                    failure_category,
                    extra={
                        "event": "HYDRATION_FETCH_RESULT",
                        "symbol": symbol,
                        "instrument_token": instrument_key,
                        "tradingsymbol": tradingsymbol,
                        "exchange": exchange,
                        "interval": interval,
                        "attempt": attempt_name,
                        "from_dt": from_date.isoformat(),
                        "to_dt": to_date.isoformat(),
                        "timezone": "UTC",
                        "returned_rows": 0,
                        "accepted_rows": 0,
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                        "failure_category": failure_category,
                    },
                )
        if best_so_far:
            # Every attempt (including the widest tried) was individually
            # insufficient for min_rows, but the widest attempt's rows are
            # still the best available closed-bar evidence - return them so
            # the caller's sufficiency check (required_bars) reports the true
            # shortfall instead of a false "returned_rows=0".
            self._logger.warning(
                "HYDRATION_FETCH_RESULT symbol=%s token=%s tradingsymbol=%s exchange=%s interval=%s returned_rows=%s accepted_rows=%s failure_category=history_insufficient_after_widening",
                symbol,
                token_int,
                tradingsymbol,
                exchange,
                interval,
                len(best_so_far),
                len(best_so_far),
                extra={
                    "event": "HYDRATION_FETCH_RESULT",
                    "symbol": symbol,
                    "instrument_token": token_int,
                    "tradingsymbol": tradingsymbol,
                    "exchange": exchange,
                    "interval": interval,
                    "returned_rows": len(best_so_far),
                    "accepted_rows": len(best_so_far),
                    "failure_category": "history_insufficient_after_widening",
                },
            )
            return best_so_far
        self._logger.error(
            "HYDRATION_FETCH_RESULT symbol=%s token=%s tradingsymbol=%s exchange=%s interval=%s returned_rows=0 accepted_rows=0 exception_message=%s",
            symbol,
            token_int,
            tradingsymbol,
            exchange,
            interval,
            last_error,
            extra={
                "event": "HYDRATION_FETCH_RESULT",
                "symbol": symbol,
                "instrument_token": token_int,
                "tradingsymbol": tradingsymbol,
                "exchange": exchange,
                "interval": interval,
                "returned_rows": 0,
                "accepted_rows": 0,
                "exception_message": last_error,
                "failure_category": "history_empty_or_failed",
            },
        )
        return []


def _compose_chain_entry(
    contract: Mapping[str, Any], quote: Mapping[str, Any]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "symbol": contract.get("tradingsymbol"),
        "tradingsymbol": contract.get("tradingsymbol"),
        "instrument_token": contract.get("instrument_token"),
        "expiry": contract.get("expiry"),
        "option_type": contract.get("option_type"),
        "strike": contract.get("strike"),
        "lot_size": contract.get("lot_size"),
        "tick_size": contract.get("tick_size"),
    }
    ltp = _coerce_float(
        quote.get("last_price")
        or quote.get("ltp")
        or quote.get("close")
        or quote.get("price")
    )
    entry["ltp"] = ltp if ltp is not None else 0.0
    depth = quote.get("depth") if isinstance(quote, Mapping) else None
    if isinstance(depth, Mapping):
        entry["depth"] = {"buy": depth.get("buy", []), "sell": depth.get("sell", [])}
        entry["bid"] = _top_of_book(depth.get("buy"))
        entry["ask"] = _top_of_book(depth.get("sell"))
    else:
        entry["depth"] = {"buy": [], "sell": []}
        entry["bid"] = None
        entry["ask"] = None
    entry["open_interest"] = _coerce_float(
        quote.get("open_interest") or quote.get("oi") or quote.get("oi_day_high")
    )
    entry["trades"] = _coerce_float(
        quote.get("volume_traded")
        or quote.get("volume_traded_today")
        or quote.get("volume")
    )
    raw_contract = contract.get("raw")
    if isinstance(raw_contract, Mapping):
        entry["raw"] = dict(raw_contract)
    elif isinstance(quote, Mapping):
        entry["raw"] = dict(quote)
    else:
        entry["raw"] = {}
    return entry


def _top_of_book(levels: Any) -> float | None:
    if not isinstance(levels, Sequence):
        return None
    for level in levels:
        if not isinstance(level, Mapping):
            continue
        price_value = _coerce_float(
            level.get("price") or level.get("ltp") or level.get("last_price")
        )
        if price_value is not None:
            return price_value
    return None


def _normalize_order_levels(levels: Any, limit: int) -> list[dict[str, float]]:
    """Return sanitized order book levels limited to *limit* entries."""

    normalized: list[dict[str, float]] = []
    if not isinstance(levels, Sequence):
        return normalized
    depth_limit = max(1, int(limit)) if limit > 0 else 1
    for level in levels:
        if not isinstance(level, Mapping):
            continue
        price = _coerce_positive_float(
            level.get("price")
            or level.get("ltp")
            or level.get("last_price")
            or level.get("best_price")
        )
        if price is None:
            continue
        quantity = _coerce_positive_float(
            level.get("quantity")
            or level.get("qty")
            or level.get("volume")
            or level.get("size")
        )
        normalized.append(
            {
                "price": price,
                "quantity": quantity if quantity is not None else 0.0,
            }
        )
        if len(normalized) >= depth_limit:
            break
    return normalized


def _coerce_margin_summary(payload: Any) -> dict[str, float]:
    """Normalize broker margin payload into flattened float mapping.

    Args:
        payload: Candidate payload returned by broker margin endpoints.

    Returns:
        dict[str, float]: Mapping with sanitized numeric margin values.

    Raises:
        None.
    """

    summary: dict[str, float] = {}
    if not isinstance(payload, Mapping):
        return summary
    for key, value in payload.items():
        label = str(key)
        numeric = _coerce_float(value)
        if numeric is None and isinstance(value, Mapping):
            for nested_key in (
                "available",
                "available_cash",
                "live_balance",
                "cash",
                "opening_balance",
                "net",
                "used",
            ):
                nested_value = _coerce_float(value.get(nested_key))
                if nested_value is not None:
                    numeric = nested_value
                    break
        if numeric is None:
            continue
        summary[label] = float(max(numeric, 0.0))
    return summary


def _resolve_account_segment() -> str:
    """Return sanitized broker margin segment identifier.

    Args:
        None.

    Returns:
        str: Lower-case segment value accepted by broker endpoints.

    Raises:
        None.
    """

    raw_segment = os.getenv("BROKER_MARGIN_SEGMENT", "equity") or "equity"
    segment = raw_segment.strip().lower()
    if segment not in {"equity", "commodity"}:
        segment = "equity"
    return segment


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_positive_float(value: Any) -> float | None:
    """Return positive finite float when coercion succeeds.

    Args:
        value: Input coerced to floating-point.

    Returns:
        Positive finite float when available, otherwise ``None``.

    Raises:
        None.
    """

    number = _coerce_float(value)
    if number is None:
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return float(number)


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_expiry(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return (
            value.astimezone(timezone.utc)
            if value.tzinfo
            else value.replace(tzinfo=timezone.utc)
        )
    if isinstance(value, date):
        return datetime.combine(value, datetime.max.time(), tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        sanitized = text.replace("/", "-")
        iso_candidate = (
            sanitized.rstrip("Z") + "+00:00" if sanitized.endswith("Z") else sanitized
        )
        iso_variants = {iso_candidate, sanitized}
        for candidate in iso_variants:
            try:
                parsed = datetime.fromisoformat(candidate)
            except ValueError:
                continue
            return (
                parsed.astimezone(timezone.utc)
                if parsed.tzinfo
                else parsed.replace(tzinfo=timezone.utc)
            )

        normalized_variants = {
            sanitized,
            sanitized.upper(),
            sanitized.lower(),
            sanitized.title(),
            sanitized.replace(" ", ""),
        }
        for variant in normalized_variants:
            for fmt in _EXPIRY_FORMATS:
                try:
                    parsed = datetime.strptime(variant, fmt)
                except ValueError:
                    continue
                return parsed.replace(tzinfo=timezone.utc)
            for fmt in _COMPACT_EXPIRY_FORMATS:
                try:
                    parsed = datetime.strptime(variant.title(), fmt)
                except ValueError:
                    continue
                return parsed.replace(tzinfo=timezone.utc)
        return None
    return None


def _select_expiry(
    expiry: str, expiries: Sequence[datetime], now: datetime
) -> datetime | None:
    if not expiries:
        return None
    mode = (expiry or "weekly").strip().lower()
    explicit = _parse_expiry(expiry) if mode not in {"weekly", "monthly"} else None
    if explicit is not None:
        for candidate in expiries:
            if candidate.date() == explicit.date():
                return candidate
        return explicit

    upcoming = [candidate for candidate in expiries if candidate >= now]
    pool = upcoming or list(expiries)
    if not pool:
        return None
    if mode == "monthly":
        first = pool[0]
        same_month = [
            candidate
            for candidate in pool
            if candidate.year == first.year and candidate.month == first.month
        ]
        return same_month[-1] if same_month else pool[-1]
    return pool[0]


__all__ = ["MarketDataManager"]


# ── Explicit hardening integration (definition site, fails loudly) ──────────
# Previously installed by a hidden try/except-pass hook in data/__init__.py,
# which could silently leave live trading without freshness guards. The class
# is never exposed un-hardened: any import of this module hardens it here.
from nifty_scalper_bot.data.market_data_hardening import (  # noqa: E402
    install_market_data_manager_hardening as _install_mdm_hardening,
)

_install_mdm_hardening(MarketDataManager)
